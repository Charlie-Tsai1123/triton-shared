//===----------------------------------------------------------------------===//
// Experimental UnstructuredToTensor (read-only gather subset).
//
// Designed for the following pipeline:
//   TritonToStructured -> Canon/CSE -> TritonToUnstructured
//   -> TritonArithToLinalg -> StructuredToTensor
//   -> UnstructuredToTensor -> ArgToTensor
//
// The pass *only* lowers an unmasked, read-only tts.gather, or a masked
// tts.gather with an explicit scalar `other` (or a proven all-true row
// mask), whose offsets are a ranked
// integer tensor.  Offsets index flat, rank-one parent storage.  It does NOT
// lower scatter, atomics, multi-base pointers, arbitrary aliasing, or writes
// to a gather's parent. It performs a full preflight before rewriting any
// operation in a function. Unsupported functions remain unchanged.
//
// This is a correctness-oriented prototype, NOT a high-performance gather.
//===----------------------------------------------------------------------===//

#include "triton-shared/Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"

#include <optional>
#include <limits>

using namespace mlir;

namespace {
static constexpr StringLiteral kPending = "tts.pending_arg_to_tensor";
static constexpr StringLiteral kBridge = "tts.arg_to_tensor_bridge";
static constexpr StringLiteral kParentShape = "tts.parent_shape";

static bool sameShape(RankedTensorType a, RankedTensorType b) {
  return a.getShape() == b.getShape();
}

struct GatherPlan {
  tts::GatherOp gather;
  BlockArgument base;
  RankedTensorType parentType;
  RankedTensorType resultType;
  bool dropProvenTrueMask = false;
};

static std::optional<RankedTensorType>
getParentType(func::FuncOp func, BlockArgument base) {
  auto ptrTy = dyn_cast<triton::PointerType>(base.getType());
  if (!ptrTy)
    return std::nullopt;
  auto attr = dyn_cast_or_null<DenseI64ArrayAttr>(
      func.getArgAttr(base.getArgNumber(), kParentShape));
  if (!attr || attr.asArrayRef().size() != 1 || attr.asArrayRef()[0] <= 0)
    return std::nullopt;
  return RankedTensorType::get(attr.asArrayRef(), ptrTy.getPointeeType());
}

static UnrealizedConversionCastOp
findExistingBridge(BlockArgument arg) {
  UnrealizedConversionCastOp found;
  for (Operation *user : arg.getUsers()) {
    auto cast = dyn_cast<UnrealizedConversionCastOp>(user);
    if (!cast || !cast->hasAttr(kBridge) ||
        cast->getNumOperands() != 1 || cast->getOperand(0) != arg ||
        cast->getNumResults() != 1)
      continue;
    if (found)
      return {}; // duplicate; leave preflight to detect a mismatch
    found = cast;
  }
  return found;
}

static bool parentAppearsWritten(func::FuncOp func, BlockArgument base,
                                 UnrealizedConversionCastOp bridge) {
  // A separate scatter would need write-version tracking. Do not process
  // any function containing it in this first read-only prototype.
  bool written = false;
  func.walk([&](Operation *op) {
    if (isa<tts::ScatterOp, tts::UnstructuredAtomicRMWOp>(op)) {
      written = true;
      return;
    }
    if (!bridge)
      return;
    Value value = bridge->getResult(0);
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(op)) {
      if (insert.getDest() == value)
        written = true;
    }
    // Our StructuredToTensor can use a tensor as an scf.for iter_arg or
    // scf.forall shared_out. Conservatively regard such uses as updates.
    if (isa<scf::ForOp, scf::ForallOp>(op)) {
      for (Value operand : op->getOperands())
        if (operand == value)
          written = true;
    }
  });
  (void)base;
  return written;
}

// Recognize a full-cover row loop, with a mask formed by filling
// pid < row_count. Only this exact no-default mask can be dropped.
static std::optional<int64_t> constantInt(Value value) {
  auto op = value.getDefiningOp<arith::ConstantOp>();
  if (!op) return std::nullopt;
  auto attr = dyn_cast<IntegerAttr>(op.getValue());
  if (!attr || attr.getValue().getBitWidth() > 64) return std::nullopt;
  return attr.getValue().getSExtValue();
}

static bool isProvenTrueRowMask(tts::GatherOp gather, scf::ForOp loop) {
  if (!loop || gather->getBlock() != loop.getBody()) return false;
  auto lb = constantInt(loop.getLowerBound());
  auto ub = constantInt(loop.getUpperBound());
  auto step = constantInt(loop.getStep());
  if (!lb || !ub || !step || *lb != 0 || *step != 1 ||
      *ub <= 0 || *ub > std::numeric_limits<int32_t>::max()) return false;
  auto *fill = gather.getMask().getDefiningOp();
  if (!fill || fill->getName().getStringRef() != "linalg.fill" ||
      fill->getNumOperands() != 2 || fill->getNumResults() != 1) return false;
  auto cmp = fill->getOperand(0).getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt) return false;
  auto pid = cmp->getOperand(0).getDefiningOp<arith::IndexCastOp>();
  auto limit = constantInt(cmp->getOperand(1));
  if (!pid || pid->getOperand(0) != loop.getInductionVar() ||
      !pid->getResult(0).getType().isInteger(32) || !limit || *limit < *ub)
    return false;
  return true;
}

static bool validateGather(tts::GatherOp gather, func::FuncOp func,
                           Block &entry, GatherPlan &plan) {
  // Preserve the existing unmasked pointwise forall gather path.
  // Sequential row gathers can observe writes through another pointer;
  // require an explicit disjoint-buffer contract for that new path.
  auto loop = gather->getParentOfType<scf::ForOp>();
  if (gather->getBlock() != &entry) {
    auto forall = gather->getParentOfType<scf::ForallOp>();
    bool legacyPointwise = forall && !gather.getMask() &&
        gather->getParentOp() == forall.getOperation() &&
        forall->getBlock() == &entry;
    bool guardedRow = loop && gather->getBlock() == loop.getBody() &&
        loop->getBlock() == &entry &&
        func->getAttrOfType<UnitAttr>("tts.assume_disjoint_args");
    if (!legacyPointwise && !guardedRow)
      return false;
  }
  auto base = dyn_cast<BlockArgument>(gather.getPtr());
  if (!base || base.getOwner() != &entry)
    return false;
  auto parent = getParentType(func, base);
  if (!parent)
    return false;
  auto result = dyn_cast<RankedTensorType>(gather.getResult().getType());
  auto offsets = dyn_cast<RankedTensorType>(gather.getOffset().getType());
  if (!result || !offsets || offsets.getRank() < 1 ||
      !result.hasStaticShape() ||
      !sameShape(result, offsets) ||
      result.getElementType() != parent->getElementType())
    return false;
  auto offsetElement = offsets.getElementType();
  if (!isa<IntegerType, IndexType>(offsetElement))
    return false;
  bool dropMask = false;
  if (Value mask = gather.getMask()) {
    auto maskTy = dyn_cast<RankedTensorType>(mask.getType());
    Value other = gather.getOther();
    if (!maskTy || !sameShape(result, maskTy) ||
        !maskTy.getElementType().isInteger(1)) return false;
    if (other) {
      if (other.getType() != result.getElementType()) return false;
    } else {
      if (!isProvenTrueRowMask(gather, loop)) return false;
      dropMask = true;
    }
  }
  // A default on an unmasked gather is harmless but not needed.
  plan = {gather, base, *parent, result, dropMask};
  return true;
}


static Value lowerGather(OpBuilder &builder, const GatherPlan &plan,
                         Value parent) {
  tts::GatherOp gather = plan.gather;
  Location loc = gather.getLoc();

  Value offsets = gather.getOffset();
  Value mask = plan.dropProvenTrueMask ? Value() : gather.getMask();
  Value other = gather.getOther();

  auto offsetsTy = cast<RankedTensorType>(offsets.getType());

  if (mask) {
    // Prevent out-of-bounds access for masked-off indices.
    auto zeroAttr = DenseElementsAttr::get(
        offsetsTy,
        builder.getIntegerAttr(offsetsTy.getElementType(), 0));

    Value zeros = arith::ConstantOp::create(
        builder, loc, offsetsTy, zeroAttr);

    offsets = arith::SelectOp::create(
        builder, loc, mask, offsets, zeros);
  }

  // tensor.gather uses one trailing coordinate dimension.
  // [N] -> [N,1], or [M,N] -> [M,N,1].
  SmallVector<int64_t> indexShape(offsetsTy.getShape());
  indexShape.push_back(1);

  auto indexTy = RankedTensorType::get(
      indexShape, offsetsTy.getElementType());

  SmallVector<ReassociationIndices> reassociation;
  for (int64_t i = 0, e = offsetsTy.getRank(); i < e; ++i)
    reassociation.push_back({i});

  reassociation.back().push_back(offsetsTy.getRank());

  Value coordinates = tensor::ExpandShapeOp::create(
      builder, loc, indexTy, offsets, reassociation).getResult();

  // Construct a real, registered MLIR tensor.gather.
  // Do not assume the indices are unique.
  OperationState state(
      loc, tensor::GatherOp::getOperationName());

  state.addOperands({parent, coordinates});
  state.addTypes(plan.resultType);
  state.addAttribute(
      "gather_dims", builder.getDenseI64ArrayAttr({0}));

  Value values = builder.create(state)->getResult(0);

  if (!mask)
    return values;

  // Preserve explicit masked gather fallback semantics.
  Value fallback = tensor::SplatOp::create(
      builder, loc, plan.resultType, other).getResult();

  return arith::SelectOp::create(
      builder, loc, mask, values, fallback);
}

class UnstructuredToTensorPass
    : public PassWrapper<UnstructuredToTensorPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UnstructuredToTensorPass)
  StringRef getArgument() const final { return "unstructured-to-tensor"; }
  StringRef getDescription() const final {
    return "Experimental flat-tensor lowering for read-only tts.gather; "
           "leave unhandled scatter/alias cases intact";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, tensor::TensorDialect,
                    arith::ArithDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
      if (!func->hasAttr(kPending) || func.getBody().empty() ||
          !llvm::hasSingleElement(func.getBody()))
        continue;
      Block &entry = func.getBody().front();

      SmallVector<GatherPlan> plans;
      bool supported = true;
      func.walk([&](Operation *op) {
        if (isa<tts::ScatterOp, tts::UnstructuredAtomicRMWOp>(op)) {
          supported = false;
          return;
        }
        if (auto gather = dyn_cast<tts::GatherOp>(op)) {
          GatherPlan plan;
          if (!validateGather(gather, func, entry, plan))
            supported = false;
          else
            plans.push_back(plan);
        }
      });
      if (!supported || plans.empty())
        continue;

      // Full preflight: don't lower a gather if the same parent is written.
      for (const auto &plan : plans) {
        unsigned nBridges = 0;
        for (Operation *user : plan.base.getUsers()) {
          if (auto cast = dyn_cast<UnrealizedConversionCastOp>(user))
            if (cast->hasAttr(kBridge) && cast->getNumOperands() == 1 &&
                cast->getOperand(0) == plan.base)
              ++nBridges;
        }
        if (nBridges > 1)
          supported = false;
        auto bridge = findExistingBridge(plan.base);
        if (bridge && bridge->getResult(0).getType() != plan.parentType)
          supported = false;
        if (parentAppearsWritten(func, plan.base, bridge))
          supported = false;
      }
      if (!supported)
        continue;

      llvm::DenseMap<Value, Value> parents;
      OpBuilder entryBuilder(&entry, entry.begin());
      for (const auto &plan : plans) {
        Value key = plan.base;
        if (parents.count(key))
          continue;
        auto bridge = findExistingBridge(plan.base);
        if (!bridge) {
          bridge = UnrealizedConversionCastOp::create(
              entryBuilder, func.getLoc(), TypeRange{plan.parentType},
              ValueRange{plan.base});
          bridge->setAttr(kBridge, UnitAttr::get(&getContext()));
        }
        parents[key] = bridge->getResult(0);
      }
      for (auto &plan : plans) {
        OpBuilder builder(plan.gather);
        Value result = lowerGather(builder, plan, parents.lookup(plan.base));
        plan.gather.getResult().replaceAllUsesWith(result);
        plan.gather.erase();
      }
    }
  }
};
} // namespace

namespace mlir {
namespace triton {
std::unique_ptr<OperationPass<ModuleOp>> createUnstructuredToTensorPass() {
  return std::make_unique<UnstructuredToTensorPass>();
}
void registerUnstructuredToTensorPass() {
  PassRegistration<UnstructuredToTensorPass>();
}
} // namespace triton
} // namespace mlir
