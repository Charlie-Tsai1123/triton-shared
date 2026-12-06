//===----------------------------------------------------------------------===//
//
// Split the provisional pointer/tensor ABI left by StructuredToTensor.
// The bridge is a compile-time-only builtin.unrealized_conversion_cast,
// NEVER a runtime GPU-to-host or GPU-to-GPU memory copy.
//
//===----------------------------------------------------------------------===//

#include "triton-shared/Conversion/StructuredToTensor/ArgToTensor.h"

#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton-shared/Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"

#include <optional>

using namespace mlir;

namespace {

static constexpr StringLiteral kBridgeAttr = "tts.arg_to_tensor_bridge";
static constexpr StringLiteral kPendingABIAttr = "tts.pending_arg_to_tensor";
static constexpr StringLiteral kParentShapeAttr = "tts.parent_shape";

struct ABIArgument {
  BlockArgument original;
  RankedTensorType targetType;
  UnrealizedConversionCastOp bridge; // may be absent for an unused argument
};

/// Support explicitly annotated, unused pointer inputs whose bridge was
/// deleted by canonicalization. Used only when the argument has no uses.
static std::optional<RankedTensorType>
getUnusedPointerTensorType(func::FuncOp func, BlockArgument arg) {
  auto ptrType = dyn_cast<triton::PointerType>(arg.getType());
  if (!ptrType)
    return std::nullopt;
  auto shapeAttr = dyn_cast_or_null<DenseI64ArrayAttr>(
      func.getArgAttr(arg.getArgNumber(), kParentShapeAttr));
  if (!shapeAttr || shapeAttr.asArrayRef().size() != 1 ||
      shapeAttr.asArrayRef()[0] <= 0)
    return std::nullopt;
  return RankedTensorType::get(shapeAttr.asArrayRef(),
                               ptrType.getPointeeType());
}

class ArgToTensorPass
    : public PassWrapper<ArgToTensorPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ArgToTensorPass)

  StringRef getArgument() const final { return "arg-to-tensor"; }
  StringRef getDescription() const final {
    return "Finalize StructuredToTensor function arguments and remove "
           "temporary pointer-to-tensor bridges";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect>();
  }

  void runOnOperation() override {
    for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
      // Not every Triton function is lowered by StructuredToTensor.
      if (!func->hasAttr(kPendingABIAttr))
        continue;

      // Memory lowering is split across StructuredToTensor and
      // UnstructuredToTensor. A pending function is NOT an ABI failure merely
      // because the unstructured lowering is not supported yet. Keep the
      // temporary bridges and pending marker so the audit can report PARTIAL.
      // This does not silently change pointers or claim successful conversion.
      bool unresolvedMemory = false;
      func.walk([&](Operation *op) {
        unresolvedMemory |=
            isa<tts::GatherOp, tts::ScatterOp,
                tts::UnstructuredAtomicRMWOp,
                tts::MakeTensorPtrOp, tts::LoadOp, tts::StoreOp,
                triton::LoadOp, triton::StoreOp>(op);
      });
      if (unresolvedMemory)
        continue;

      if (func.getBody().empty() || !llvm::hasSingleElement(func.getBody())) {
        func.emitError("ArgToTensor expects one entry block");
        signalPassFailure();
        return;
      }
      Block &entry = func.getBody().front();

      // A residual unstructured access may still use a raw pointer argument
      // even after the other memory accesses have been tensorized.  Only
      // finalize ABI when every pointer argument has no users except for
      // validated pointer-to-tensor bridges.  This is deliberately a direct
      // use-def check in addition to the op-kind scan above: it covers future
      // unstructured op kinds as well as cases where an earlier pass leaves
      // a different pointer-consuming op behind.
      //
      // A partially converted function keeps tts.pending_arg_to_tensor.
      // Its remaining pointer accesses must be handled by a later lowering;
      // this pass must not reinterpret them as tensor uses or silently drop
      // their effects. Duplicate/malformed bridges are still diagnosed by the
      // validation loop below when all non-bridge users are gone.
      bool hasNonBridgePointerUse = false;
      for (BlockArgument arg : entry.getArguments()) {
        if (!isa<triton::PointerType>(arg.getType()))
          continue;
        for (Operation *user : arg.getUsers()) {
          auto bridge = dyn_cast<UnrealizedConversionCastOp>(user);
          if (!bridge || !bridge->hasAttr(kBridgeAttr) ||
              bridge->getNumOperands() != 1 ||
              bridge->getOperand(0) != arg ||
              bridge->getNumResults() != 1) {
            hasNonBridgePointerUse = true;
            break;
          }
        }
        if (hasNonBridgePointerUse)
          break;
      }
      if (hasNonBridgePointerUse)
        continue;

      // Validate everything BEFORE mutating types or deleting casts.
      SmallVector<ABIArgument> changes;
      for (BlockArgument arg : entry.getArguments()) {
        auto ptrType = dyn_cast<triton::PointerType>(arg.getType());
        if (!ptrType)
          continue;

        UnrealizedConversionCastOp bridge;
        for (Operation *user : arg.getUsers()) {
          auto candidate = dyn_cast<UnrealizedConversionCastOp>(user);
          if (!candidate || !candidate->hasAttr(kBridgeAttr) ||
              candidate->getNumOperands() != 1 ||
              candidate->getOperand(0) != arg ||
              candidate->getNumResults() != 1 || bridge) {
            func.emitError("pointer argument has unsupported uses or "
                           "multiple ArgToTensor bridges");
            signalPassFailure();
            return;
          }
          bridge = candidate;
        }

        RankedTensorType targetType;
        if (bridge) {
          targetType = dyn_cast<RankedTensorType>(bridge->getResult(0).getType());
        } else if (arg.use_empty()) {
          auto fallbackType = getUnusedPointerTensorType(func, arg);
          if (fallbackType)
            targetType = *fallbackType;
        }

        if (!targetType ||
            targetType.getElementType() != ptrType.getPointeeType()) {
          func.emitError("cannot determine validated parent tensor type "
                         "for pointer argument");
          signalPassFailure();
          return;
        }
        changes.push_back({arg, targetType, bridge});
      }

      auto returnOp = dyn_cast<func::ReturnOp>(entry.getTerminator());
      if (!returnOp || returnOp->getNumOperands() == 0 ||
          func.getFunctionType().getNumResults() != returnOp->getNumOperands()) {
        func.emitError("ArgToTensor expects consistent tensor returns");
        signalPassFailure();
        return;
      }
      for (unsigned i = 0; i < returnOp->getNumOperands(); ++i) {
        Type ty = returnOp->getOperand(i).getType();
        if (!isa<RankedTensorType>(ty) || func.getFunctionType().getResult(i) != ty) {
          func.emitError("inconsistent provisional output tensor type");
          signalPassFailure();
          return;
        }
      }
      if (returnOp->getNumOperands() > 1) {
        auto map = func->getAttrOfType<DenseI64ArrayAttr>("tts.output_args");
        if (!func->getAttrOfType<UnitAttr>("tts.assume_disjoint_args") || !map ||
            map.size() != returnOp->getNumOperands()) {
          func.emitError("missing multi-output ABI contract");
          signalPassFailure();
          return;
        }
        int64_t prev = -1;
        for (unsigned i = 0; i < map.size(); ++i) {
          int64_t arg = map[i];
          if (arg <= prev || arg < 0 || arg >= entry.getNumArguments() ||
              !llvm::any_of(changes, [&](const ABIArgument &info) {
                return info.original.getArgNumber() == static_cast<unsigned>(arg) &&
                       info.targetType == returnOp->getOperand(i).getType();
              })) {
            func.emitError("invalid multi-output argument mapping");
            signalPassFailure();
            return;
          }
          prev = arg;
        }
      }

      // Type change + SSA substitution. Each bridge is eliminated, not
      // lowered to a memory copy: the block argument IS the parent tensor.
      for (ABIArgument &info : changes) {
        info.original.setType(info.targetType);
        if (info.bridge) {
          info.bridge->getResult(0).replaceAllUsesWith(info.original);
          info.bridge.erase();
        }
      }

      SmallVector<Type> inputTypes;
      for (BlockArgument arg : entry.getArguments())
        inputTypes.push_back(arg.getType());
      OpBuilder builder(func);
      auto oldType = func.getFunctionType();
      func.setFunctionTypeAttr(TypeAttr::get(builder.getFunctionType(
          inputTypes, oldType.getResults())));
      func->removeAttr(kPendingABIAttr);
    }
  }
};

} // namespace

namespace mlir {
namespace triton {

std::unique_ptr<OperationPass<ModuleOp>> createArgToTensorPass() {
  return std::make_unique<ArgToTensorPass>();
}

void registerArgToTensorPass() { PassRegistration<ArgToTensorPass>(); }

} // namespace triton
} // namespace mlir
