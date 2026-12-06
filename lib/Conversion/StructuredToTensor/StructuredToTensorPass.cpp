//===----------------------------------------------------------------------===//
//
// Copyright (c) Meta Platforms, Inc. and affiliates, Microsoft Corporation.
// Licensed under the MIT license.
//
//===----------------------------------------------------------------------===//

#include "triton-shared/Conversion/StructuredToTensor/StructuredToTensor.h"
#include "triton-shared/Dialect/TritonStructured/IR/TritonStructuredDialect.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"



#include <optional>
#include <limits>

#define DEBUG_TYPE "structured-to-tensor"

using namespace mlir;

namespace mlir {
namespace triton {

#define GEN_PASS_DEF_STRUCTUREDTOTENSOR
#include "triton-shared/Conversion/StructuredToTensor/Passes.h.inc"

} // namespace triton
} // namespace mlir

namespace {

static constexpr StringLiteral kParentShapeAttr = "tts.parent_shape";
static constexpr StringLiteral kGridAttr = "tts.grid";
// Explicit caller contract, not inferred from distinct SSA pointer arguments.
static constexpr StringLiteral kDisjointArgsAttr = "tts.assume_disjoint_args";
static constexpr StringLiteral kOutputArgsAttr = "tts.output_args";
// Contract with the subsequent ArgToTensor pass. These temporary markers
// distinguish the intentional ABI bridges from unrelated unrealized casts.
static constexpr StringLiteral kArgBridgeAttr = "tts.arg_to_tensor_bridge";
static constexpr StringLiteral kPendingABIAttr = "tts.pending_arg_to_tensor";

struct TensorAccessInfo {
  tts::MakeTensorPtrOp makePtr;
  unsigned argNo;
  // V2 prototype: tile [1, BLOCK] with [0,1] strides and rectangular mask.
  bool maskedRowTile = false;
  int64_t rowWidth = 0;
  int64_t blockWidth = 0;

  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
};

/// Read explicitly supplied parent tensor metadata.
///
/// Example:
///
///   %arg0: !tt.ptr<f32> {
///     tts.parent_shape = array<i64: 256>
///   }
///
/// becomes:
///
///   tensor<256xf32>
///
static std::optional<RankedTensorType>
getExplicitParentTensorType(triton::FuncOp func,
                            BlockArgument arg) {
  auto ptrType =
      dyn_cast<triton::PointerType>(arg.getType());

  if (!ptrType)
    return std::nullopt;

  Attribute attr =
      func.getArgAttr(arg.getArgNumber(),
                      kParentShapeAttr);

  if (!attr)
    return std::nullopt;

  auto shapeAttr =
      dyn_cast<DenseI64ArrayAttr>(attr);

  if (!shapeAttr)
    return std::nullopt;

  ArrayRef<int64_t> shape =
      shapeAttr.asArrayRef();

  // First prototype: rank-1 only.
  if (shape.size() != 1)
    return std::nullopt;

  if (shape[0] <= 0)
    return std::nullopt;

  return RankedTensorType::get(
      shape,
      ptrType.getPointeeType());
}

/// If no explicit parent_shape exists, preserve the old V0 fast path.
///
/// Example:
///
///   size   = 128
///   offset = 0
///   stride = 1
///
/// can temporarily be treated as:
///
///   parent tensor = tensor<128xf32>
///
/// This is intentionally conservative.
static std::optional<RankedTensorType>
inferWholeTensorType(
    BlockArgument arg,
    ArrayRef<TensorAccessInfo> accesses) {

  auto ptrType =
      dyn_cast<triton::PointerType>(arg.getType());

  if (!ptrType)
    return std::nullopt;

  std::optional<int64_t> inferredSize;
  bool found = false;

  for (const TensorAccessInfo &access : accesses) {
    if (access.argNo != arg.getArgNumber())
      continue;

    found = true;

    if (access.offsets.size() != 1 ||
        access.sizes.size() != 1 ||
        access.strides.size() != 1)
      return std::nullopt;

    auto offset =
        getConstantIntValue(access.offsets[0]);
    auto size =
        getConstantIntValue(access.sizes[0]);
    auto stride =
        getConstantIntValue(access.strides[0]);

    if (!offset || !size || !stride)
      return std::nullopt;

    if (*offset != 0 ||
        *stride != 1 ||
        *size <= 0)
      return std::nullopt;

    if (inferredSize &&
        *inferredSize != *size)
      return std::nullopt;

    inferredSize = *size;
  }

  if (!found || !inferredSize)
    return std::nullopt;

  return RankedTensorType::get(
      {*inferredSize},
      ptrType.getPointeeType());
}

/// V2 recognizes a limited (but useful) RMSNorm-style access:
///   sizes [1, BLOCK], strides [0, 1], offsets [linearRowStart, 0],
///   non-wraparound shape [0, 0], with a logical last dimension WIDTH.
/// The memory offset is already in element units in TTS PtrAnalysis.
/// It must not be multiplied by the logical row stride a second time.
static std::optional<int64_t> getLogicalRowWidth(triton::FuncOp func,
                                                  unsigned argNo,
                                                  int64_t parentSize) {
  auto attr = dyn_cast_or_null<DenseI64ArrayAttr>(
      func.getArgAttr(argNo, "tts.logical_shape"));
  if (!attr || attr.asArrayRef().empty())
    return std::nullopt;
  int64_t width = attr.asArrayRef().back();
  if (width <= 0 || width > parentSize || parentSize % width != 0)
    return std::nullopt;
  auto strides = dyn_cast_or_null<DenseI64ArrayAttr>(
      func.getArgAttr(argNo, "tts.logical_strides"));
  if (!strides || strides.asArrayRef().size() != attr.asArrayRef().size())
    return std::nullopt;
  // This prototype treats the parent as a flat physical storage tensor.
  // Require dense row-major strides, not merely last-dimension stride 1.
  int64_t expectedStride = 1;
  for (int i = static_cast<int>(attr.asArrayRef().size()) - 1; i >= 0; --i) {
    if (attr.asArrayRef()[i] <= 0 ||
        strides.asArrayRef()[i] != expectedStride)
      return std::nullopt;
    if (expectedStride > parentSize / attr.asArrayRef()[i])
      return std::nullopt;
    expectedStride *= attr.asArrayRef()[i];
  }
  if (expectedStride != parentSize)
    return std::nullopt;
  return width;
}

static bool isSupportedRowMask(ArrayRef<OpFoldResult> dims, int64_t width) {
  if (dims.size() != 2)
    return false;
  const int64_t expected[2] = {1, width};
  for (int i = 0; i < 2; ++i) {
    if (auto c = getConstantIntValue(dims[i])) {
      if (*c != expected[i])
        return false;
      continue;
    }
    auto value = dyn_cast<Value>(dims[i]);
    auto sel = value ? value.getDefiningOp<arith::SelectOp>()
                     : arith::SelectOp{};
    if (!sel)
      return false;
    auto a = getConstantIntValue(sel.getTrueValue());
    auto b = getConstantIntValue(sel.getFalseValue());
    if (!a || !b || *a != expected[i] || *b != 0)
      return false;
  }
  return true;
}

// Prove that a contiguous multi-row tile covers only valid rows. Match the
// SSA chain generated by TTS for clamp(min(base+B,N), base)-base, where
// base = pid*B, offset = base*W, and N = grid.x*B. Do not accept tails,
// arbitrary masks, or an inferred alias contract.
static bool isFullMultiRowMask(triton::FuncOp func,
                               const TensorAccessInfo &access,
                               ArrayRef<OpFoldResult> dims) {
  auto b = getConstantIntValue(access.sizes[0]);
  int64_t w = access.rowWidth;
  auto grid = func->getAttrOfType<DenseI64ArrayAttr>(kGridAttr);
  auto parent = dyn_cast_or_null<DenseI64ArrayAttr>(
      func.getArgAttr(access.argNo, kParentShapeAttr));
  if (!b || *b <= 1 || w <= 0 || access.blockWidth != w ||
      !func->getAttrOfType<UnitAttr>(kDisjointArgsAttr) ||
      !grid || grid.size() != 3 || grid[0] <= 0 || grid[1] != 1 ||
      grid[2] != 1 || !parent || parent.size() != 1 ||
      *b > std::numeric_limits<int32_t>::max() / w ||
      grid[0] > std::numeric_limits<int32_t>::max() / (*b * w) ||
      parent[0] != grid[0] * *b * w || dims.size() != 2 ||
      getConstantIntValue(dims[1]) != w ||
      getConstantIntValue(access.strides[0]) != w)
    return false;
  int64_t rows = grid[0] * *b;
  auto off = dyn_cast<Value>(access.offsets[0]);
  auto offMul = off ? off.getDefiningOp<arith::MulIOp>() : arith::MulIOp{};
  if (!offMul || !off.getType().isIndex() ||
      getConstantIntValue(OpFoldResult(offMul->getOperand(1))) != w)
    return false;
  Value base = offMul->getOperand(0);
  auto cast = base.getDefiningOp<arith::IndexCastOp>();
  auto pidMul = cast ? cast->getOperand(0).getDefiningOp<arith::MulIOp>()
                     : arith::MulIOp{};
  auto pid = pidMul ? pidMul->getOperand(0).getDefiningOp<triton::GetProgramIdOp>()
                    : triton::GetProgramIdOp{};
  if (!pid || static_cast<unsigned>(pid.getAxis()) != 0 ||
      !pidMul->getResult(0).getType().isInteger(32) ||
      getConstantIntValue(OpFoldResult(pidMul->getOperand(1))) != *b)
    return false;
  Value extent = dyn_cast<Value>(dims[0]);
  auto sub = extent ? extent.getDefiningOp<arith::SubIOp>() : arith::SubIOp{};
  auto max = sub ? sub->getOperand(0).getDefiningOp<arith::MaxSIOp>()
                 : arith::MaxSIOp{};
  auto min = max ? max->getOperand(0).getDefiningOp<arith::MinSIOp>()
                 : arith::MinSIOp{};
  auto add = min ? min->getOperand(0).getDefiningOp<arith::AddIOp>()
                 : arith::AddIOp{};
  return sub && max && min && add && sub->getOperand(1) == base &&
         max->getOperand(1) == base && add->getOperand(0) == base &&
         getConstantIntValue(OpFoldResult(add->getOperand(1))) == *b &&
         getConstantIntValue(OpFoldResult(min->getOperand(1))) == rows;
}

/// For this first prototype the mask on a row dimension must be either the
/// full valid extent or a select(condition, full_extent, 0). The two dimensions
/// may have different conditions, in which case both must be true.
/// This is deliberately NOT a general-purpose arbitrary mask lowering.
static FailureOr<Value> buildRowMaskGuard(OpBuilder &builder, Location loc,
                                          ArrayRef<OpFoldResult> maskDims,
                                          int64_t width) {
  if (maskDims.size() != 2)
    return failure();
  Value guard;
  int64_t expected[2] = {1, width};
  for (int d = 0; d < 2; ++d) {
    if (auto constant = getConstantIntValue(maskDims[d])) {
      if (*constant != expected[d])
        return failure();
      continue;
    }
    auto raw = dyn_cast<Value>(maskDims[d]);
    auto select = raw ? raw.getDefiningOp<arith::SelectOp>()
                      : arith::SelectOp{};
    if (!select)
      return failure();
    auto full = getConstantIntValue(select.getTrueValue());
    auto zero = getConstantIntValue(select.getFalseValue());
    if (!full || !zero || *full != expected[d] || *zero != 0)
      return failure();
    Value cond = select.getCondition();
    guard = guard ? arith::AndIOp::create(builder, loc, guard, cond).getResult()
                  : cond;
  }
  return guard; // null Value means unconditional full-width mask.
}

/// Convert the two-dimensional masked load to a value-producing tensor.
/// tensor.generate contains a predicated scalar extract, which is a
/// correctness-first lowering (not yet a performant vectorized lowering).
static Value lowerMaskedRowLoad(OpBuilder &builder, tts::LoadOp load,
                                Value parent, const TensorAccessInfo &access) {
  Location loc = load.getLoc();
  auto resultType = dyn_cast<RankedTensorType>(load.getResult().getType());
  int64_t tileRows = *getConstantIntValue(access.sizes[0]);
  if (!resultType || resultType.getRank() != 2 ||
      resultType.getShape()[0] != tileRows ||
      resultType.getShape()[1] != access.blockWidth)
    return {};

  // Unmasked loads do not require an `other` value.
  bool hasMask = load.hasMask();
  auto dims = load.getMixedMaskDims();
  Value other = load.getOther();

  if (hasMask) {
    if (dims.size() != 2 || !other ||
        other.getType() != resultType.getElementType())
      return {};
  } else if (!dims.empty() || other) {
    return {};
  }

  auto parentTy = cast<RankedTensorType>(parent.getType());
  if (parentTy.getRank() != 1)
    return {};
  Value offset = getValueOrCreateConstantIndexOp(builder, loc, access.offsets[0]);
  if (tileRows > 1) {
    // Phase 2 proved this full tile is in bounds and the mask is all true.
    int64_t elements = tileRows * access.rowWidth;
    auto flatTy = RankedTensorType::get({elements}, resultType.getElementType());
    SmallVector<OpFoldResult> offsets{offset};
    SmallVector<OpFoldResult> sizes{builder.getIndexAttr(elements)};
    SmallVector<OpFoldResult> strides{builder.getIndexAttr(1)};
    Value flat = tensor::ExtractSliceOp::create(builder, loc, flatTy, parent,
                                                offsets, sizes, strides).getResult();
    SmallVector<ReassociationIndices> groups{{0, 1}};
    return tensor::ExpandShapeOp::create(builder, loc, resultType, flat,
                                         groups).getResult();
  }
  Value mask0, mask1;
  if (hasMask) {
    mask0 = getValueOrCreateConstantIndexOp(builder, loc, dims[0]);
    mask1 = getValueOrCreateConstantIndexOp(builder, loc, dims[1]);
  }
  Value parentSize = arith::ConstantIndexOp::create(
      builder, loc, parentTy.getShape()[0]);
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);

  auto gen = tensor::GenerateOp::create(
      builder, loc, resultType, ValueRange{},
      [=](OpBuilder &b, Location bodyLoc, ValueRange ivs) {
        Value index = arith::AddIOp::create(
            b, bodyLoc, offset, ivs[1]);

        if (!hasMask) {
          // Unmasked memory accesses must be in bounds.
          Value extracted = tensor::ExtractOp::create(
              b, bodyLoc, parent, ValueRange{index});

          tensor::YieldOp::create(b, bodyLoc, extracted);
          return;
        }

        Value inRow = arith::CmpIOp::create(
            b, bodyLoc, arith::CmpIPredicate::ult, ivs[0], mask0);
        Value inCol = arith::CmpIOp::create(
            b, bodyLoc, arith::CmpIPredicate::ult, ivs[1], mask1);
        Value nonnegative = arith::CmpIOp::create(
            b, bodyLoc, arith::CmpIPredicate::sge, index, zero);
        Value insideStorage = arith::CmpIOp::create(
            b, bodyLoc, arith::CmpIPredicate::slt, index, parentSize);
        Value active = arith::AndIOp::create(b, bodyLoc, inRow, inCol);
        active = arith::AndIOp::create(b, bodyLoc, active, nonnegative);
        active = arith::AndIOp::create(b, bodyLoc, active, insideStorage);
        auto ifOp = scf::IfOp::create(
            b, bodyLoc, TypeRange{resultType.getElementType()}, active, true);
        {
          OpBuilder thenB = OpBuilder::atBlockBegin(&ifOp.getThenRegion().front());
          Value value = tensor::ExtractOp::create(
              thenB, bodyLoc, parent, ValueRange{index});
          scf::YieldOp::create(thenB, bodyLoc, ValueRange{value});
        }
        {
          OpBuilder elseB = OpBuilder::atBlockBegin(&ifOp.getElseRegion().front());
          scf::YieldOp::create(elseB, bodyLoc, ValueRange{other});
        }
        tensor::YieldOp::create(b, bodyLoc, ifOp.getResult(0));
      });
  return gen.getResult();
}

/// Store only WIDTH elements from tensor<1xBLOCKxT> to flattened parent.
/// The dynamic mask is accepted only when it can be proven full-width/empty.
/// It is guarded by scf.if so an inactive row cannot write out of bounds.
static FailureOr<Value> lowerMaskedRowStore(OpBuilder &builder,
                                            tts::StoreOp store,
                                            Value parent,
                                            const TensorAccessInfo &access) {
  Location loc = store.getLoc();
  int64_t tileRows = *getConstantIntValue(access.sizes[0]);
  int64_t elements = tileRows * access.rowWidth;
  Value guard;
  if (tileRows == 1) {
    auto checked = buildRowMaskGuard(builder, loc, store.getMixedMaskDims(),
                                     access.rowWidth);
    if (failed(checked)) return failure();
    guard = *checked;
  }
  // The multi-row path is admitted only by isFullMultiRowMask.
  Value offset = getValueOrCreateConstantIndexOp(builder, loc, access.offsets[0]);
  auto rowType = RankedTensorType::get(
      {elements},
      cast<RankedTensorType>(parent.getType()).getElementType());
  SmallVector<OpFoldResult> tileOffsets{builder.getIndexAttr(0),
                                         builder.getIndexAttr(0)};
  SmallVector<OpFoldResult> tileSizes{builder.getIndexAttr(1),
                                       builder.getIndexAttr(access.rowWidth)};
  SmallVector<OpFoldResult> tileStrides{builder.getIndexAttr(1),
                                         builder.getIndexAttr(1)};
  Value flat;
  if (tileRows == 1) {
    flat = tensor::ExtractSliceOp::create(builder, loc, rowType,
                                          store.getValue(), tileOffsets,
                                          tileSizes, tileStrides).getResult();
  } else {
    SmallVector<ReassociationIndices> groups{{0, 1}};
    flat = tensor::CollapseShapeOp::create(builder, loc, rowType,
                                          store.getValue(), groups).getResult();
  }
  SmallVector<OpFoldResult> dstOffsets{offset};
  SmallVector<OpFoldResult> dstSizes{builder.getIndexAttr(elements)};
  SmallVector<OpFoldResult> dstStrides{builder.getIndexAttr(1)};

  // In addition to the rectangular mask, ensure the selected WIDTH-element
  // row lies within the flattened storage before performing insert_slice.
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value widthV = arith::ConstantIndexOp::create(builder, loc, elements);
  Value sizeV = arith::ConstantIndexOp::create(
      builder, loc, cast<RankedTensorType>(parent.getType()).getShape()[0]);
  Value end = arith::AddIOp::create(builder, loc, offset, widthV);
  Value nonnegative = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::sge, offset, zero);
  Value inside = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::sle, end, sizeV);
  Value active = arith::AndIOp::create(builder, loc, nonnegative, inside);
  if (guard)
    active = arith::AndIOp::create(builder, loc, active, guard);
  auto ifOp = scf::IfOp::create(builder, loc, TypeRange{parent.getType()},
                                active, true);
  {
    OpBuilder thenB = OpBuilder::atBlockBegin(&ifOp.getThenRegion().front());
    Value updated = tensor::InsertSliceOp::create(
        thenB, loc, flat, parent, dstOffsets, dstSizes, dstStrides);
    scf::YieldOp::create(thenB, loc, ValueRange{updated});
  }
  {
    OpBuilder elseB = OpBuilder::atBlockBegin(&ifOp.getElseRegion().front());
    scf::YieldOp::create(elseB, loc, ValueRange{parent});
  }
  return ifOp.getResult(0);
}

/// V3: Run a masked row-tile Triton program over the complete launch grid.
///
/// Unlike the rank-1 fast path, the row-tile store returns scf.if, not a
/// direct tensor.insert_slice. A loop-carried tensor is therefore a safe,
/// correctness-first representation of all per-program updates. We deliberately
/// use scf.for rather than scf.forall until independent, non-overlapping writes
/// are proven. This is a serial semantic lowering, not a performance lowering.
static LogicalResult lowerMaskedRowGridToFor(triton::FuncOp func) {
  auto gridAttr = func->getAttrOfType<DenseI64ArrayAttr>(kGridAttr);
  if (!gridAttr)
    return success(); // Explicitly retain per-program semantics.
  ArrayRef<int64_t> grid = gridAttr.asArrayRef();
  if (grid.size() != 3 || grid[0] <= 0 || grid[1] != 1 || grid[2] != 1) {
    func.emitError("masked row-tile grid lowering only supports [N,1,1]");
    return failure();
  }
  if (func.getBody().empty() || !llvm::hasSingleElement(func.getBody())) {
    func.emitError("masked row-tile grid lowering expects one block");
    return failure();
  }
  Block &entry = func.getBody().front();
  auto returnOp = dyn_cast<triton::ReturnOp>(entry.getTerminator());
  if (!returnOp || returnOp->getNumOperands() == 0) {
    func.emitError("masked row-tile grid lowering expects tensor returns");
    return failure();
  }
  SmallVector<Value> outputParents;
  SmallVector<scf::IfOp> storeIfs;
  for (Value result : returnOp->getOperands()) {
    auto storeIf = result.getDefiningOp<scf::IfOp>();
    if (!storeIf || storeIf->getBlock() != &entry ||
        storeIf->getNumResults() != 1 || storeIf.getThenRegion().empty() ||
        storeIf.getElseRegion().empty()) {
      func.emitError("expected each masked store to produce a one-result scf.if");
      return failure();
    }
    auto thenYield = dyn_cast<scf::YieldOp>(storeIf.getThenRegion().front().getTerminator());
    auto elseYield = dyn_cast<scf::YieldOp>(storeIf.getElseRegion().front().getTerminator());
    if (!thenYield || !elseYield || thenYield.getNumOperands() != 1 ||
        elseYield.getNumOperands() != 1) return failure();
    auto insert = thenYield.getOperand(0).getDefiningOp<tensor::InsertSliceOp>();
    if (!insert || insert.getDest() != elseYield.getOperand(0)) return failure();
    Value parent = insert.getDest();
    auto bridge = parent.getDefiningOp<UnrealizedConversionCastOp>();
    if (!bridge || !bridge->hasAttr(kArgBridgeAttr) ||
        bridge->getNumOperands() != 1 || bridge->getNumResults() != 1 ||
        !isa<BlockArgument>(bridge->getOperand(0)) ||
        llvm::is_contained(outputParents, parent)) {
      func.emitError("masked-store outputs must have distinct ABI bridges");
      return failure();
    }
    outputParents.push_back(parent);
    storeIfs.push_back(storeIf);
  }

  SmallVector<triton::GetProgramIdOp> pids;
  SmallVector<triton::GetNumProgramsOp> nums;
  func.walk([&](triton::GetProgramIdOp op) { pids.push_back(op); });
  func.walk([&](triton::GetNumProgramsOp op) { nums.push_back(op); });
  if (pids.empty()) {
    func.emitError("masked row-tile grid lowering expects program_id");
    return failure();
  }
  for (auto op : pids) {
    if (op->getBlock() != &entry || static_cast<unsigned>(op.getAxis()) >= 3) {
      func.emitError("program_id must occur in entry block");
      return failure();
    }
  }
  for (auto op : nums) {
    if (op->getBlock() != &entry || static_cast<unsigned>(op.getAxis()) >= 3) {
      func.emitError("num_programs must occur in entry block");
      return failure();
    }
  }
  Operation *firstLaunchOp = nullptr;
  for (Operation &op : entry.without_terminator()) {
    if (isa<triton::GetProgramIdOp, triton::GetNumProgramsOp>(&op)) {
      firstLaunchOp = &op;
      break;
    }
  }
  if (!firstLaunchOp || llvm::any_of(storeIfs, [&](scf::IfOp storeIf) {
        return !firstLaunchOp->isBeforeInBlock(storeIf.getOperation());
      })) {
    func.emitError("launch operation must precede the masked store");
    return failure();
  }

  OpBuilder builder(firstLaunchOp);
  Location loc = firstLaunchOp->getLoc();
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value upper = arith::ConstantIndexOp::create(builder, loc, grid[0]);
  Value one = arith::ConstantIndexOp::create(builder, loc, 1);
  auto loop = scf::ForOp::create(builder, loc, zero, upper, one,
                                  ValueRange(outputParents));
  Block *body = loop.getBody();
  OpBuilder bodyBuilder = OpBuilder::atBlockBegin(body);
  scf::YieldOp::create(bodyBuilder, loc, returnOp->getOperands());
  Operation *yieldOp = body->getTerminator();

  // Move the program's body into the loop, leaving only definitions that
  // dominate the first launch operation outside. The original tt.return
  // remains in the function entry and will receive the whole-loop result.
  for (Operation *op = firstLaunchOp; op != returnOp.getOperation();) {
    Operation *next = op->getNextNode();
    op->moveBefore(yieldOp);
    op = next;
  }

  // Make all reads/writes through the output parent observe the previously
  // updated version from the preceding loop iteration. Do not rewrite the
  // scf.for init operand, which must remain the original parent tensor.
  for (unsigned i = 0; i < outputParents.size(); ++i)
    for (OpOperand &use : llvm::make_early_inc_range(outputParents[i].getUses())) {
      if (loop->isProperAncestor(use.getOwner()))
        use.set(loop.getRegionIterArgs()[i]);
    }

  for (auto pid : pids) {
    OpBuilder b(pid);
    unsigned axis = static_cast<unsigned>(pid.getAxis());
    Value iv = loop.getInductionVar();
    if (axis != 0)
      iv = arith::ConstantIndexOp::create(b, pid.getLoc(), 0).getResult();
    Value replacement = arith::IndexCastOp::create(
        b, pid.getLoc(), b.getI32Type(), iv).getResult();
    pid.getResult().replaceAllUsesWith(replacement);
    pid.erase();
  }
  for (auto num : nums) {
    OpBuilder b(num);
    unsigned axis = static_cast<unsigned>(num.getAxis());
    Value replacement = arith::ConstantIntOp::create(
        b, num.getLoc(), grid[axis], 32).getResult();
    num.getResult().replaceAllUsesWith(replacement);
    num.erase();
  }
  returnOp->setOperands(loop->getResults());
  return success();
}

static LogicalResult
lowerGridToForall(triton::FuncOp func) {
  auto gridAttr =
      func->getAttrOfType<DenseI64ArrayAttr>(
          kGridAttr);

  // No launch metadata:
  // keep program-level semantics.
  if (!gridAttr)
    return success();

  ArrayRef<int64_t> grid =
      gridAttr.asArrayRef();

  // Triton launch grid is always represented as:
  //
  //   [grid_x, grid_y, grid_z]
  //
  if (grid.size() != 3 ||
      grid[0] <= 0 ||
      grid[1] <= 0 ||
      grid[2] <= 0) {
    func.emitError(
        "tts.grid must contain three positive "
        "dimensions [x, y, z]");
    return failure();
  }

  if (func.getBody().empty())
    return failure();

  Block &entry =
      func.getBody().front();

  // ----------------------------------------------------------
  // Collect launch-related Triton operations.
  //
  //   tt.get_program_id x/y/z
  //   tt.get_num_programs x/y/z
  // ----------------------------------------------------------
  SmallVector<triton::GetProgramIdOp>
      pidOps;

  SmallVector<triton::GetNumProgramsOp>
      numProgramOps;

  func.walk(
      [&](triton::GetProgramIdOp op) {
        pidOps.push_back(op);
      });

  func.walk(
      [&](triton::GetNumProgramsOp op) {
        numProgramOps.push_back(op);
      });

  // Current whole-kernel lowering is only needed when
  // the kernel actually uses program IDs.
  if (pidOps.empty()) {
    func.emitError(
        "grid lowering currently expects at least "
        "one tt.get_program_id");
    return failure();
  }

  // ----------------------------------------------------------
  // V1 restriction:
  //
  // launch-related operations must all live directly in the
  // entry block.
  //
  // We can relax this later for control-flow-heavy kernels.
  // ----------------------------------------------------------
  for (triton::GetProgramIdOp op :
       pidOps) {
    if (op->getBlock() != &entry) {
      func.emitError(
          "tt.get_program_id must be in the "
          "entry block for now");
      return failure();
    }

    unsigned axis =
        static_cast<unsigned>(
            op.getAxis());

    if (axis >= 3) {
      func.emitError(
          "invalid program_id axis");
      return failure();
    }
  }

  for (triton::GetNumProgramsOp op :
       numProgramOps) {
    if (op->getBlock() != &entry) {
      func.emitError(
          "tt.get_num_programs must be in the "
          "entry block for now");
      return failure();
    }

    unsigned axis =
        static_cast<unsigned>(
            op.getAxis());

    if (axis >= 3) {
      func.emitError(
          "invalid num_programs axis");
      return failure();
    }
  }

  // ----------------------------------------------------------
  // Current StructuredToTensor output:
  //
  //   %result = tensor.insert_slice ...
  //   tt.return %result
  //
  // The insert_slice will become
  // tensor.parallel_insert_slice inside scf.forall.
  // ----------------------------------------------------------
  auto returnOp =
      dyn_cast<triton::ReturnOp>(
          entry.getTerminator());

  if (!returnOp ||
      returnOp->getNumOperands() != 1) {
    func.emitError(
        "expected exactly one tensor return "
        "before grid lowering");
    return failure();
  }

  auto insertSlice =
      returnOp.getOperand(0)
          .getDefiningOp<
              tensor::InsertSliceOp>();

  if (!insertSlice) {
    func.emitError(
        "expected returned tensor to be "
        "defined by tensor.insert_slice");
    return failure();
  }

  if (insertSlice->getBlock() !=
      &entry) {
    func.emitError(
        "tensor.insert_slice must be in "
        "the entry block for now");
    return failure();
  }

  Value insertSource =
      insertSlice.getSource();

  Value insertDest =
      insertSlice.getDest();

  auto insertOffsets =
      insertSlice.getMixedOffsets();

  auto insertSizes =
      insertSlice.getMixedSizes();

  auto insertStrides =
      insertSlice.getMixedStrides();

  // For this prototype the destination is expected
  // to be the original whole output Tensor argument.
  // The parent tensor is now produced by a temporary ABI bridge,
  // rather than being the argument itself. Trace it back to the pointer
  // argument to ensure the forall output still belongs to this function.
  Value sourceArg = insertDest;
  if (auto bridge =
          insertDest.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (!bridge->hasAttr(kArgBridgeAttr) ||
        bridge->getNumOperands() != 1 ||
        bridge->getNumResults() != 1) {
      func.emitError("unexpected tensor-to-pointer bridge in forall output");
      return failure();
    }
    sourceArg = bridge->getOperand(0);
  }

  auto destArg = dyn_cast<BlockArgument>(sourceArg);
  if (!destArg || destArg.getOwner() != &entry) {
    func.emitError(
        "forall output destination must originate from a function argument");
    return failure();
  }

  // ----------------------------------------------------------
  // Find the first launch-related operation in block order.
  //
  // Everything from here through the final insert_slice is
  // the Triton program body that must move inside scf.forall.
  // ----------------------------------------------------------
  Operation *firstLaunchOp =
      nullptr;

  for (Operation &op :
       entry.without_terminator()) {
    if (isa<triton::GetProgramIdOp,
            triton::GetNumProgramsOp>(
            &op)) {
      firstLaunchOp = &op;
      break;
    }
  }

  if (!firstLaunchOp) {
    func.emitError(
        "could not locate launch operation");
    return failure();
  }

  if (!firstLaunchOp->isBeforeInBlock(
          insertSlice)) {
    func.emitError(
        "launch operations must dominate "
        "the output store");
    return failure();
  }

  // ----------------------------------------------------------
  // Create a full 3-D normalized forall:
  //
  //   scf.forall (%x, %y, %z)
  //       in (grid_x, grid_y, grid_z)
  //
  // lower bounds = 0
  // steps        = 1
  // ----------------------------------------------------------
  OpBuilder builder(firstLaunchOp);

  SmallVector<OpFoldResult>
      upperBounds{
          builder.getIndexAttr(grid[0]),
          builder.getIndexAttr(grid[1]),
          builder.getIndexAttr(grid[2])};

  scf::ForallOp forallOp =
      scf::ForallOp::create(
          builder,
          firstLaunchOp->getLoc(),
          upperBounds,
          ValueRange{insertDest},
          std::nullopt);

  SmallVector<Value> inductionVars =
      forallOp.getInductionVars();

  assert(inductionVars.size() == 3);

  BlockArgument sharedOut =
      forallOp.getRegionIterArgs()[0];

  // ----------------------------------------------------------
  // Move the Triton program body into scf.forall.
  //
  // Constants before firstLaunchOp remain outside and are
  // captured by the forall body.
  // ----------------------------------------------------------
  Operation *stop =
      insertSlice.getOperation();

  for (Operation *op =
           firstLaunchOp;
       op != stop;) {
    Operation *next =
        op->getNextNode();

    op->moveBefore(
        forallOp.getTerminator());

    op = next;
  }

  // ----------------------------------------------------------
  // Replace:
  //
  //   tt.get_program_id x -> IV[0]
  //   tt.get_program_id y -> IV[1]
  //   tt.get_program_id z -> IV[2]
  //
  // Triton program_id returns i32 whereas scf.forall IVs are
  // index, so insert index_cast.
  // ----------------------------------------------------------
  for (triton::GetProgramIdOp op :
       pidOps) {
    unsigned axis =
        static_cast<unsigned>(
            op.getAxis());

    OpBuilder bodyBuilder(op);

    Value pidI32 =
        arith::IndexCastOp::create(
            bodyBuilder,
            op.getLoc(),
            bodyBuilder.getI32Type(),
            inductionVars[axis])
            .getResult();

    op.getResult()
        .replaceAllUsesWith(
            pidI32);

    op.erase();
  }

  // ----------------------------------------------------------
  // Replace:
  //
  //   tt.get_num_programs x -> grid_x
  //   tt.get_num_programs y -> grid_y
  //   tt.get_num_programs z -> grid_z
  //
  // Because tts.grid is currently static metadata, these
  // become ordinary i32 constants.
  // ----------------------------------------------------------
  for (triton::GetNumProgramsOp op :
       numProgramOps) {
    unsigned axis =
        static_cast<unsigned>(
            op.getAxis());

    OpBuilder bodyBuilder(op);

    Value gridSize =
        arith::ConstantIntOp::create(
            bodyBuilder,
            op.getLoc(),
            grid[axis],
            32)
            .getResult();

    op.getResult()
        .replaceAllUsesWith(
            gridSize);

    op.erase();
  }

  // ----------------------------------------------------------
  // Replace the original tensor.insert_slice with the parallel
  // combining operation of scf.forall.
  // ----------------------------------------------------------
  OpBuilder parallelBuilder(
      func.getContext());

  parallelBuilder
      .setInsertionPointToEnd(
          forallOp.getTerminator()
              .getBody());

  tensor::ParallelInsertSliceOp::create(
      parallelBuilder,
      insertSlice.getLoc(),
      insertSource,
      sharedOut,
      insertOffsets,
      insertSizes,
      insertStrides);

  // scf.forall now returns the complete whole Tensor.
  returnOp->setOperand(
      0,
      forallOp.getResult(0));

  insertSlice.erase();

  return success();
}

/// Produce a provisional standard func.func with POINTER inputs and a TENSOR
/// result.  Triton tt.return cannot represent arbitrary-sized parent tensors.
/// The subsequent ArgToTensor pass will finalize the INPUT ABI and remove
/// builtin.unrealized_conversion_cast bridges.  This split deliberately
/// leaves the verified Qwen tensor/grid rewriting unchanged.
static void convertToStandardFunc(triton::FuncOp tritonFunc) {
  OpBuilder builder(tritonFunc);
  auto nameAttr =
      tritonFunc->getAttrOfType<StringAttr>("sym_name");
  assert(nameAttr && "expected symbol name on tt.func");

  auto stdFunc = func::FuncOp::create(
      builder, tritonFunc.getLoc(), nameAttr.getValue(),
      tritonFunc.getFunctionType());

  // Preserve argument metadata, visibility, and any pass-specific attrs.
  // The new op already owns its name and converted function_type.
  for (NamedAttribute attr : tritonFunc->getAttrs()) {
    StringRef key = attr.getName().getValue();
    if (key == "sym_name" || key == "function_type")
      continue;
    stdFunc->setAttr(attr.getName(), attr.getValue());
  }

  // Final input ABI conversion must happen in --arg-to-tensor.
  stdFunc->setAttr(kPendingABIAttr, UnitAttr::get(tritonFunc.getContext()));
  stdFunc.getBody().takeBody(tritonFunc.getBody());

  // The preceding grid-lowering helper expects tt.return. Replace it
  // only after lowering the launch to scf.forall (when applicable).
  auto oldReturn = dyn_cast<triton::ReturnOp>(
      stdFunc.getBody().front().getTerminator());
  assert(oldReturn && "expected tt.return after memory lowering");
  OpBuilder returnBuilder(oldReturn);
  func::ReturnOp::create(returnBuilder, oldReturn.getLoc(),
                         oldReturn.getOperands());
  oldReturn.erase();
  tritonFunc.erase();
}

class StructuredToTensorPass
    : public triton::impl::StructuredToTensorBase<
          StructuredToTensorPass> {
public:
  // The pass creates provisional func.func and func.return. Load the dialect
  // before the pass executes, even when input contains only tt.func.
  void getDependentDialects(DialectRegistry &registry) const override {
    triton::impl::StructuredToTensorBase<
        StructuredToTensorPass>::getDependentDialects(registry);
    registry.insert<func::FuncDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // convertToStandardFunc erases each successfully rewritten tt.func.
    for (triton::FuncOp func :
         llvm::make_early_inc_range(module.getOps<triton::FuncOp>())) {

      if (func.getBody().empty())
        continue;

      Block &entry = func.getBody().front();

      bool supported = true;

      SmallVector<TensorAccessInfo> accesses;

      // --------------------------------------------------------
      // Phase 1:
      //
      // Analyze tts.make_tptr while all function arguments are
      // still !tt.ptr<T>.
      // --------------------------------------------------------
      func.walk([&](tts::MakeTensorPtrOp makePtr) {
        if (!supported)
          return;

        Value base =
            makePtr->getOperand(0);

        auto baseArg =
            dyn_cast<BlockArgument>(base);

        if (!baseArg ||
            baseArg.getOwner() != &entry) {
          supported = false;
          return;
        }

        auto sizes =
            makePtr.getMixedSizes();
        auto strides =
            makePtr.getMixedStrides();
        auto offsets =
            makePtr.getMixedOffsets();
        auto ttsShape =
            makePtr.getMixedShape();

        if (!makePtr.getOrder().empty()) {
          supported = false;
          return;
        }
        // Preserve the original rank-1 fast path, and add exactly one
        // rank-2 row-tile case used by Qwen RMSNorm.
        bool rowTile = false;
        int64_t rowWidth = 0, blockWidth = 0;
        if (sizes.size() == 1 && strides.size() == 1 &&
            offsets.size() == 1 && ttsShape.size() == 1) {
          if (getConstantIntValue(ttsShape[0]) != 0 ||
              getConstantIntValue(strides[0]) != 1 ||
              !getConstantIntValue(sizes[0]) ||
              *getConstantIntValue(sizes[0]) <= 0) {
            supported = false;
            return;
          }
        } else if (sizes.size() == 2 && strides.size() == 2 &&
                   offsets.size() == 2 && ttsShape.size() == 2) {
          auto s0 = getConstantIntValue(sizes[0]);
          auto s1 = getConstantIntValue(sizes[1]);
          auto st0 = getConstantIntValue(strides[0]);
          auto st1 = getConstantIntValue(strides[1]);
          auto off1 = getConstantIntValue(offsets[1]);
          if (getConstantIntValue(ttsShape[0]) != 0 ||
              getConstantIntValue(ttsShape[1]) != 0 ||
              !s0 || *s0 <= 0 || !s1 || *s1 <= 0 ||
              !st0 || !st1 || *st1 != 1 ||
              (*s0 == 1 && *st0 != 0) ||
              !off1 || *off1 != 0) {
            supported = false;
            return;
          }
          auto parentShape = dyn_cast_or_null<DenseI64ArrayAttr>(
              func.getArgAttr(baseArg.getArgNumber(), kParentShapeAttr));
          if (!parentShape || parentShape.asArrayRef().size() != 1) {
            supported = false;
            return;
          }
          auto width = getLogicalRowWidth(func, baseArg.getArgNumber(),
                                          parentShape.asArrayRef()[0]);
          if (!width || *width > *s1 ||
              (*s0 > 1 && (*width != *s1 || *st0 != *width))) {
            supported = false;
            return;
          }
          rowTile = true;
          rowWidth = *width;
          blockWidth = *s1;
        } else {
          supported = false;
          return;
        }
        accesses.push_back(
            TensorAccessInfo{
                makePtr,
                baseArg.getArgNumber(),
                rowTile,
                rowWidth,
                blockWidth,
                std::move(offsets),
                std::move(sizes),
                std::move(strides)});
      });

      if (!supported ||
          accesses.empty())
        continue;

      // --------------------------------------------------------
      // Phase 2:
      //
      // Only support:
      //
      //   make_tptr -> tts.load
      //   make_tptr -> tts.store
      //
      // Supports unmasked rank-1 and a guarded masked row-tile case.
      // --------------------------------------------------------
      unsigned storeCount = 0;
      SmallVector<tts::StoreOp> plannedStores;
      SmallVector<tts::LoadOp> plannedLoads;
      SmallVector<unsigned> outputArgs;
      SmallVector<const TensorAccessInfo *> storeAccesses;

      for (TensorAccessInfo &access :
           accesses) {

        Value ptrResult =
            access.makePtr->getResult(0);

        for (Operation *user :
             ptrResult.getUsers()) {

          if (auto load =
                  dyn_cast<tts::LoadOp>(user)) {

            if (access.maskedRowTile) {
              auto mask = load.getMixedMaskDims();
              auto resTy = dyn_cast<RankedTensorType>(
                  load.getResult().getType());

              int64_t tileRows = *getConstantIntValue(access.sizes[0]);
              if (!resTy || resTy.getRank() != 2 ||
                  resTy.getShape()[0] != tileRows ||
                  resTy.getShape()[1] != access.blockWidth) {
                supported = false;
                break;
              }

              if (load.hasMask()) {
                if (mask.size() != 2 || !load.getOther() ||
                    load.getOther().getType() != resTy.getElementType() ||
                    !(tileRows == 1 ? isSupportedRowMask(mask, access.rowWidth)
                                     : isFullMultiRowMask(func, access, mask))) {
                  supported = false;
                  break;
                }
              } else if (tileRows > 1 || !mask.empty() || load.getOther()) {
                supported = false;
                break;
              }
            } else if (load.hasMask() || load.getOther()) {
              supported = false;
              break;
            }
            plannedLoads.push_back(load);
            continue;
          }

          if (auto store =
                  dyn_cast<tts::StoreOp>(user)) {

            if (access.maskedRowTile) {
              auto valTy = dyn_cast<RankedTensorType>(store.getValue().getType());
              int64_t tileRows = *getConstantIntValue(access.sizes[0]);
              if (!valTy || valTy.getRank() != 2 ||
                  valTy.getShape()[0] != tileRows ||
                  valTy.getShape()[1] != access.blockWidth ||
                  !(tileRows == 1
                      ? isSupportedRowMask(store.getMixedMaskDims(), access.rowWidth)
                      : isFullMultiRowMask(func, access, store.getMixedMaskDims()))) {
                supported = false;
                break;
              }
            } else if (store.hasMask()) {
              supported = false;
              break;
            }
            ++storeCount;
            plannedStores.push_back(store);
            outputArgs.push_back(access.argNo);
            storeAccesses.push_back(&access);
            continue;
          }

          supported = false;
          break;
        }

        if (!supported)
          break;
      }

      if (!supported || storeCount == 0)
        continue;
      bool multiRow = llvm::any_of(accesses, [](const TensorAccessInfo &a) {
        return a.maskedRowTile && getConstantIntValue(a.sizes[0]).value_or(0) > 1;
      });
      if (multiRow) {
        if (storeCount != 1 || !storeAccesses.front()->maskedRowTile ||
            getConstantIntValue(storeAccesses.front()->sizes[0]).value_or(0) <= 1 ||
            plannedStores.front()->getBlock() != &entry)
          continue;
        const auto &out = *storeAccesses.front();
        for (auto load : plannedLoads)
          if (load->getBlock() != &entry ||
              !load->isBeforeInBlock(plannedStores.front().getOperation()))
            supported = false;
        for (const auto &a : accesses) {
          if (!a.maskedRowTile || (a.argNo == out.argNo &&
              (a.sizes != out.sizes || a.strides != out.strides ||
               a.offsets != out.offsets)))
            supported = false;
          // Other inputs may only be full multi-row accesses or a static
          // read-only row shared by all programs (the attention mask).
          if (a.argNo != out.argNo &&
              getConstantIntValue(a.sizes[0]) == 1 &&
              (getConstantIntValue(a.offsets[0]) != 0 ||
               a.blockWidth != a.rowWidth))
            supported = false;
        }
        for (BlockArgument arg : entry.getArguments())
          if (isa<triton::PointerType>(arg.getType()))
            for (Operation *user : arg.getUsers())
              if (!isa<tts::MakeTensorPtrOp>(user)) supported = false;
        if (!supported) continue;
      }
      // Preserve the old single-output path. For multiple outputs accept
      // only independent row stores, with all reads preceding the stores.
      // Pointer identity alone does not establish disjoint storage.
      if (storeCount > 1) {
        auto gridAttr = func->getAttrOfType<DenseI64ArrayAttr>(kGridAttr);
        if (!func->getAttrOfType<UnitAttr>(kDisjointArgsAttr) || !gridAttr ||
            gridAttr.size() != 3 || gridAttr[0] <= 0 || gridAttr[1] != 1 ||
            gridAttr[2] != 1 || !llvm::hasSingleElement(func.getBody()))
          continue;
        const auto &first = *storeAccesses.front();
        if (!first.maskedRowTile || first.rowWidth <= 0 ||
            gridAttr[0] > std::numeric_limits<int32_t>::max() / first.rowWidth)
          continue;
        auto off = dyn_cast<Value>(first.offsets[0]);
        auto castOp = off ? off.getDefiningOp<arith::IndexCastOp>() : arith::IndexCastOp();
        auto mul = castOp ? castOp->getOperand(0).getDefiningOp<arith::MulIOp>() : arith::MulIOp();
        auto pid = mul ? mul->getOperand(0).getDefiningOp<triton::GetProgramIdOp>() : triton::GetProgramIdOp();
        if (!pid || static_cast<unsigned>(pid.getAxis()) != 0 ||
            !mul->getResult(0).getType().isInteger(32) ||
            getConstantIntValue(OpFoldResult(mul->getOperand(1))) != first.rowWidth)
          continue;
        for (unsigned i = 0; i < storeCount; ++i) {
          const auto &a = *storeAccesses[i];
          if (!a.maskedRowTile || a.rowWidth != first.rowWidth ||
              a.blockWidth != first.blockWidth || a.offsets != first.offsets ||
              plannedStores[i]->getBlock() != &entry ||
              llvm::is_contained(ArrayRef<unsigned>(outputArgs).take_front(i), a.argNo)) {
            supported = false;
            break;
          }
          for (auto load : plannedLoads)
            if (load->getBlock() != &entry || !load->isBeforeInBlock(plannedStores[i].getOperation()))
              supported = false;
        }
        // Allow read-only gathers from a distinct input argument under the
        // existing disjoint-buffer contract. Do not allow gathers from any
        // written argument or unknown pointer users.
        for (BlockArgument arg : entry.getArguments()) {
          if (!isa<triton::PointerType>(arg.getType())) continue;
          for (Operation *user : arg.getUsers()) {
            if (isa<tts::MakeTensorPtrOp>(user)) continue;
            auto gather = dyn_cast<tts::GatherOp>(user);
            if (!gather || gather.getPtr() != arg ||
                llvm::is_contained(outputArgs, arg.getArgNumber()))
              supported = false;
          }
        }
        for (const auto &a : accesses)
          if (!a.maskedRowTile ||
              (llvm::is_contained(outputArgs, a.argNo) &&
               (a.offsets != first.offsets || a.rowWidth != first.rowWidth)))
            supported = false;
        func.walk([&](Operation *op) {
          StringRef n = op->getName().getStringRef();
          // Keep gathers and assertions in program order. The subsequent
          // UnstructuredToTensor pass checks the gather shape/mask and
          // read-only parent before eliminating its pointer.
          if (auto gather = dyn_cast<tts::GatherOp>(op)) {
            auto base = dyn_cast<BlockArgument>(gather.getPtr());
            if (!base || base.getOwner() != &entry ||
                llvm::is_contained(outputArgs, base.getArgNumber()) ||
                gather->getBlock() != &entry) {
              supported = false;
              return;
            }
            for (auto store : plannedStores)
              if (!gather->isBeforeInBlock(store.getOperation()))
                supported = false;
            return;
          }
          // The embedding bounds assertion is inside a resultless
          // linalg.generic. Preserve it, and reject assertions after stores.
          if (n == "cf.assert") {
            Operation *parent = op->getParentOp();
            if (!parent || parent->getName().getStringRef() != "linalg.generic" ||
                parent->getBlock() != &entry || parent->getNumResults() != 0) {
              supported = false;
              return;
            }
            for (auto store : plannedStores)
              if (!parent->isBeforeInBlock(store.getOperation()))
                supported = false;
            return;
          }
          if (op == func.getOperation() || isa<tts::MakeTensorPtrOp, tts::LoadOp, tts::StoreOp,
                                                 triton::GetProgramIdOp, triton::ReturnOp>(op) ||
              n.starts_with("arith.") || n.starts_with("math.") ||
              n == "tensor.empty" || n == "tensor.expand_shape" ||
              n == "linalg.generic" || n == "linalg.fill" || n == "linalg.reduce" ||
              n == "linalg.transpose" || n == "linalg.index" || n == "linalg.yield")
            return;
          supported = false;
        });
        if (!supported) continue;
      }

      // --------------------------------------------------------
      // Phase 3:
      //
      // Decide the parent Tensor type of every pointer argument.
      //
      // Priority:
      //
      //   1. explicit tts.parent_shape
      //   2. old whole-tensor fast path
      // --------------------------------------------------------
      SmallVector<std::optional<RankedTensorType>>
          parentTypes(entry.getNumArguments());

      for (BlockArgument arg :
           entry.getArguments()) {

        if (!isa<triton::PointerType>(
                arg.getType()))
          continue;

        auto explicitType =
            getExplicitParentTensorType(
                func, arg);

        if (explicitType) {
          parentTypes[arg.getArgNumber()] =
              *explicitType;
          continue;
        }

        auto inferredType =
            inferWholeTensorType(
                arg, accesses);

        if (inferredType) {
          parentTypes[arg.getArgNumber()] =
              *inferredType;
          continue;
        }

        // Pointer argument exists but we cannot determine
        // its parent tensor shape.
        supported = false;
        break;
      }

      if (!supported)
        continue;

      // Validate statically-known accesses against parent shape.
      for (const TensorAccessInfo &access :
           accesses) {

        auto parentType =
            parentTypes[access.argNo];

        if (!parentType) {
          supported = false;
          break;
        }

        auto offset =
            getConstantIntValue(
                access.offsets[0]);

        auto size =
            getConstantIntValue(
                access.sizes[0]);

        if (!access.maskedRowTile && offset && size) {
          int64_t parentSize =
              parentType->getShape()[0];

          if (*offset < 0 ||
              *offset + *size >
                  parentSize) {
            supported = false;
            break;
          }
        }
      }

      if (!supported)
        continue;
      if (storeCount > 1) {
        auto grid = func->getAttrOfType<DenseI64ArrayAttr>(kGridAttr);
        for (const auto *a : storeAccesses) {
          auto type = *parentTypes[a->argNo];
          if (type.getRank() != 1 || type.getDimSize(0) != grid[0] * a->rowWidth)
            supported = false;
        }
        if (!supported) continue;
      }

      // --------------------------------------------------------
      // Phase 4 (new split):
      //
      // Leave function arguments as !tt.ptr<T>. Create an explicit
      // pointer-to-parent-tensor bridge for each supported pointer.
      // These casts are compiler placeholders, NOT runtime data copies.
      // ArgToTensor removes every bridge after memory conversion.
      // --------------------------------------------------------
      SmallVector<Value> parentTensorValues(entry.getNumArguments());
      OpBuilder bridgeBuilder(&entry, entry.begin());

      for (BlockArgument arg : entry.getArguments()) {
        unsigned argNo = arg.getArgNumber();
        if (!parentTypes[argNo])
          continue;

        auto bridge = UnrealizedConversionCastOp::create(
            bridgeBuilder, func.getLoc(),
            TypeRange{*parentTypes[argNo]}, ValueRange{arg});
        bridge->setAttr(kArgBridgeAttr, UnitAttr::get(&getContext()));
        parentTensorValues[argNo] = bridge->getResult(0);
      }

      // --------------------------------------------------------
      // Phase 5:
      //
      // Rewrite memory accesses.
      //
      // load:
      //
      //   tts.load(make_tptr)
      //
      // becomes:
      //
      //   tensor.extract_slice
      //
      //
      // store:
      //
      //   tts.store(make_tptr, value)
      //
      // becomes:
      //
      //   tensor.insert_slice
      // --------------------------------------------------------
      SmallVector<tts::LoadOp>
          loadsToErase;

      SmallVector<tts::StoreOp>
          storesToErase;

      SmallVector<Value> outputsByArg(entry.getNumArguments());

      for (TensorAccessInfo &access :
           accesses) {

        Value tensorArg = parentTensorValues[access.argNo];

        Value ptrResult =
            access.makePtr->getResult(0);

        for (Operation *user :
             llvm::make_early_inc_range(
                 ptrResult.getUsers())) {

          if (auto load =
                  dyn_cast<tts::LoadOp>(
                      user)) {

            OpBuilder builder(load);

            if (access.maskedRowTile) {
              Value lowered = lowerMaskedRowLoad(builder, load, tensorArg,
                                                  access);
              if (!lowered) {
                load.emitError("could not lower masked row tile load");
                signalPassFailure();
                return;
              }
              load.getResult().replaceAllUsesWith(lowered);
            } else {
              auto slice = tensor::ExtractSliceOp::create(
                  builder, load.getLoc(), tensorArg, access.offsets,
                  access.sizes, access.strides);
              if (slice.getResult().getType() != load.getResult().getType()) {
                load.emitError("extract_slice result type does not match tts.load");
                signalPassFailure();
                return;
              }
              load.getResult().replaceAllUsesWith(slice.getResult());
            }

            loadsToErase.push_back(load);
            continue;
          }

          if (auto store =
                  dyn_cast<tts::StoreOp>(
                      user)) {

            OpBuilder builder(store);

            if (access.maskedRowTile) {
              auto updated = lowerMaskedRowStore(builder, store, tensorArg,
                                                 access);
              if (failed(updated)) {
                store.emitError("could not lower masked row tile store");
                signalPassFailure();
                return;
              }
              outputsByArg[access.argNo] = *updated;
            } else {
              auto inserted = tensor::InsertSliceOp::create(
                  builder, store.getLoc(), store.getValue(), tensorArg,
                  access.offsets, access.sizes, access.strides);
              outputsByArg[access.argNo] = inserted.getResult();
            }

            storesToErase.push_back(store);
          }
        }
      }

      // Deterministic ABI: return updated tensors in argument-index order.
      llvm::sort(outputArgs);
      SmallVector<Value> outputs;
      for (unsigned argNo : outputArgs) {
        if (!outputsByArg[argNo]) {
          signalPassFailure();
          return;
        }
        outputs.push_back(outputsByArg[argNo]);
      }

      for (auto load :
           loadsToErase)
        load.erase();

      for (auto store :
           storesToErase)
        store.erase();

      for (TensorAccessInfo &access :
           accesses)
        access.makePtr.erase();

      // --------------------------------------------------------
      // Phase 6:
      //
      // Return the updated tensor from a provisional func.func.
      // Pointer inputs still exist: --arg-to-tensor will finalize them.
      // --------------------------------------------------------
      OpBuilder builder(func);

      SmallVector<Type> inputTypes;

      for (BlockArgument arg :
           entry.getArguments())
        inputTypes.push_back(
            arg.getType());

      SmallVector<Type> resultTypes(
          func.getFunctionType()
              .getResults());

      for (Value output : outputs)
        resultTypes.push_back(output.getType());
      if (outputs.size() > 1) {
        SmallVector<int64_t> indices(outputArgs.begin(), outputArgs.end());
        func->setAttr(kOutputArgsAttr, builder.getDenseI64ArrayAttr(indices));
      }

      func.setFunctionType(
          builder.getFunctionType(
              inputTypes,
              resultTypes));

      auto returnOp =
          dyn_cast<triton::ReturnOp>(
              entry.getTerminator());

      if (!returnOp) {
        func.emitError(
            "expected tt.return terminator");
        signalPassFailure();
        return;
      }

      returnOp->setOperands(ValueRange(outputs));

      bool hasRowTile = llvm::any_of(accesses, [](const TensorAccessInfo &a) {
        return a.maskedRowTile;
      });
      if (failed(hasRowTile ? lowerMaskedRowGridToFor(func)
                            : lowerGridToForall(func))) {
        signalPassFailure();
        return;
      }

      // Standard func.func is needed here because the tensor return may
      // contain a non-power-of-two number of elements. ArgToTensor will
      // finish converting function arguments and remove ABI bridges.
      convertToStandardFunc(func);
    }

    // Clean up full-slice operations in the original V0 case.
    PassManager pm(
        &getContext(),
        module.getOperationName());

    pm.addPass(
        createCanonicalizerPass());
    pm.addPass(
        createCSEPass());

    if (failed(
            runPipeline(pm, module)))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
triton::createStructuredToTensorPass() {
  return std::make_unique<
      StructuredToTensorPass>();
}
