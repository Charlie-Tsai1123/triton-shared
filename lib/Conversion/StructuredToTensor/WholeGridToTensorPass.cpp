//===----------------------------------------------------------------------===//
// WholeGridToTensor: recover whole-tensor data movement from a tiled Gather.
//
// This first version handles two *symbolically checked* index families:
//   1) reshape + transpose
//   2) reshape + transpose + broadcast
//
// It does NOT recognize kernel names, depend on XBLOCK=512/1024, or enumerate
// all gathered indices to claim a symbolic proof. Unknown patterns are skipped.
// It only accepts one 1-D full-cover, disjoint scf.forall, one tensor.gather,
// one tensor.parallel_insert_slice, and a side-effect-free index expression.
//===----------------------------------------------------------------------===//

#include "triton-shared/Conversion/StructuredToTensor/WholeGridToTensor.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <iterator>
#include <optional>
#include <utility>

using namespace mlir;

namespace {

enum class Kind { Constant, Pid, Lane, Global, Add, Mul, Div, Rem };
struct Expr;
using ExprPtr = std::shared_ptr<const Expr>;
struct Expr {
  Kind kind;
  int64_t number = 0;
  ExprPtr lhs;
  ExprPtr rhs;
};

static ExprPtr makeLeaf(Kind k, int64_t number = 0) {
  return std::make_shared<Expr>(Expr{k, number, {}, {}});
}
static ExprPtr makeBinary(Kind k, ExprPtr lhs, ExprPtr rhs) {
  if (!lhs || !rhs)
    return {};
  return std::make_shared<Expr>(Expr{k, 0, std::move(lhs), std::move(rhs)});
}
static bool isKind(const ExprPtr &e, Kind k) {
  return e && e->kind == k;
}
static bool isNumber(const ExprPtr &e, int64_t n) {
  return isKind(e, Kind::Constant) && e->number == n;
}
static std::optional<int64_t> constant(const ExprPtr &e) {
  if (!isKind(e, Kind::Constant))
    return std::nullopt;
  return e->number;
}

// Accept both operand orders for commutative multiplication.
static bool matchMulConst(const ExprPtr &e, Kind valueKind, int64_t n) {
  return isKind(e, Kind::Mul) &&
         ((isKind(e->lhs, valueKind) && isNumber(e->rhs, n)) ||
          (isKind(e->rhs, valueKind) && isNumber(e->lhs, n)));
}

class ExpressionBuilder {
public:
  ExpressionBuilder(Value pid, int64_t blockSize)
      : pid(pid), blockSize(blockSize) {}

  ExprPtr build(Value value, unsigned depth = 0) {
    if (!value || depth > 48)
      return {};
    if (value == pid)
      return makeLeaf(Kind::Pid);

    if (auto c = value.getDefiningOp<arith::ConstantOp>()) {
      if (auto intAttr = dyn_cast<IntegerAttr>(c.getValue()))
        return makeLeaf(Kind::Constant, intAttr.getInt());
      return {};
    }
    if (auto cast = value.getDefiningOp<arith::IndexCastOp>())
      return build(cast->getOperand(0), depth + 1);

    Operation *op = value.getDefiningOp();
    if (!op)
      return {};

    if (auto generic = dyn_cast<linalg::GenericOp>(op))
      return parseGeneric(generic, value, depth + 1);

    if (auto fill = dyn_cast<linalg::FillOp>(op)) {
      if (fill->getNumResults() != 1 || fill->getNumOperands() != 2 ||
          fill->getResult(0) != value)
        return {};
      return build(fill->getOperand(0), depth + 1);
    }

    // Scalar i32/index arithmetic, as used to compute pid * XBLOCK.
    Kind kind;
    if (isa<arith::AddIOp>(op))
      kind = Kind::Add;
    else if (isa<arith::MulIOp>(op))
      kind = Kind::Mul;
    else if (isa<arith::DivSIOp>(op))
      kind = Kind::Div;
    else if (isa<arith::RemSIOp>(op))
      kind = Kind::Rem;
    else
      return {};
    if (op->getNumOperands() != 2 || op->getNumResults() != 1)
      return {};
    return makeOp(kind, build(op->getOperand(0), depth + 1),
                  build(op->getOperand(1), depth + 1));
  }

private:
  ExprPtr makeOp(Kind kind, ExprPtr lhs, ExprPtr rhs) {
    if (!lhs || !rhs)
      return {};
    // The only recognized lane+pid construction is the full output index:
    // global = pid * blockSize + lane. Bounds are checked separately.
    if (kind == Kind::Add &&
        ((matchMulConst(lhs, Kind::Pid, blockSize) &&
          isKind(rhs, Kind::Lane)) ||
         (matchMulConst(rhs, Kind::Pid, blockSize) &&
          isKind(lhs, Kind::Lane))))
      return makeLeaf(Kind::Global);
    return makeBinary(kind, lhs, rhs);
  }

  ExprPtr parseGeneric(linalg::GenericOp generic, Value result,
                       unsigned depth) {
    if (generic->getNumResults() != 1 || generic->getResult(0) != result ||
        generic.getNumLoops() != 1 || generic.getNumParallelLoops() != 1 ||
        generic.getNumDpsInits() != 1)
      return {};
    auto resultTy = dyn_cast<RankedTensorType>(result.getType());
    if (!resultTy || resultTy.getRank() != 1 ||
        resultTy.getDimSize(0) != blockSize)
      return {};
    for (AffineMap map : generic.getIndexingMapsArray())
      if (!map.isIdentity() || map.getNumDims() != 1)
        return {};

    Region &region = generic->getRegion(0);
    if (!llvm::hasSingleElement(region))
      return {};
    Block &body = region.front();
    auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
    if (!yield || yield->getNumOperands() != 1)
      return {};

    if (generic.getNumDpsInputs() == 0) {
      // iota: linalg.index 0 : index; arith.index_cast; yield.
      if (body.getNumArguments() != 1 ||
          std::distance(body.begin(), body.end()) != 3)
        return {};
      auto cast = yield->getOperand(0).getDefiningOp<arith::IndexCastOp>();
      if (!cast)
        return {};
      auto index = cast->getOperand(0).getDefiningOp<linalg::IndexOp>();
      if (!index || index.getDim() != 0)
        return {};
      return makeLeaf(Kind::Lane);
    }

    if (generic.getNumDpsInputs() != 2 || body.getNumArguments() != 3 ||
        std::distance(body.begin(), body.end()) != 2)
      return {};
    Operation *binary = yield->getOperand(0).getDefiningOp();
    if (!binary || binary->getNumOperands() != 2 ||
        binary->getNumResults() != 1)
      return {};

    Kind kind;
    if (isa<arith::AddIOp>(binary))
      kind = Kind::Add;
    else if (isa<arith::MulIOp>(binary))
      kind = Kind::Mul;
    else if (isa<arith::DivSIOp>(binary))
      kind = Kind::Div;
    else if (isa<arith::RemSIOp>(binary))
      kind = Kind::Rem;
    else
      return {};

    // Verify the region does not read the output block argument.
    bool forward = binary->getOperand(0) == body.getArgument(0) &&
                   binary->getOperand(1) == body.getArgument(1);
    bool reverse = binary->getOperand(0) == body.getArgument(1) &&
                   binary->getOperand(1) == body.getArgument(0);
    if (!forward && !reverse)
      return {};

    ExprPtr a = build(generic->getOperand(0), depth + 1);
    ExprPtr b = build(generic->getOperand(1), depth + 1);
    if (reverse)
      std::swap(a, b);
    return makeOp(kind, a, b);
  }

  Value pid;
  int64_t blockSize;
};

static bool matchDivGlobal(const ExprPtr &e, int64_t denominator) {
  return isKind(e, Kind::Div) && isKind(e->lhs, Kind::Global) &&
         isNumber(e->rhs, denominator);
}
static bool matchRemGlobal(const ExprPtr &e, int64_t divisor) {
  return isKind(e, Kind::Rem) && isKind(e->lhs, Kind::Global) &&
         isNumber(e->rhs, divisor);
}
static bool matchMulByConstant(const ExprPtr &e, ExprPtr &subject,
                               int64_t &coefficient) {
  if (!isKind(e, Kind::Mul))
    return false;
  if (auto c = constant(e->lhs)) {
    coefficient = *c;
    subject = e->rhs;
    return true;
  }
  if (auto c = constant(e->rhs)) {
    coefficient = *c;
    subject = e->lhs;
    return true;
  }
  return false;
}

static void flattenAdd(const ExprPtr &e, SmallVectorImpl<ExprPtr> &terms) {
  if (isKind(e, Kind::Add)) {
    flattenAdd(e->lhs, terms);
    flattenAdd(e->rhs, terms);
  } else {
    terms.push_back(e);
  }
}

// Index expression must be exactly:
//   global % C + ((global / C) % M) * S + (global / SPAN) * C
// Order of the three additive terms is irrelevant. This is a symbolic
// structural match, not frequency-count inference or sampled execution.
struct IndexFormula {
  int64_t c = 0;
  int64_t m = 0;
  int64_t s = 0;
  int64_t span = 0;
};

static std::optional<IndexFormula> matchIndexFormula(ExprPtr root) {
  SmallVector<ExprPtr> terms;
  flattenAdd(root, terms);
  if (terms.size() != 3)
    return std::nullopt;
  for (int low = 0; low < 3; ++low) {
    ExprPtr rem = terms[low];
    if (!isKind(rem, Kind::Rem) || !isKind(rem->lhs, Kind::Global))
      continue;
    auto c = constant(rem->rhs);
    if (!c || *c <= 0)
      continue;
    int a = (low + 1) % 3;
    int b = (low + 2) % 3;
    for (int mid : {a, b}) {
      int upper = mid == a ? b : a;
      ExprPtr midExpr, upperExpr;
      int64_t stride = 0, upperStride = 0;
      if (!matchMulByConstant(terms[mid], midExpr, stride) ||
          !matchMulByConstant(terms[upper], upperExpr, upperStride) ||
          upperStride != *c || stride <= 0 ||
          !isKind(midExpr, Kind::Rem) ||
          !matchDivGlobal(midExpr->lhs, *c))
        continue;
      auto m = constant(midExpr->rhs);
      if (!m || *m <= 0 || !isKind(upperExpr, Kind::Div) ||
          !isKind(upperExpr->lhs, Kind::Global))
        continue;
      auto span = constant(upperExpr->rhs);
      if (!span || *span <= 0)
        continue;
      return IndexFormula{*c, *m, stride, *span};
    }
  }
  return std::nullopt;
}

struct RecoveryPlan {
  // Permutation: input [m,d,c] -> [d,m,c]
  // Broadcast: input [m,d,c] -> [d,m,c] -> [d,k,m,c]
  bool broadcast = false;
  int64_t m = 0, d = 0, c = 0, k = 1;
  Value input;
  scf::ForallOp forall;
  RankedTensorType outputType;
};

static std::optional<int64_t> staticInt(OpFoldResult v) {
  if (auto attr = dyn_cast<Attribute>(v)) {
    if (auto integer = dyn_cast<IntegerAttr>(attr))
      return integer.getInt();
  }
  if (auto val = dyn_cast<Value>(v)) {
    if (auto op = val.getDefiningOp<arith::ConstantOp>())
      if (auto attr = dyn_cast<IntegerAttr>(op.getValue()))
        return attr.getInt();
  }
  return std::nullopt;
}

static bool hasAllowedBody(scf::ForallOp forall) {
  for (Operation &op : *forall.getBody()) {
    if (isa<scf::InParallelOp, arith::IndexCastOp, arith::MulIOp,
            linalg::GenericOp, linalg::FillOp, tensor::ExpandShapeOp,
            tensor::GatherOp>(op))
      continue;
    return false;
  }
  return true;
}

static std::optional<RecoveryPlan> analyze(scf::ForallOp forall) {
  // The operation must be the entire grid, with one tensor output.
  if (forall.getRank() != 1 || forall->getNumResults() != 1 ||
      forall.getOutputs().size() != 1 ||
      forall.getBody()->getNumArguments() != 2 ||
      forall.getStaticLowerBound().size() != 1 ||
      forall.getStaticUpperBound().size() != 1 ||
      forall.getStaticStep().size() != 1 ||
      forall.getStaticLowerBound()[0] != 0 ||
      forall.getStaticStep()[0] != 1 || !hasAllowedBody(forall))
    return std::nullopt;
  int64_t grid = forall.getStaticUpperBound()[0];
  if (grid <= 0)
    return std::nullopt;

  auto outType = dyn_cast<RankedTensorType>(forall.getResult(0).getType());
  if (!outType || outType.getRank() != 1 || !outType.hasStaticShape() ||
      outType.getDimSize(0) <= 0 ||
      outType != forall.getOutputs().front().getType() ||
      outType.getDimSize(0) > std::numeric_limits<int32_t>::max())
    return std::nullopt;

  auto terminal = dyn_cast<scf::InParallelOp>(forall.getBody()->getTerminator());
  if (!terminal || !llvm::hasSingleElement(terminal->getRegion(0)))
    return std::nullopt;
  Block &parallel = terminal->getRegion(0).front();
  if (std::distance(parallel.begin(), parallel.end()) != 1)
    return std::nullopt;
  auto insert = dyn_cast<tensor::ParallelInsertSliceOp>(&parallel.front());
  if (!insert)
    return std::nullopt;

  auto sourceType = dyn_cast<RankedTensorType>(insert.getSource().getType());
  if (!sourceType || sourceType.getRank() != 1 || !sourceType.hasStaticShape() ||
      insert.getDest() != forall.getBody()->getArgument(1))
    return std::nullopt;
  int64_t block = sourceType.getDimSize(0);
  int64_t outputSize = outType.getDimSize(0);
  if (block <= 0 || grid > outputSize ||
      block != outputSize / grid || outputSize % grid != 0)
    return std::nullopt;

  auto offsets = insert.getMixedOffsets();
  auto sizes = insert.getMixedSizes();
  auto strides = insert.getMixedStrides();
  if (offsets.size() != 1 || sizes.size() != 1 || strides.size() != 1 ||
      staticInt(sizes[0]) != block || staticInt(strides[0]) != 1)
    return std::nullopt;
  Value offset = dyn_cast<Value>(offsets[0]);
  if (!offset)
    return std::nullopt;
  Value iv = forall.getBody()->getArgument(0);
  ExpressionBuilder expressions(iv, block);
  ExprPtr offsetExpr = expressions.build(offset);
  if (!matchMulConst(offsetExpr, Kind::Pid, block))
    return std::nullopt;

  auto gather = insert.getSource().getDefiningOp<tensor::GatherOp>();
  if (!gather || !gather.getResult().hasOneUse())
    return std::nullopt;
  auto gatherDims = gather->getAttrOfType<DenseI64ArrayAttr>("gather_dims");
  if (!gatherDims || gatherDims.asArrayRef() != ArrayRef<int64_t>{0})
    return std::nullopt;
  Value input = gather->getOperand(0);
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType || inputType.getRank() != 1 || !inputType.hasStaticShape() ||
      inputType.getDimSize(0) <= 0 ||
      inputType.getDimSize(0) > std::numeric_limits<int32_t>::max() ||
      inputType.getElementType() != outType.getElementType() ||
      gather.getResult().getType() != sourceType)
    return std::nullopt;
  auto entryArg = dyn_cast<BlockArgument>(input);
  auto func = forall->getParentOfType<func::FuncOp>();
  if (!entryArg || !func || entryArg.getOwner() != &func.getBody().front() ||
      !llvm::hasSingleElement(func.getBody()))
    return std::nullopt;

  auto coordinates = gather->getOperand(1).getDefiningOp<tensor::ExpandShapeOp>();
  if (!coordinates || coordinates->getNumResults() != 1 ||
      coordinates.getResult().getType() != gather->getOperand(1).getType())
    return std::nullopt;
  auto coordType = dyn_cast<RankedTensorType>(coordinates.getResult().getType());
  auto flatType = dyn_cast<RankedTensorType>(coordinates.getSrc().getType());
  if (!coordType || !flatType || coordType.getRank() != 2 ||
      coordType.getDimSize(0) != block || coordType.getDimSize(1) != 1 ||
      flatType.getRank() != 1 || flatType.getDimSize(0) != block)
    return std::nullopt;

  ExprPtr expr = expressions.build(coordinates.getSrc());
  auto index = matchIndexFormula(expr);
  if (!index)
    return std::nullopt;

  int64_t c = index->c, m = index->m, s = index->s, span = index->span;
  int64_t inputSize = inputType.getDimSize(0);
  if (c <= 0 || m <= 0 || s <= 0 || span <= 0 || s % c != 0)
    return std::nullopt;
  int64_t d = s / c;
  // Overflow-safe shape checks; dimensions are constrained by tensor size.
  if (d <= 0 || m > inputSize / s || m * s != inputSize ||
      m > inputSize / c)
    return std::nullopt;

  // Fully invertible permutation: flatten([m,d,c]).transpose(1,0,2).
  if (span == m * c && outputSize == inputSize)
    return RecoveryPlan{false, m, d, c, 1, input, forall, outType};

  // Repeated read: flatten(broadcast(transpose([m,d,c]), axis=1)).
  // span = k*m*c; outputSize = d*k*m*c.
  if (span % (m * c) != 0)
    return std::nullopt;
  int64_t k = span / (m * c);
  if (k <= 1 || inputSize > outputSize ||
      outputSize / inputSize != k || outputSize % inputSize != 0 ||
      span != k * m * c)
    return std::nullopt;
  return RecoveryPlan{true, m, d, c, k, input, forall, outType};
}

static void rewrite(RecoveryPlan plan) {
  OpBuilder builder(plan.forall);
  Location loc = plan.forall.getLoc();
  Type elementType = plan.outputType.getElementType();
  int64_t m = plan.m, d = plan.d, c = plan.c;

  auto input3Type = RankedTensorType::get({m, d, c}, elementType);
  SmallVector<ReassociationIndices> expandGroups{{0, 1, 2}};
  Value expanded = tensor::ExpandShapeOp::create(
      builder, loc, input3Type, plan.input, expandGroups).getResult();

  auto transposedType = RankedTensorType::get({d, m, c}, elementType);
  Value transposeInit = tensor::EmptyOp::create(
      builder, loc, ArrayRef<int64_t>{d, m, c}, elementType).getResult();
  auto transpose = linalg::TransposeOp::create(
      builder, loc, expanded, transposeInit,
      ArrayRef<int64_t>{1, 0, 2});
  Value wholeResult = transpose->getResult(0);

  SmallVector<ReassociationIndices> collapseGroups;
  if (plan.broadcast) {
    Value broadcastInit = tensor::EmptyOp::create(
        builder, loc, ArrayRef<int64_t>{d, plan.k, m, c},
        elementType).getResult();
    auto broadcast = linalg::BroadcastOp::create(
        builder, loc, wholeResult, broadcastInit,
        ArrayRef<int64_t>{1});
    wholeResult = broadcast->getResult(0);
    collapseGroups.push_back({0, 1, 2, 3});
  } else {
    collapseGroups.push_back({0, 1, 2});
  }

  Value collapsed = tensor::CollapseShapeOp::create(
      builder, loc, plan.outputType, wholeResult,
      collapseGroups).getResult();

  plan.forall.getResult(0).replaceAllUsesWith(collapsed);
  plan.forall->erase();
}


// Lift a full-cover one-dimensional pointwise DAG from tiled forall to
// whole tensors. Only identity-indexed, destination-independent FP ops
// and exact same-offset input slices are accepted. No kernel-name matching.
static bool isPointwiseGeneric(linalg::GenericOp generic, int64_t tile) {
  if (generic->getNumResults() != 1 || generic.getNumDpsInits() != 1 ||
      generic.getNumLoops() != 1 || generic.getNumParallelLoops() != 1 ||
      generic.getNumDpsInputs() < 1 || generic.getNumDpsInputs() > 2)
    return false;
  for (AffineMap map : generic.getIndexingMapsArray())
    if (!map.isIdentity() || map.getNumDims() != 1)
      return false;
  for (Value v : generic->getOperands()) {
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!ty || ty.getRank() != 1 || ty.getDimSize(0) != tile ||
        ty.getEncoding() || !isa<FloatType>(ty.getElementType()))
      return false;
  }
  auto result = dyn_cast<RankedTensorType>(generic->getResult(0).getType());
  if (!result || result != generic->getOperand(generic.getNumDpsInputs()).getType())
    return false;
  if (!llvm::hasSingleElement(generic->getRegion(0)))
    return false;
  Block &body = generic->getRegion(0).front();
  if (body.getNumArguments() != generic->getNumOperands() ||
      std::distance(body.begin(), body.end()) != 2 ||
      !body.getArguments().back().use_empty())
    return false;
  Operation &scalar = body.front();
  StringRef name = scalar.getName().getStringRef();
  bool unary = name == "arith.extf" || name == "arith.truncf" ||
               name == "arith.negf" || name == "math.exp";
  bool binary = name == "arith.addf" || name == "arith.subf" ||
                name == "arith.mulf" || name == "arith.divf";
  if ((!unary && !binary) || scalar.getNumOperands() != (unary ? 1u : 2u) ||
      scalar.getNumResults() != 1 || scalar.getNumRegions() != 0)
    return false;
  for (Value operand : scalar.getOperands()) {
    auto arg = dyn_cast<BlockArgument>(operand);
    if (!arg || arg.getOwner() != &body ||
        arg.getArgNumber() >= generic.getNumDpsInputs())
      return false;
  }
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  return yield && yield->getNumOperands() == 1 &&
         yield->getOperand(0) == scalar.getResult(0);
}

static bool recoverPointwise(scf::ForallOp forall) {
  if (forall.getRank() != 1 || forall->getNumResults() != 1 ||
      forall.getOutputs().size() != 1 || forall.getBody()->getNumArguments() != 2 ||
      forall.getStaticLowerBound().size() != 1 ||
      forall.getStaticUpperBound().size() != 1 ||
      forall.getStaticStep().size() != 1 ||
      forall.getStaticLowerBound()[0] != 0 || forall.getStaticStep()[0] != 1)
    return false;
  auto fullTy = dyn_cast<RankedTensorType>(forall.getResult(0).getType());
  if (!fullTy || fullTy.getRank() != 1 || !fullTy.hasStaticShape() ||
      fullTy.getEncoding() || fullTy != forall.getOutputs().front().getType())
    return false;
  auto term = dyn_cast<scf::InParallelOp>(forall.getBody()->getTerminator());
  if (!term || !llvm::hasSingleElement(term->getRegion(0)))
    return false;
  Block &parallel = term->getRegion(0).front();
  if (std::distance(parallel.begin(), parallel.end()) != 1)
    return false;
  auto insert = dyn_cast<tensor::ParallelInsertSliceOp>(&parallel.front());
  if (!insert || insert.getDest() != forall.getBody()->getArgument(1))
    return false;
  auto tileTy = dyn_cast<RankedTensorType>(insert.getSource().getType());
  if (!tileTy || tileTy.getRank() != 1 || !tileTy.hasStaticShape() ||
      tileTy.getEncoding() || tileTy.getElementType() != fullTy.getElementType())
    return false;
  int64_t tile = tileTy.getDimSize(0), total = fullTy.getDimSize(0);
  int64_t grid = forall.getStaticUpperBound()[0];
  if (tile <= 0 || total <= 0 || grid <= 0 ||
      total > std::numeric_limits<int32_t>::max() ||
      total % tile || total / tile != grid)
    return false;
  auto offsets = insert.getMixedOffsets();
  auto sizes = insert.getMixedSizes();
  auto strides = insert.getMixedStrides();
  if (offsets.size() != 1 || sizes.size() != 1 || strides.size() != 1 ||
      staticInt(sizes[0]) != tile || staticInt(strides[0]) != 1)
    return false;
  Value offset = dyn_cast<Value>(offsets[0]);
  // Require exactly index_cast(muli(index_cast(pid), tile)) with i32
  // intermediates. The full-cover bound above rules out signed overflow.
  if (!offset)
    return false;
  auto offsetCast = offset.getDefiningOp<arith::IndexCastOp>();
  if (!offsetCast || !offset.getType().isIndex() ||
      !offsetCast->getOperand(0).getType().isInteger(32))
    return false;
  auto mul = offsetCast->getOperand(0).getDefiningOp<arith::MulIOp>();
  if (!mul)
    return false;
  Value iv = forall.getBody()->getArgument(0);
  auto matchOffset = [&](Value pid, Value factor) {
    auto pidCast = pid.getDefiningOp<arith::IndexCastOp>();
    auto c = factor.getDefiningOp<arith::ConstantOp>();
    auto a = c ? dyn_cast<IntegerAttr>(c.getValue()) : IntegerAttr();
    return pidCast && pidCast->getOperand(0) == iv && a && a.getInt() == tile;
  };
  if (!matchOffset(mul->getOperand(0), mul->getOperand(1)) &&
      !matchOffset(mul->getOperand(1), mul->getOperand(0)))
    return false;
  auto func = forall->getParentOfType<func::FuncOp>();
  if (!func || !llvm::hasSingleElement(func.getBody()) ||
      forall->getBlock() != &func.getBody().front())
    return false;
  // No other effects or unrecognized nested operations may be discarded.
  for (Operation &op : *forall.getBody()) {
    if (auto g = dyn_cast<linalg::GenericOp>(&op)) {
      if (!isPointwiseGeneric(g, tile))
        return false;
      continue;
    }
    if (!isa<scf::InParallelOp, arith::IndexCastOp, arith::MulIOp,
             tensor::EmptyOp, tensor::ExtractSliceOp>(&op))
      return false;
  }
  // Preflight the entire result DAG before mutating IR. Store its topological
  // order; shared operands are lifted once. No reads from shared_out block args.
  llvm::DenseMap<Value, Value> lifted;
  SmallVector<Operation *> order;
  auto visit = [&](auto &&self, Value v) -> bool {
    if (lifted.count(v))
      return true;
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!ty || ty.getRank() != 1 || ty.getDimSize(0) != tile ||
        ty.getEncoding() || !isa<FloatType>(ty.getElementType()))
      return false;
    Operation *op = v.getDefiningOp();
    if (!op || op->getNumResults() != 1)
      return false;
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
      auto src = dyn_cast<BlockArgument>(slice.getSource());
      auto srcTy = dyn_cast<RankedTensorType>(slice.getSource().getType());
      if (op->getBlock() != forall.getBody() || !src ||
          src.getOwner() != &func.getBody().front() || !srcTy ||
          srcTy.getRank() != 1 || srcTy.getDimSize(0) != total ||
          srcTy.getEncoding() || srcTy.getElementType() != ty.getElementType() ||
          slice.getMixedOffsets().size() != 1 ||
          slice.getMixedSizes().size() != 1 || slice.getMixedStrides().size() != 1 ||
          dyn_cast<Value>(slice.getMixedOffsets()[0]) != offset ||
          staticInt(slice.getMixedSizes()[0]) != tile ||
          staticInt(slice.getMixedStrides()[0]) != 1)
        return false;
    } else if (auto fill = dyn_cast<linalg::FillOp>(op)) {
      if (op->getBlock() != &func.getBody().front() || op->getNumOperands() != 2 ||
          !op->getOperand(0).getDefiningOp<arith::ConstantOp>() ||
          !isa<FloatType>(op->getOperand(0).getType()) ||
          !op->getOperand(1).getDefiningOp<tensor::EmptyOp>())
        return false;
    } else if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
      if (op->getBlock() != forall.getBody() || !isPointwiseGeneric(generic, tile))
        return false;
      for (unsigned i = 0; i < generic.getNumDpsInputs(); ++i)
        if (!self(self, op->getOperand(i)))
          return false;
    } else {
      return false;
    }
    lifted.try_emplace(v, Value());
    order.push_back(op);
    return true;
  };
  if (!visit(visit, insert.getSource()))
    return false;
  OpBuilder builder(forall);
  for (Operation *op : order) {
    Value old = op->getResult(0);
    auto ty = mlir::cast<RankedTensorType>(old.getType());
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
      lifted[old] = slice.getSource();
      continue;
    }
    auto wide = RankedTensorType::get({total}, ty.getElementType());
    Value init = tensor::EmptyOp::create(builder, op->getLoc(),
                                          ArrayRef<int64_t>{total},
                                          ty.getElementType()).getResult();
    SmallVector<Value> operands;
    if (isa<linalg::FillOp>(op)) {
      operands.push_back(op->getOperand(0));
    } else {
      auto generic = mlir::cast<linalg::GenericOp>(op);
      for (unsigned i = 0; i < generic.getNumDpsInputs(); ++i)
        operands.push_back(lifted.lookup(op->getOperand(i)));
    }
    operands.push_back(init);
    Operation *copy = builder.clone(*op);
    copy->setOperands(operands);
    copy->getResult(0).setType(wide);
    lifted[old] = copy->getResult(0);
  }
  forall.getResult(0).replaceAllUsesWith(lifted.lookup(insert.getSource()));
  forall->erase();
  return true;
}

class WholeGridToTensorPass final
    : public PassWrapper<WholeGridToTensorPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WholeGridToTensorPass)

  StringRef getArgument() const final { return "whole-grid-to-tensor"; }
  StringRef getDescription() const final {
    return "Conservatively recover transpose/broadcast from tiled "
           "whole-grid tensor.gather with proven symbolic indexing";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect,
                    linalg::LinalgDialect, scf::SCFDialect,
                    tensor::TensorDialect>();
  }
  void runOnOperation() override {
    SmallVector<scf::ForallOp> worklist;
    getOperation().walk([&](scf::ForallOp forall) {
      worklist.push_back(forall);
    });
    for (auto forall : worklist) {
      if (auto plan = analyze(forall))
        rewrite(*plan);
      else
        recoverPointwise(forall);
    }
  }
};

} // namespace

namespace mlir {
namespace triton {
std::unique_ptr<Pass> createWholeGridToTensorPass() {
  return std::make_unique<WholeGridToTensorPass>();
}
void registerWholeGridToTensorPass() {
  PassRegistration<WholeGridToTensorPass>();
}
} // namespace triton
} // namespace mlir
