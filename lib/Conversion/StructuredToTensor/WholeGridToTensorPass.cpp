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

#include "triton-shared/Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/APInt.h"
#include <vector>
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

// Recover a full-cover row loop with a masked, additive reduction. The
// analysis below constructs a DAG before creating any new operations.
namespace row_recovery {
static StringRef name(Operation *op) {
  return op ? op->getName().getStringRef() : StringRef();
}
static bool shape(Value v, ArrayRef<int64_t> dims) {
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  return ty && ty.hasStaticShape() && !ty.getEncoding() && ty.getShape() == dims;
}
static bool cst(Value v, int64_t n) { return staticInt(OpFoldResult(v)) == n; }
static bool zero(Value v) {
  auto op = v.getDefiningOp<arith::ConstantOp>();
  auto a = op ? dyn_cast<FloatAttr>(op.getValue()) : FloatAttr();
  return a && a.getValue().isZero() && !a.getValue().isNegative();
}
static Operation *def(Value v, StringRef n) {
  auto *op = v.getDefiningOp();
  return name(op) == n ? op : nullptr;
}
static Value yielded(Block &b) {
  auto *t = b.getTerminator();
  return t && t->getNumOperands() == 1 ? t->getOperand(0) : Value();
}
static bool defaultAttrs(Operation &op) {
  for (auto a : op.getAttrs()) {
    if (a.getName().getValue() != "fastmath") return false;
    auto flags = dyn_cast<arith::FastMathFlagsAttr>(a.getValue());
    if (!flags || flags.getValue() != arith::FastMathFlags::none) return false;
  }
  return true;
}
// Check a destination-independent, parallel scalar region and its maps.
static linalg::GenericOp generic(Value v, unsigned inputs, bool identity = true) {
  auto g = v.getDefiningOp<linalg::GenericOp>();
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  if (!g || !ty || !ty.hasStaticShape() || ty.getEncoding() ||
      g.getNumDpsInputs() != inputs || g.getNumDpsInits() != 1 ||
      g.getNumLoops() != ty.getRank() || g.getNumParallelLoops() != ty.getRank() ||
      g->getNumResults() != 1 || !llvm::hasSingleElement(g->getRegion(0))) return {};
  auto maps = g.getIndexingMapsArray();
  if (maps.size() != inputs + 1 || !maps.back().isIdentity()) return {};
  if (identity) {
    for (auto map : maps) if (!map.isIdentity()) return {};
    for (auto x : g->getOperands()) if (!shape(x, ty.getShape())) return {};
  }
  Block &b = g->getRegion(0).front();
  if (b.getNumArguments() != inputs + 1 || !b.getArguments().back().use_empty()) return {};
  return g;
}
static bool scalar(linalg::GenericOp g, StringRef n, ArrayRef<unsigned> args,
                   bool checkAttrs = true) {
  if (!g) return false;
  Block &b = g->getRegion(0).front();
  if (std::distance(b.begin(), b.end()) != 2) return false;
  Operation &op = b.front();
  if (name(&op) != n || op.getNumResults() != 1 || op.getNumRegions() ||
      op.getNumOperands() != args.size() || yielded(b) != op.getResult(0) ||
      (checkAttrs && !defaultAttrs(op))) return false;
  for (unsigned i = 0; i < args.size(); ++i)
    if (args[i] >= b.getNumArguments() || op.getOperand(i) != b.getArgument(args[i])) return false;
  return true;
}
static Value fillScalar(Value v) {
  auto *op = def(v, "linalg.fill");
  return op && op->getNumOperands() == 2 && op->getNumResults() == 1 ? op->getOperand(0) : Value();
}
static bool cmp(Value v, arith::CmpIPredicate pred, Value a, int64_t b) {
  auto op = v.getDefiningOp<arith::CmpIOp>();
  return op && op.getPredicate() == pred && op->getOperand(0) == a && cst(op->getOperand(1), b);
}
struct Bounds { int64_t lo, hi; };
struct Analysis {
  scf::ForOp loop;
  explicit Analysis(scf::ForOp op) : loop(op) {}
  Value iv, offset;
  llvm::DenseMap<Value, Value> carriedParents;
  int64_t rows = 0, width = 0, tile = 0, total = 0;
  int64_t programs = 0, tileRows = 1;
  Value rowBase;
  Block *entry = nullptr;
  // Interval proof on the *valid* lanes only. Every intermediate must fit
  // signed i32; unsupported arithmetic or undecidable guards reject the plan.
  std::optional<Bounds> range(Value v, Value a = {}, Value b = {}) {
    if (v == iv) return Bounds{0, programs - 1};
    if (a && v == a) return Bounds{0, 0};
    if (b && v == b) return Bounds{0, width - 1};
    if (auto n = staticInt(OpFoldResult(v))) return Bounds{*n, *n};
    Operation *op = v.getDefiningOp();
    if (!op) return std::nullopt;
    StringRef n = name(op);
    if (n == "arith.index_cast") {
      if (!(v.getType().isIndex() || v.getType().isInteger(32)) ||
          !(op->getOperand(0).getType().isIndex() || op->getOperand(0).getType().isInteger(32))) return std::nullopt;
      auto r = range(op->getOperand(0), a, b);
      if (!r || r->lo < 0 || r->hi > std::numeric_limits<int32_t>::max()) return std::nullopt;
      return r;
    }
    if (n == "arith.select") {
      auto p = range(op->getOperand(0), a, b);
      if (!p || p->lo != p->hi) return std::nullopt;
      return range(op->getOperand(p->lo ? 1 : 2), a, b);
    }
    if (op->getNumOperands() != 2) return std::nullopt;
    auto x = range(op->getOperand(0), a, b), y = range(op->getOperand(1), a, b);
    if (!x || !y || x->lo < 0 || y->lo < 0 || x->hi > std::numeric_limits<int32_t>::max() || y->hi > std::numeric_limits<int32_t>::max()) return std::nullopt;
    Bounds r{0, 0};
    if ((n == "arith.addi" || n == "arith.muli") && !(v.getType().isIndex() || v.getType().isInteger(32))) return std::nullopt;
    if (n == "arith.addi") r = {x->lo + y->lo, x->hi + y->hi};
    else if (n == "arith.muli") r = {x->lo * y->lo, x->hi * y->hi};
    else if (n == "arith.andi" && x->hi <= 1 && y->hi <= 1) r = {x->lo & y->lo, x->hi & y->hi};
    else if (auto p = dyn_cast<arith::CmpIOp>(op)) {
      using P = arith::CmpIPredicate;
      switch (p.getPredicate()) {
      case P::slt: case P::ult: r = {x->hi < y->lo, x->lo < y->hi}; break;
      case P::sle: case P::ule: r = {x->hi <= y->lo, x->lo <= y->hi}; break;
      case P::sge: case P::uge: r = {x->lo >= y->hi, x->hi >= y->lo}; break;
      case P::sgt: case P::ugt: r = {x->lo > y->hi, x->hi > y->lo}; break;
      default: return std::nullopt;
      }
    } else return std::nullopt;
    if (r.hi > std::numeric_limits<int32_t>::max()) return std::nullopt;
    return r;
  }
  bool alwaysTrue(Value v, Value a = {}, Value b = {}) {
    auto r = range(v, a, b); return r && r->lo == 1 && r->hi == 1;
  }
  // Full-width tiles have no column padding. A splatted row predicate
  // is sufficient only when the interval proof makes it true everywhere.
  static bool negativeInfinity(Value v) {
    auto op = v.getDefiningOp<arith::ConstantOp>();
    auto a = op ? dyn_cast<FloatAttr>(op.getValue()) : FloatAttr();
    return a && a.getValue().isInfinity() && a.getValue().isNegative();
  }
  // Match the actual local iota, not just its tensor shape.
  bool localIota(Value v, int64_t size) {
    if (!integerTensor(v, {size}, 32)) return false;
    auto g = generic(v, 0);
    if (!g) return false;
    Block &b = g->getRegion(0).front();
    if (std::distance(b.begin(), b.end()) != 3) return false;
    auto idx = dyn_cast<linalg::IndexOp>(&b.front());
    auto castOp = dyn_cast<arith::IndexCastOp>(&*std::next(b.begin()));
    return idx && idx.getDim() == 0 && castOp &&
           castOp->getOperand(0) == idx->getResult(0) &&
           castOp->getResult(0).getType().isInteger(32) &&
           yielded(b) == castOp->getResult(0);
  }
  // Global row = pid * tileRows + local row. The product is bounded
  // by total, so all i32 index arithmetic here is representable.
  bool globalRow(Value v) {
    if (!integerTensor(v, {tileRows, 1}, 32)) return false;
    auto g = generic(v, 2);
    if (!scalar(g, "arith.addi", {0, 1}, false) ||
        fillScalar(g->getOperand(0)) != rowBase) return false;
    auto *ex = def(g->getOperand(1), "tensor.expand_shape");
    return ex && localIota(ex->getOperand(0), tileRows);
  }
  // Only accept the two exact rank-2 projected broadcast maps.
  bool projectedBroadcast(Value v, bool row) {
    auto g = generic(v, 1, false);
    if (!g || !shape(v, {tileRows, width}) ||
        !(row ? shape(g->getOperand(0), {tileRows, 1})
              : shape(g->getOperand(0), {1, width}))) return false;
    auto map = g.getIndexingMapsArray().front();
    if (map.getNumDims() != 2 || map.getNumResults() != 2 || map.getNumSymbols()) return false;
    auto *ctx = g->getContext();
    AffineExpr zeroExpr = getAffineConstantExpr(0, ctx);
    AffineExpr d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx);
    if (map.getResult(0) != (row ? d0 : zeroExpr) ||
        map.getResult(1) != (row ? zeroExpr : d1)) return false;
    Block &b = g->getRegion(0).front();
    return std::distance(b.begin(), b.end()) == 1 && yielded(b) == b.getArgument(0);
  }
  bool fullTileMask(Value v) {
    if (!integerTensor(v, {tileRows, width}, 1) || !projectedBroadcast(v, true)) return false;
    auto g = v.getDefiningOp<linalg::GenericOp>();
    auto cmpOp = generic(g->getOperand(0), 2);
    if (!scalar(cmpOp, "arith.cmpi", {0, 1}, false) ||
        cast<arith::CmpIOp>(&cmpOp->getRegion(0).front().front()).getPredicate() != arith::CmpIPredicate::slt ||
        !globalRow(cmpOp->getOperand(0))) return false;
    Value bound = fillScalar(cmpOp->getOperand(1));
    return bound && bound.getType().isInteger(32) && cst(bound, rows);
  }
  // Match the column mask exactly: (iota < width) AND (pid < rows).
  bool mask(Value v) {
    if (tileRows > 1) return fullTileMask(v);
    if (!shape(v, {1, tile})) return false;
    if (tile == width) {
      Value row = fillScalar(v);
      if (row && row.getType().isInteger(1) && alwaysTrue(row)) return true;
    }
    auto andOp = generic(v, 2);
    if (!scalar(andOp, "arith.andi", {0, 1})) return false;
    Value row = fillScalar(andOp->getOperand(1));
    if (!row || !alwaysTrue(row)) return false;
    auto compare = generic(andOp->getOperand(0), 2);
    if (!scalar(compare, "arith.cmpi", {0, 1}, false) ||
        cast<arith::CmpIOp>(&compare->getRegion(0).front().front()).getPredicate() != arith::CmpIPredicate::slt) return false;
    auto bound = fillScalar(compare->getOperand(1));
    if (!bound || !cst(bound, width)) return false;
    auto *expand = def(compare->getOperand(0), "tensor.expand_shape");
    if (!expand || !shape(expand->getOperand(0), {tile})) return false;
    auto iota = generic(expand->getOperand(0), 0);
    if (!iota) return false;
    Block &body = iota->getRegion(0).front();
    if (std::distance(body.begin(), body.end()) != 3) return false;
    auto index = dyn_cast<linalg::IndexOp>(&body.front());
    if (!index || index.getDim() != 0) return false;
    auto castOp = dyn_cast<arith::IndexCastOp>(&*std::next(body.begin()));
    return castOp && castOp->getOperand(0) == index->getResult(0) &&
        castOp->getResult(0).getType().isInteger(32) && yielded(body) == castOp->getResult(0);
  }
  // Recognize a masked flat embedding read and its exact index assertion.
  // This is a conditional rewrite: the caller must check all token IDs
  // against the recorded vocabulary size before invoking the lowered kernel.
  Operation *embeddingAssert = nullptr, *embeddingAssertGeneric = nullptr;
  Operation *tokenGather = nullptr, *tableGather = nullptr;
  Value embeddingIds, embeddingTable;
  int64_t vocab = 0;
  static bool splatZero(Value v) {
    auto c = v.getDefiningOp<arith::ConstantOp>();
    auto a = c ? dyn_cast<DenseElementsAttr>(c.getValue()) : DenseElementsAttr();
    if (!a || !a.isSplat()) return false;
    Attribute x = a.getSplatValue<Attribute>();
    if (auto f = dyn_cast<FloatAttr>(x))
      return f.getValue().isZero() && !f.getValue().isNegative();
    if (auto i = dyn_cast<IntegerAttr>(x)) return i.getValue().isZero();
    return false;
  }
  static Operation *gather0(Value v) {
    auto *g = def(v, "tensor.gather");
    if (!g || g->getNumOperands() != 2 || g->getNumResults() != 1) return nullptr;
    auto dims = g->getAttrOfType<DenseI64ArrayAttr>("gather_dims");
    return dims && dims.size() == 1 && dims[0] == 0 && !g->hasAttr("unique") ? g : nullptr;
  }
  bool entryArg(Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == entry &&
      !llvm::any_of(carriedParents, [&](const auto &p) { return p.second == v; });
  }
  bool integerTensor(Value v, ArrayRef<int64_t> dims, unsigned bits) {
    return shape(v, dims) && cast<RankedTensorType>(v.getType()).getElementType().isInteger(bits);
  }
  bool matchBound(Value v, Value token, arith::CmpIPredicate predicate, int64_t bound) {
    auto g = generic(v, 2);
    if (!scalar(g, "arith.cmpi", {0, 1}, false) || g->getOperand(0) != token ||
        cast<arith::CmpIOp>(&g->getRegion(0).front().front()).getPredicate() != predicate) return false;
    Value b = fillScalar(g->getOperand(1));
    return b && b.getType().isInteger(64) && cst(b, bound);
  }
  bool matchEmbedding(Value v, SmallVector<Value> &inputs) {
    auto func = loop->getParentOfType<func::FuncOp>();
    if (!func || !func->getAttrOfType<UnitAttr>("tts.assume_disjoint_args") ||
        !func->getAttrOfType<UnitAttr>("tts.assume_valid_embedding_indices") || embeddingAssert) return false;
    auto *sel = def(v, "arith.select");
    if (!sel || !shape(v, {1, tile}) || !mask(sel->getOperand(0)) ||
        !splatZero(sel->getOperand(2))) return false;
    Value m = sel->getOperand(0);
    auto *tg = gather0(sel->getOperand(1));
    if (!tg || tg->getBlock() != loop.getBody() || !entryArg(tg->getOperand(0))) return false;
    Value table = tg->getOperand(0);
    auto tableTy = dyn_cast<RankedTensorType>(table.getType());
    auto resultTy = cast<RankedTensorType>(v.getType());
    if (!tableTy || !tableTy.hasStaticShape() || tableTy.getEncoding() || tableTy.getRank() != 1 ||
        tableTy.getElementType() != resultTy.getElementType() || tableTy.getDimSize(0) <= 0 ||
        tableTy.getDimSize(0) % width || !integerTensor(tg->getOperand(1), {1, tile, 1}, 64)) return false;
    int64_t n = tableTy.getDimSize(0) / width;
    // Ensure all original offset arithmetic (including padded lanes) fits i64.
    if (tableTy.getDimSize(0) > std::numeric_limits<int64_t>::max() - tile) return false;
    auto *expand = def(tg->getOperand(1), "tensor.expand_shape");
    auto *safe = expand ? def(expand->getOperand(0), "arith.select") : nullptr;
    if (!safe || safe->getOperand(0) != m || !splatZero(safe->getOperand(2)) ||
        !integerTensor(safe->getResult(0), {1, tile}, 64)) return false;
    auto add = generic(safe->getOperand(1), 2);
    if (!scalar(add, "arith.addi", {0, 1}, false)) return false;
    auto ext = generic(add->getOperand(0), 1);
    auto andOp = generic(m, 2);
    auto compare = generic(andOp->getOperand(0), 2);
    if (!scalar(ext, "arith.extsi", {0}, false) || ext->getOperand(0) != compare->getOperand(0) ||
        !integerTensor(ext->getOperand(0), {1, tile}, 32) || !integerTensor(ext->getResult(0), {1, tile}, 64)) return false;
    auto bcast = generic(add->getOperand(1), 1, false);
    if (!bcast || !integerTensor(bcast->getOperand(0), {1, 1}, 64) ||
        !integerTensor(bcast->getResult(0), {1, tile}, 64)) return false;
    auto map = bcast.getIndexingMapsArray().front();
    auto z = getAffineConstantExpr(0, sel->getContext());
    Block &bb = bcast->getRegion(0).front();
    if (map.getNumDims() != 2 || map.getNumSymbols() || map.getNumResults() != 2 ||
        map.getResult(0) != z || map.getResult(1) != z ||
        std::distance(bb.begin(), bb.end()) != 1 || yielded(bb) != bb.getArgument(0)) return false;
    auto mul = generic(bcast->getOperand(0), 2);
    if (!scalar(mul, "arith.muli", {0, 1}, false)) return false;
    Value stride = fillScalar(mul->getOperand(1));
    if (!stride || !stride.getType().isInteger(64) || !cst(stride, width)) return false;
    Value token = mul->getOperand(0);
    auto *ig = gather0(token);
    if (!ig || ig->getBlock() != loop.getBody() || !integerTensor(token, {1, 1}, 64) || !entryArg(ig->getOperand(0)) ||
        !integerTensor(ig->getOperand(0), {rows}, 64) || !integerTensor(ig->getOperand(1), {1, 1, 1}, 32)) return false;
    Value pid = fillScalar(ig->getOperand(1));
    auto *pc = pid ? def(pid, "arith.index_cast") : nullptr;
    if (!pc || pc->getOperand(0) != iv || !pid.getType().isInteger(32)) return false;
    // Verify the actual assertion dataflow, not the diagnostic text.
    Operation *assertion = nullptr, *assertGeneric = nullptr;
    for (Operation &op : loop.getBody()->without_terminator()) {
      auto g = dyn_cast<linalg::GenericOp>(&op);
      if (!g || g->getNumResults() || g.getNumDpsInputs() != 1 || g.getNumDpsInits() ||
          g.getNumLoops() != 2 || g.getNumParallelLoops() != 2 || !llvm::hasSingleElement(g->getRegion(0))) continue;
      auto maps = g.getIndexingMapsArray();
      Block &b = g->getRegion(0).front();
      if (maps.size() != 1 || !maps[0].isIdentity() || b.getNumArguments() != 1 ||
          std::distance(b.begin(), b.end()) != 2 || name(&b.front()) != "cf.assert" ||
          b.front().getNumOperands() != 1 || b.front().getOperand(0) != b.getArgument(0) ||
          name(b.getTerminator()) != "linalg.yield" || b.getTerminator()->getNumOperands()) continue;
      auto either = generic(g->getOperand(0), 2);
      if (!scalar(either, "arith.ori", {0, 1})) continue;
      Value inactive = fillScalar(either->getOperand(1));
      auto inactiveRange = inactive ? range(inactive) : std::nullopt;
      if (!inactiveRange || inactiveRange->lo != 0 || inactiveRange->hi != 0) continue;
      auto both = generic(either->getOperand(0), 2);
      if (!scalar(both, "arith.andi", {0, 1}) ||
          !matchBound(both->getOperand(0), token, arith::CmpIPredicate::sge, 0) ||
          !matchBound(both->getOperand(1), token, arith::CmpIPredicate::slt, n)) continue;
      if (assertion || !op.isBeforeInBlock(tg)) return false;
      assertion = &b.front(); assertGeneric = &op;
    }
    if (!assertion) return false;
    embeddingAssert = assertion; embeddingAssertGeneric = assertGeneric;
    tokenGather = ig; tableGather = tg;
    embeddingIds = ig->getOperand(0); embeddingTable = table; vocab = n;
    inputs = {embeddingTable, embeddingIds};
    return true;
  }
  enum class K { Matrix, Weight, Fill, Generic, Reduce, Expand, Broadcast, Embedding, RowIndex, ColumnIndex, RowPositions, Forward };
  struct Node { K kind; Value old; SmallVector<Value> inputs; SmallVector<int64_t> dims; };
  SmallVector<Node> nodes;
  llvm::DenseMap<Value, unsigned> seen;
  bool visit(Value v) {
    if (seen.count(v)) return true;
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!ty || !ty.hasStaticShape() || ty.getEncoding()) return false;
    Type elem = ty.getElementType();
    if (!isa<FloatType>(elem) &&
        !(tile == width && (elem.isInteger(1) || elem.isInteger(32) || elem.isInteger(64)))) return false;
    Operation *op = v.getDefiningOp();
    if (!op || op->getNumResults() != 1) return false;
    Node p{K::Generic, v, {}, {}};
    if (shape(v, {tileRows, tile}) || (tileRows > 1 && shape(v, {1, width}))) p.dims = {rows, width};
    else if (shape(v, {tileRows, 1})) p.dims = {rows, 1};
    else if (shape(v, {tileRows})) p.dims = {rows};
    else return false;
    if (name(op) == "arith.select") {
      if (tileRows != 1 || !matchEmbedding(v, p.inputs)) return false;
      p.kind = K::Embedding;
    } else if (name(op) == "tensor.generate") {
      if (!shape(v, {1, tile}) || op->getNumOperands() || !llvm::hasSingleElement(op->getRegion(0))) return false;
      Block &b = op->getRegion(0).front();
      if (b.getNumArguments() != 2) return false;
      Value value = yielded(b);
      if (!value) return false;
      // Unmasked read of a shared column vector (e.g. attention mask).
      if (tile == width && std::distance(b.begin(), b.end()) == 2) {
        auto read = dyn_cast<tensor::ExtractOp>(&b.front());
        if (read && read->getNumOperands() == 2 && value == read->getResult(0) &&
            entryArg(read->getOperand(0)) && shape(read->getOperand(0), {width}) &&
            read->getOperand(1) == b.getArgument(1) &&
            cast<RankedTensorType>(read->getOperand(0).getType()).getElementType() == elem) {
          p.kind = K::Weight; p.inputs = {read->getOperand(0)};
          seen.try_emplace(v, nodes.size()); nodes.push_back(std::move(p)); return true;
        }
      }
      if (tileRows > 1) return false;
      auto branch = value.getDefiningOp<scf::IfOp>();
      if (!branch || branch->getNumResults() != 1 || !llvm::hasSingleElement(branch->getRegion(0)) ||
          !llvm::hasSingleElement(branch->getRegion(1))) return false;
      Block &thenBody = branch->getRegion(0).front();
      Block &elseBody = branch->getRegion(1).front();
      if (std::distance(thenBody.begin(), thenBody.end()) != 2 || std::distance(elseBody.begin(), elseBody.end()) != 1) return false;
      auto read = dyn_cast<tensor::ExtractOp>(&thenBody.front());
      if (!read || read->getNumOperands() != 2 || yielded(thenBody) != read->getResult(0) ||
          !alwaysTrue(branch->getOperand(0), b.getArgument(0), b.getArgument(1))) return false;
      Value src = read->getOperand(0), idx = read->getOperand(1);
      auto arg = dyn_cast<BlockArgument>(src);
      // An in-place input may read its own current row: the only write in
      // each preceding iteration targets an earlier, disjoint row.
      auto parent = carriedParents.find(src);
      bool isCarried = parent != carriedParents.end();
      if (isCarried) src = parent->second;
      arg = dyn_cast<BlockArgument>(src);
      if (!arg || arg.getOwner() != entry) return false;
      auto srcTy = dyn_cast<RankedTensorType>(src.getType());
      if (!srcTy || srcTy.getElementType() != ty.getElementType()) return false;
      if (shape(src, {total})) {
        auto *add = def(idx, "arith.addi");
        if (!add || add->getOperand(0) != offset || add->getOperand(1) != b.getArgument(1)) return false;
        p.kind = K::Matrix;
      } else if (!isCarried && shape(src, {width}) && idx == b.getArgument(1)) p.kind = K::Weight;
      else return false;
      p.inputs = {src};
    } else if (name(op) == "linalg.fill") {
      Value s = fillScalar(v);
      if (!s || s.getType() != elem) return false;
      if (s.getDefiningOp<arith::ConstantOp>()) {
        p.kind = K::Fill; p.inputs = {s};
      } else {
        // Query position = signed remainder of the nonnegative row IV.
        auto *ext = def(s, "arith.extsi");
        auto *rem = ext ? def(ext->getOperand(0), "arith.remsi") : nullptr;
        auto *cast = rem ? def(rem->getOperand(0), "arith.index_cast") : nullptr;
        if (tileRows != 1 || tile != width || !shape(v, {1, tile}) || !elem.isInteger(64) ||
            !cast || cast->getOperand(0) != iv || !cast->getResult(0).getType().isInteger(32) ||
            !cst(rem->getOperand(1), width) || !defaultAttrs(*ext) || !defaultAttrs(*rem)) return false;
        p.kind = K::RowIndex;
      }
    } else if (name(op) == "linalg.reduce") {
      // Match additive reduction over the transposed, explicitly zero-masked
      // row. Crop padding only after establishing the exact mask and zero.
      if (!shape(v, {tileRows}) || op->getNumOperands() != 2 || !llvm::hasSingleElement(op->getRegion(0))) return false;
      auto dims = op->getAttrOfType<DenseI64ArrayAttr>("dimensions");
      if (!dims || dims.size() != 1 || dims[0] != 0) return false;
      Block &b = op->getRegion(0).front();
      bool maxNum = name(&b.front()) == "arith.maxnumf";
      if (b.getNumArguments() != 2 || std::distance(b.begin(), b.end()) != 2 ||
          (name(&b.front()) != "arith.addf" && !(tile == width && maxNum)) ||
          !defaultAttrs(b.front()) || b.front().getOperand(0) != b.getArgument(0) || b.front().getOperand(1) != b.getArgument(1) ||
          yielded(b) != b.front().getResult(0)) return false;
      auto *tr = def(op->getOperand(0), "linalg.transpose");
      if (!tr || !shape(op->getOperand(0), {tile, tileRows}) || !shape(tr->getOperand(0), {tileRows, tile})) return false;
      auto perm = tr->getAttrOfType<DenseI64ArrayAttr>("permutation");
      if (!perm || perm.size() != 2 || perm[0] != 1 || perm[1] != 0) return false;
      auto sel = generic(tr->getOperand(0), 3);
      if (!scalar(sel, "arith.select", {0, 1, 2}) || !mask(sel->getOperand(0))) return false;
      Value pad = fillScalar(sel->getOperand(2)), init = fillScalar(op->getOperand(1));
      if (!pad || !init || (maxNum ? (!negativeInfinity(pad) || !negativeInfinity(init))
                                    : (!zero(pad) || !zero(init)))) return false;
      p.kind = K::Reduce; p.inputs = {sel->getOperand(1), op->getOperand(1)};
      for (auto x : p.inputs) if (!visit(x)) return false;
    } else if (name(op) == "tensor.expand_shape") {
      if (tileRows > 1 && shape(v, {tileRows, width})) {
        auto slice = op->getOperand(0).getDefiningOp<tensor::ExtractSliceOp>();
        if (!slice || !shape(slice->getResult(0), {tileRows * width}) ||
            slice.getMixedOffsets().size() != 1 ||
            dyn_cast<Value>(slice.getMixedOffsets()[0]) != offset ||
            staticInt(slice.getMixedSizes()[0]) != tileRows * width ||
            staticInt(slice.getMixedStrides()[0]) != 1) return false;
        auto parent = carriedParents.find(slice.getSource());
        if (parent == carriedParents.end() || !shape(parent->second, {total}) ||
            !isa<BlockArgument>(parent->second) ||
            cast<BlockArgument>(parent->second).getOwner() != entry ||
            cast<RankedTensorType>(parent->second.getType()).getElementType() != elem) return false;
        p.kind = K::Matrix; p.inputs = {parent->second};
      } else if (tile == width && shape(v, {1, tile}) && elem.isInteger(32) &&
          shape(op->getOperand(0), {tile})) {
        auto iota = generic(op->getOperand(0), 0);
        if (!iota) return false;
        Block &b = iota->getRegion(0).front();
        if (std::distance(b.begin(), b.end()) != 3) return false;
        auto idx = dyn_cast<linalg::IndexOp>(&b.front());
        auto cast = dyn_cast<arith::IndexCastOp>(&*std::next(b.begin()));
        if (!idx || idx.getDim() != 0 || !cast || cast->getOperand(0) != idx->getResult(0) ||
            !cast->getResult(0).getType().isInteger(32) || yielded(b) != cast->getResult(0)) return false;
        p.kind = K::ColumnIndex;
      } else {
        if (!shape(v, {tileRows, 1}) || !shape(op->getOperand(0), {tileRows}) || !visit(op->getOperand(0))) return false;
        p.kind = K::Expand; p.inputs = {op->getOperand(0)};
      }
    } else if (auto g = dyn_cast<linalg::GenericOp>(op)) {
      unsigned n = g.getNumDpsInputs();
      if (tileRows > 1 && n == 2 && integerTensor(v, {tileRows, 1}, 32) &&
          scalar(g, "arith.remsi", {0, 1})) {
        Value divisor = fillScalar(g->getOperand(1));
        if (!globalRow(g->getOperand(0)) || !divisor || !divisor.getType().isInteger(32) ||
            !cst(divisor, width)) return false;
        p.kind = K::RowPositions;
      } else if (tileRows > 1 && n == 1 && shape(v, {tileRows, width}) &&
                 (shape(g->getOperand(0), {tileRows, 1}) || shape(g->getOperand(0), {1, width}))) {
        bool row = shape(g->getOperand(0), {tileRows, 1});
        if (!projectedBroadcast(v, row) || !visit(g->getOperand(0))) return false;
        p.kind = row ? K::Broadcast : K::Forward;
        p.inputs = {g->getOperand(0)};
      } else if (tileRows == 1 && n == 1 && shape(v, {1, tile}) && shape(g->getOperand(0), {1, 1})) {
        auto bcast = generic(v, 1, false);
        if (!bcast) return false;
        auto map = bcast.getIndexingMapsArray().front();
        if (map.getNumDims() != 2 || map.getNumResults() != 2 || map.getNumSymbols() ||
            map.getResult(0) != getAffineConstantExpr(0, op->getContext()) || map.getResult(1) != getAffineConstantExpr(0, op->getContext())) return false;
        Block &b = bcast->getRegion(0).front();
        if (std::distance(b.begin(), b.end()) != 1 || yielded(b) != b.getArgument(0) || !visit(g->getOperand(0))) return false;
        p.kind = K::Broadcast; p.inputs = {g->getOperand(0)};
      } else {
        if (n < 1 || n > 3 || !generic(v, n)) return false;
        Block &b = g->getRegion(0).front();
        StringRef s = name(&b.front());
        bool unary = s == "arith.extf" || s == "arith.truncf" || s == "math.rsqrt" || s == "arith.negf" || s == "math.exp";
        bool binary = s == "arith.addf" || s == "arith.mulf" || s == "arith.divf" || s == "arith.subf";
        if (tile == width && s == "arith.cmpi") {
          if (n != 2 || !scalar(g, s, {0, 1}, false)) return false;
          auto pred = cast<arith::CmpIOp>(&b.front()).getPredicate();
          if (pred != arith::CmpIPredicate::sle && pred != arith::CmpIPredicate::ne) return false;
        } else if (tile == width && s == "arith.select") {
          if (n != 3 || !scalar(g, s, {0, 1, 2})) return false;
        } else {
          if (tile == width) {
            unary |= s == "arith.extsi";
            binary |= s == "arith.andi" && elem.isInteger(1);
          }
          if ((!unary && !binary) || n != (unary ? 1u : 2u) ||
              !scalar(g, s, unary ? ArrayRef<unsigned>{0} : ArrayRef<unsigned>{0, 1})) return false;
        }
        for (unsigned i = 0; i < n; ++i) {
          Value x = g->getOperand(i);
          if (!visit(x)) return false;
          p.inputs.push_back(x);
        }
      }
    } else return false;
    seen.try_emplace(v, nodes.size()); nodes.push_back(std::move(p)); return true;
  }
  bool run() {
    unsigned count = loop->getNumResults();
    if (!count || loop->getNumOperands() != 3 + count || !cst(loop->getOperand(0), 0) || !cst(loop->getOperand(2), 1)) return false;
    auto r = staticInt(OpFoldResult(loop->getOperand(1)));
    auto fullTy = dyn_cast<RankedTensorType>(loop->getResult(0).getType());
    if (!r || *r <= 1 || !fullTy || !fullTy.hasStaticShape() || fullTy.getRank() != 1 || fullTy.getEncoding() || !isa<FloatType>(fullTy.getElementType())) return false;
    programs = rows = *r; total = fullTy.getDimSize(0);
    if (total <= 0 || total > std::numeric_limits<int32_t>::max() || total % rows) return false;
    width = total / rows;
    auto func = loop->getParentOfType<func::FuncOp>();
    if (!func || !llvm::hasSingleElement(func.getBody()) || loop->getBlock() != &func.getBody().front()) return false;
    entry = &func.getBody().front();
    Block &body = *loop.getBody();
    if (body.getNumArguments() != 1 + count || body.getTerminator()->getNumOperands() != count) return false;
    if (count > 1) {
      auto map = func->getAttrOfType<DenseI64ArrayAttr>("tts.output_args");
      if (!func->getAttrOfType<UnitAttr>("tts.assume_disjoint_args") || !map || map.size() != count) return false;
      for (unsigned i = 0; i < count; ++i) {
        auto arg = dyn_cast<BlockArgument>(loop->getOperand(3 + i));
        if (!arg || arg.getOwner() != entry || map[i] != arg.getArgNumber() ||
            (i && map[i] <= map[i-1])) return false;
      }
    }
    iv = body.getArgument(0);
    SmallVector<Value> results;
    for (unsigned i = 0; i < count; ++i) {
      Value carried = body.getArgument(1 + i);
      if (!shape(carried, {total}) || carried.getType() != loop->getResult(i).getType()) return false;
      carriedParents.try_emplace(carried, loop->getOperand(3 + i));
      Value update = body.getTerminator()->getOperand(i);
      auto branch = update.getDefiningOp<scf::IfOp>();
      if (!branch || !llvm::hasSingleElement(branch->getRegion(0)) || !llvm::hasSingleElement(branch->getRegion(1))) return false;
      Block &tb = branch->getRegion(0).front(), &eb = branch->getRegion(1).front();
      // Canonicalization may combine adjacent scf.if operations with the
      // same guard. Match each yielded insert, not the branch's first op.
      unsigned resultNo = cast<OpResult>(update).getResultNumber();
      unsigned branchCount = branch->getNumResults();
      if (std::distance(tb.begin(), tb.end()) != branchCount + 1 ||
          std::distance(eb.begin(), eb.end()) != 1 ||
          tb.getTerminator()->getNumOperands() != branchCount ||
          eb.getTerminator()->getNumOperands() != branchCount ||
          eb.getTerminator()->getOperand(resultNo) != carried) return false;
      for (Operation &op : tb.without_terminator())
        if (!isa<tensor::InsertSliceOp>(op)) return false;
      auto insert = tb.getTerminator()->getOperand(resultNo).getDefiningOp<tensor::InsertSliceOp>();
      if (!insert || insert->getBlock() != &tb || insert.getDest() != carried ||
          insert.getMixedOffsets().size() != 1 || staticInt(insert.getMixedSizes()[0]) != width || staticInt(insert.getMixedStrides()[0]) != 1) return false;
      Value thisOffset = dyn_cast<Value>(insert.getMixedOffsets()[0]);
      if (!thisOffset || (offset && offset != thisOffset)) return false;
      offset = thisOffset;
      // A full-width multi-row tile is flattened by collapse_shape before
      // the store. Derive its geometry from that source, not kernel names.
      if (auto collapse = insert.getSource().getDefiningOp<tensor::CollapseShapeOp>()) {
        auto ty = dyn_cast<RankedTensorType>(collapse->getOperand(0).getType());
        auto grid = func->getAttrOfType<DenseI64ArrayAttr>("tts.grid");
        if (count != 1 || !func->getAttrOfType<UnitAttr>("tts.assume_disjoint_args")) return false;
        auto parent = dyn_cast<BlockArgument>(loop->getOperand(3));
        if (!parent || parent.getOwner() != entry || !grid || grid.size() != 3 ||
            grid[0] != programs || grid[1] != 1 || grid[2] != 1 ||
            !ty || !ty.hasStaticShape() || ty.getEncoding() || ty.getRank() != 2 ||
            ty.getDimSize(0) <= 1 || ty.getDimSize(1) <= ty.getDimSize(0) ||
            ty.getDimSize(1) != width / ty.getDimSize(0) || width % ty.getDimSize(0) ||
            !shape(insert.getSource(), {width}) || ty.getElementType() != fullTy.getElementType()) return false;
        tileRows = ty.getDimSize(0);
        tile = ty.getDimSize(1);
        width = tile;
        rows = total / width;
        auto *flatMul = def(offset, "arith.muli");
        auto *toIndex = flatMul ? def(flatMul->getOperand(0), "arith.index_cast") : nullptr;
        auto *base = toIndex ? def(toIndex->getOperand(0), "arith.muli") : nullptr;
        auto *pid = base ? def(base->getOperand(0), "arith.index_cast") : nullptr;
        if (!pid || pid->getOperand(0) != iv || !pid->getResult(0).getType().isInteger(32) ||
            !base->getResult(0).getType().isInteger(32) || !cst(base->getOperand(1), tileRows) ||
            !toIndex->getResult(0).getType().isIndex() || !offset.getType().isIndex() ||
            !cst(flatMul->getOperand(1), width) ||
            !alwaysTrue(branch->getOperand(0))) return false;
        rowBase = base->getResult(0);
        results.push_back(collapse->getOperand(0));
        continue;
      }
      auto *oc = def(offset, "arith.index_cast");
      auto *mul = oc ? def(oc->getOperand(0), "arith.muli") : nullptr;
      auto *pc = mul ? def(mul->getOperand(0), "arith.index_cast") : nullptr;
      if (!pc || pc->getOperand(0) != iv || !pc->getResult(0).getType().isInteger(32) || !cst(mul->getOperand(1), width) || !alwaysTrue(branch->getOperand(0))) return false;
      auto slice = insert.getSource().getDefiningOp<tensor::ExtractSliceOp>();
      if (!slice || !shape(insert.getSource(), {width}) || slice.getMixedOffsets().size() != 2 ||
          staticInt(slice.getMixedOffsets()[0]) != 0 || staticInt(slice.getMixedOffsets()[1]) != 0 ||
          staticInt(slice.getMixedSizes()[0]) != 1 || staticInt(slice.getMixedSizes()[1]) != width ||
          staticInt(slice.getMixedStrides()[0]) != 1 || staticInt(slice.getMixedStrides()[1]) != 1) return false;
      Value result = slice.getSource();
      auto ty = dyn_cast<RankedTensorType>(result.getType());
      if (!ty || ty.getRank() != 2 || !ty.hasStaticShape() || ty.getDimSize(0) != 1 || ty.getDimSize(1) < width ||
          ty.getElementType() != cast<RankedTensorType>(carried.getType()).getElementType() ||
          (tile && tile != ty.getDimSize(1))) return false;
      tile = ty.getDimSize(1);
      if (tile > std::numeric_limits<int32_t>::max()) return false;
      results.push_back(result);
    }
    // The mask vector must not overlap the in-place score buffer.
    // Keep this new full-width path conditional on the caller's alias guard.
    if (tile == width && !func->getAttrOfType<UnitAttr>("tts.assume_disjoint_args")) return false;
    for (Value result : results)
      if (!visit(result) || nodes[seen.lookup(result)].dims != SmallVector<int64_t>{rows, width}) return false;
    // Reject any effects or operations outside the supported pure IR subset,
    // including unknown operations nested inside a region.
    bool allowed = true;
    loop->walk([&](Operation *op) {
      StringRef n = name(op);
      if (op == embeddingAssert || op == embeddingAssertGeneric ||
          op == tokenGather || op == tableGather) return;
      if (embeddingAssert && (n == "arith.ori" || n == "arith.extsi")) return;
      if (tile == width && (n == "arith.extsi" || n == "arith.remsi" || n == "arith.maxnumf")) return;
      if (n.starts_with("linalg.") && n != "linalg.yield" && n != "linalg.index") {
        if (op->getNumResults() == 0 || llvm::any_of(op->getOperands(), [](Value v) { return isa<BaseMemRefType>(v.getType()); })) { allowed = false; return; }
      }
      if (op == loop.getOperation() || n == "scf.if" || n == "scf.yield" ||
          n == "tensor.generate" || n == "tensor.yield" || n == "tensor.extract" ||
          n == "tensor.empty" || n == "tensor.expand_shape" || n == "tensor.extract_slice" || n == "tensor.insert_slice" ||
          (tileRows > 1 && n == "tensor.collapse_shape") ||
          n == "linalg.generic" || n == "linalg.yield" || n == "linalg.fill" || n == "linalg.index" ||
          n == "linalg.transpose" || n == "linalg.reduce" || n == "math.rsqrt" ||
          n == "arith.constant" || n == "arith.index_cast" || n == "arith.cmpi" || n == "arith.muli" ||
          n == "arith.addi" || n == "arith.andi" || n == "arith.select" || n == "arith.extf" ||
          n == "arith.truncf" || n == "arith.addf" || n == "arith.mulf" || n == "arith.divf" || n == "arith.subf" || n == "arith.negf" || n == "math.exp") return;
      allowed = false;
    });
    if (!allowed) return false;
    if (!llvm::any_of(nodes, [](const Node &n) { return n.kind == K::Reduce; })) return false;
    OpBuilder builder(loop);
    Location loc = loop.getLoc();
    llvm::DenseMap<Value, Value> lifted;
    SmallVector<ReassociationIndices> groups{{0, 1}};
    for (const auto &p : nodes) {
      auto oldTy = cast<RankedTensorType>(p.old.getType());
      auto wide = RankedTensorType::get(p.dims, oldTy.getElementType());
      Value newValue;
      if (p.kind == K::Forward) {
        newValue = lifted.lookup(p.inputs[0]);
      } else if (p.kind == K::RowPositions) {
        SmallVector<Attribute> vals;
        for (int64_t i = 0; i < rows; ++i)
          vals.push_back(builder.getIntegerAttr(wide.getElementType(), i % width));
        newValue = arith::ConstantOp::create(builder, loc, wide,
                    DenseElementsAttr::get(wide, ArrayRef<Attribute>(vals))).getResult();
      } else if (p.kind == K::Embedding) {
        auto tableTy = RankedTensorType::get({vocab, width}, wide.getElementType());
        auto indexTy = RankedTensorType::get({rows, 1}, builder.getI64Type());
        Value table = tensor::ExpandShapeOp::create(builder, loc, tableTy, p.inputs[0], groups).getResult();
        Value ids = tensor::ExpandShapeOp::create(builder, loc, indexTy, p.inputs[1], groups).getResult();
        OperationState state(loc, "tensor.gather");
        state.addOperands({table, ids});
        state.addTypes({wide});
        state.addAttribute("gather_dims", builder.getDenseI64ArrayAttr({0}));
        newValue = builder.create(state)->getResult(0);
      } else if (p.kind == K::RowIndex || p.kind == K::ColumnIndex) {
        bool row = p.kind == K::RowIndex;
        int64_t size = row ? rows : width;
        auto vecTy = RankedTensorType::get({size}, wide.getElementType());
        SmallVector<Attribute> vals;
        for (int64_t i = 0; i < size; ++i)
          vals.push_back(builder.getIntegerAttr(wide.getElementType(), row ? i % width : i));
        auto dense = DenseElementsAttr::get(vecTy, ArrayRef<Attribute>(vals));
        Value vec = arith::ConstantOp::create(builder, loc, vecTy, dense).getResult();
        Value init = tensor::EmptyOp::create(builder, loc, p.dims, wide.getElementType()).getResult();
        newValue = linalg::BroadcastOp::create(builder, loc, vec, init,
                    ArrayRef<int64_t>{row ? 1 : 0})->getResult(0);
      } else if (p.kind == K::Matrix) {
        newValue = tensor::ExpandShapeOp::create(builder, loc, wide, p.inputs[0], groups).getResult();
      } else if (p.kind == K::Expand) {
        newValue = tensor::ExpandShapeOp::create(builder, loc, wide, lifted.lookup(p.inputs[0]), groups).getResult();
      } else {
        Value init;
        if (p.kind != K::Reduce)
          init = tensor::EmptyOp::create(builder, loc, p.dims, wide.getElementType()).getResult();
        if (p.kind == K::Weight || p.kind == K::Broadcast) {
          Value src = p.inputs[0];
          int64_t axis = 0;
          if (p.kind == K::Broadcast) {
            auto flat = RankedTensorType::get({rows}, wide.getElementType());
            src = tensor::CollapseShapeOp::create(builder, loc, flat, lifted.lookup(src), groups).getResult();
            axis = 1;
          }
          newValue = linalg::BroadcastOp::create(builder, loc, src, init, ArrayRef<int64_t>{axis})->getResult(0);
        } else {
          SmallVector<Value> operands;
          if (p.kind == K::Fill) operands = {p.inputs[0], init};
          else if (p.kind == K::Reduce) operands = {lifted.lookup(p.inputs[0]), lifted.lookup(p.inputs[1])};
          else {
            for (Value x : p.inputs) operands.push_back(lifted.lookup(x));
            operands.push_back(init);
          }
          Operation *copy = builder.clone(*p.old.getDefiningOp());
          copy->setOperands(operands); copy->getResult(0).setType(wide);
          if (p.kind == K::Reduce) copy->setAttr("dimensions", builder.getDenseI64ArrayAttr({1}));
          newValue = copy->getResult(0);
        }
      }
      lifted[p.old] = newValue;
    }
    for (unsigned i = 0; i < count; ++i) {
      auto ty = cast<RankedTensorType>(loop->getResult(i).getType());
      Value flat = tensor::CollapseShapeOp::create(builder, loc, ty, lifted.lookup(results[i]), groups).getResult();
      loop->getResult(i).replaceAllUsesWith(flat);
    }
    if (embeddingAssert) {
      func->setAttr("tts.embedding_index_arg", builder.getI64IntegerAttr(cast<BlockArgument>(embeddingIds).getArgNumber()));
      func->setAttr("tts.embedding_vocab_size", builder.getI64IntegerAttr(vocab));
    }
    loop->erase();
    return true;
  }
};
} // namespace row_recovery

// Bounded static-index recovery for full-cover rank-one fusion kernels.
// This is an exhaustive proof over a fixed grid, not symbolic alias analysis.
// Reject dynamic offsets, partial/overlapping writes and unknown effects.
namespace static_fusion {
using Indices = std::vector<int64_t>;
struct Read {
  unsigned arg;
  Indices index, mask;
};
struct Write {
  Value value;
  // Empty shape denotes an identity write; otherwise [M,H,C] -> [H,M,C].
  SmallVector<int64_t> shape;
};
struct Analysis {
  triton::FuncOp func;
  Block *entry = nullptr;
  int64_t total = 0, tile = 0, grid = 0;
  SmallVector<RankedTensorType> parents;
  llvm::DenseMap<Value, Indices> ints;
  llvm::DenseMap<Value, Read> reads;
  llvm::DenseMap<Value, Read> pointers;
  llvm::DenseMap<unsigned, Write> writes;
  llvm::DenseMap<Value, Value> lifted;
  llvm::DenseSet<Value> floats;
  SmallVector<Operation *> order;
  bool startedWrite = false;

  explicit Analysis(triton::FuncOp f) : func(f) {}
  static bool fit32(int64_t x) {
    return x >= std::numeric_limits<int32_t>::min() &&
           x <= std::numeric_limits<int32_t>::max();
  }
  static bool integerAttrs(Operation &op) {
    if (auto a=dyn_cast<arith::AddIOp>(&op))
      return a.getOverflowFlags()==arith::IntegerOverflowFlags::none;
    if (auto m=dyn_cast<arith::MulIOp>(&op))
      return m.getOverflowFlags()==arith::IntegerOverflowFlags::none;
    return row_recovery::defaultAttrs(op);
  }
  bool tileType(Value v) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    return t && t.getRank() == 1 && t.getDimSize(0) == tile &&
           !t.getEncoding();
  }
  const Indices *index(Value v) {
    auto it = ints.find(v);
    return it == ints.end() ? nullptr : &it->second;
  }
  std::optional<unsigned> argNumber(Value v) {
    auto a = dyn_cast<BlockArgument>(v);
    if (!a || a.getOwner() != entry || a.getArgNumber() >= parents.size())
      return std::nullopt;
    return a.getArgNumber();
  }
  bool recordRead(Value v, Read r) {
    if (startedWrite || r.arg >= 3 || !tileType(v) ||
        cast<RankedTensorType>(v.getType()).getElementType() != parents[r.arg].getElementType() ||
        r.index.size() != static_cast<size_t>(total)) return false;
    for (int64_t i = 0; i < total; ++i) {
      if (!r.mask.empty() && !r.mask[i]) { r.index[i] = 0; continue; }
      if (r.index[i] < 0 || r.index[i] >= parents[r.arg].getDimSize(0)) return false;
    }
    reads.try_emplace(v, std::move(r)); floats.insert(v);
    order.push_back(v.getDefiningOp()); return true;
  }
  bool recordWrite(Value v, unsigned a, const Indices &idx) {
    if (a < 3 || a >= 5 || writes.count(a) || !floats.count(v) ||
        !tileType(v) || cast<RankedTensorType>(v.getType()).getElementType() != parents[a].getElementType() ||
        idx.size() != static_cast<size_t>(total) || parents[a].getDimSize(0) != total) return false;
    startedWrite = true;
    std::vector<bool> seen(total, false);
    bool identity = true;
    for (int64_t i = 0; i < total; ++i) {
      int64_t j = idx[i];
      if (j < 0 || j >= total || seen[j]) return false;
      seen[j] = true; identity &= i == j;
    }
    Write w{v, {}};
    if (!identity) {
      auto dims = dyn_cast_or_null<DenseI64ArrayAttr>(func.getArgAttr(a, "tts.logical_shape"));
      if (!dims || dims.size() != 4 || dims[0] != 1) return false;
      int64_t h = dims[1], m = dims[2], c = dims[3];
      if (h <= 0 || m <= 0 || c <= 0 || c > total || h > total/c ||
          total % (h*c) || m != total/(h*c)) return false;
      for (int64_t i = 0; i < total; ++i)
        if (idx[i] != (i/c % h)*m*c + (i/(h*c))*c + i%c) return false;
      w.shape = {m,h,c};
    }
    writes.try_emplace(a, std::move(w)); return true;
  }
  bool analyzeGeneric(linalg::GenericOp g) {
    if (g->getNumResults() != 1 || !tileType(g->getResult(0))) return false;
    Value v = g->getResult(0);
    unsigned n = g.getNumDpsInputs();
    if (!row_recovery::generic(v,n) || n > 3) return false;
    Block &b = g->getRegion(0).front();
    Type dst = cast<RankedTensorType>(v.getType()).getElementType();
    if (!n) {
      if (!dst.isInteger(32) || std::distance(b.begin(),b.end()) != 3) return false;
      auto i = dyn_cast<linalg::IndexOp>(&b.front());
      auto c = dyn_cast<arith::IndexCastOp>(&*std::next(b.begin()));
      if (!i || i.getDim() != 0 || !c || c->getOperand(0) != i.getResult() ||
          row_recovery::yielded(b) != c.getResult()) return false;
      Indices out(total);
      for (int64_t j=0;j<total;++j) out[j]=j%tile;
      ints.try_emplace(v,std::move(out)); return true;
    }
    if (std::distance(b.begin(),b.end()) != 2) return false;
    Operation &s = b.front();
    StringRef name = s.getName().getStringRef();
    if (s.getNumResults()!=1 || s.getNumRegions() ||
        row_recovery::yielded(b)!=s.getResult(0)) return false;
    SmallVector<Value> args;
    for (Value x:s.getOperands()) {
      auto a=dyn_cast<BlockArgument>(x);
      if (!a || a.getOwner()!=&b || a.getArgNumber()>=n) return false;
      args.push_back(g->getOperand(a.getArgNumber()));
    }
    if (isa<IntegerType>(dst)) {
      for (Value x:args) if (!index(x)) return false;
      Indices out(total);
      if (name=="arith.extsi" && args.size()==1 && dst.isInteger(64) &&
          s.getOperand(0).getType().isInteger(32) && row_recovery::defaultAttrs(s)) {
        out=*index(args[0]);
      } else if (auto cmp=dyn_cast<arith::CmpIOp>(&s)) {
        if (args.size()!=2 || !dst.isInteger(1) || !s.getOperand(0).getType().isInteger(64)) return false;
        auto pred=cmp.getPredicate();
        if (pred!=arith::CmpIPredicate::slt && pred!=arith::CmpIPredicate::sge) return false;
        for (int64_t j=0;j<total;++j) {
          auto a=(*index(args[0]))[j], z=(*index(args[1]))[j];
          out[j]=pred==arith::CmpIPredicate::slt ? a<z : a>=z;
        }
      } else {
        if (!dst.isInteger(32) || args.size()!=2 || !integerAttrs(s)) return false;
        for (int64_t j=0;j<total;++j) {
          int64_t a=(*index(args[0]))[j], z=(*index(args[1]))[j], r;
          if (!fit32(a) || !fit32(z)) return false;
          if (name=="arith.addi") r=a+z;
          else if (name=="arith.muli") r=a*z;
          else if (name=="arith.divsi" || name=="arith.remsi") {
            if (!z || (a==std::numeric_limits<int32_t>::min() && z==-1)) return false;
            r=name=="arith.divsi" ? a/z : a%z;
          } else return false;
          if (!fit32(r)) return false;
          out[j]=r;
        }
      }
      ints.try_emplace(v,std::move(out)); return true;
    }
    if (!isa<FloatType>(dst) || !row_recovery::defaultAttrs(s)) return false;
    bool unary=name=="arith.extf" || name=="arith.truncf" || name=="arith.negf" ||
               name=="math.sin" || name=="math.cos" || name=="arith.sitofp";
    bool binary=name=="arith.addf" || name=="arith.mulf";
    bool select=name=="arith.select";
    if ((!unary && !binary && !select) || args.size()!=(unary?1u:binary?2u:3u)) return false;
    for (unsigned i=0;i<args.size();++i) {
      if ((name=="arith.sitofp") || (select && i==0)) {
        if (!index(args[i])) return false;
      } else if (!floats.count(args[i])) return false;
    }
    // Also require every DPS input (even unused ones) to be materializable.
    for (unsigned i=0;i<n;++i)
      if (!index(g->getOperand(i)) && !floats.count(g->getOperand(i))) return false;
    floats.insert(v); order.push_back(g.getOperation()); return true;
  }
  bool preflight() {
    if (!func->getAttrOfType<UnitAttr>("tts.assume_disjoint_args") ||
        !llvm::hasSingleElement(func.getBody()) || func.getFunctionType().getNumResults()) return false;
    entry=&func.getBody().front();
    // Restricted ABI: 3 read-only flat pointers, 2 fully overwritten flat
    // outputs, and one unused scalar launch argument. No name matching.
    if (std::distance(entry->begin(), entry->end()) > 256 || entry->getNumArguments()!=6 || !entry->getArgument(5).getType().isInteger(32) ||
        !entry->getArgument(5).use_empty()) return false;
    for (unsigned i=0;i<5;++i) {
      auto p=dyn_cast<triton::PointerType>(entry->getArgument(i).getType());
      auto dims=dyn_cast_or_null<DenseI64ArrayAttr>(func.getArgAttr(i,"tts.parent_shape"));
      auto strides=dyn_cast_or_null<DenseI64ArrayAttr>(func.getArgAttr(i,"tts.parent_strides"));
      if (!p || !isa<FloatType>(p.getPointeeType()) || !dims || dims.size()!=1 ||
          dims[0]<=0 || dims[0]>262144 || !strides || strides.size()!=1 || strides[0]!=1) return false;
      parents.push_back(RankedTensorType::get({dims[0]},p.getPointeeType()));
    }
    total=parents[3].getDimSize(0);
    auto g=func->getAttrOfType<DenseI64ArrayAttr>("tts.grid");
    if (!g || g.size()!=3 || g[0]<=0 || g[1]!=1 || g[2]!=1 ||
        total%g[0] || parents[4].getDimSize(0)!=total) return false;
    grid=g[0]; tile=total/grid;
    unsigned pids=0;
    for (Operation &op:*entry) {
      if (auto c=dyn_cast<arith::ConstantOp>(&op)) {
        if (auto a=dyn_cast<IntegerAttr>(c.getValue())) {
          if (a.getValue().getBitWidth()>64) return false;
          ints.try_emplace(c.getResult(),Indices(total,a.getInt()));
        } else if (!isa<FloatAttr>(c.getValue())) return false;
      } else if (auto p=dyn_cast<triton::GetProgramIdOp>(&op)) {
        if (++pids!=1 || static_cast<unsigned>(p.getAxis())!=0 || !p.getResult().getType().isInteger(32)) return false;
        Indices out(total); for (int64_t j=0;j<total;++j) out[j]=j/tile;
        ints.try_emplace(p.getResult(),std::move(out));
      } else if (auto m=dyn_cast<arith::MulIOp>(&op)) {
        auto a=index(m->getOperand(0)), b=index(m->getOperand(1));
        if (!a || !b || !m.getResult().getType().isInteger(32) || !integerAttrs(op)) return false;
        Indices out(total);
        for (int64_t j=0;j<total;++j) {
          if (!fit32((*a)[j]) || !fit32((*b)[j])) return false;
          out[j]=(*a)[j]*(*b)[j]; if (!fit32(out[j])) return false;
        }
        ints.try_emplace(m.getResult(),std::move(out));
      } else if (auto c=dyn_cast<arith::IndexCastOp>(&op)) {
        auto a=index(c->getOperand(0));
        if (!a || !c->getOperand(0).getType().isInteger(32) || !c.getResult().getType().isIndex()) return false;
        ints.try_emplace(c.getResult(),*a);
      } else if (auto e=dyn_cast<tensor::EmptyOp>(&op)) {
        if (!tileType(e.getResult()) || e->getNumOperands()) return false;
      } else if (auto f=dyn_cast<linalg::FillOp>(&op)) {
        auto a=index(f->getOperand(0));
        if (f->getNumOperands()!=2 || f->getNumResults()!=1 || !a || !tileType(f->getResult(0)) ||
            !isa<IntegerType>(f->getOperand(0).getType())) return false;
        ints.try_emplace(f->getResult(0),*a);
      } else if (auto gen=dyn_cast<linalg::GenericOp>(&op)) {
        if (!analyzeGeneric(gen)) return false;
      } else if (auto p=dyn_cast<tts::MakeTensorPtrOp>(&op)) {
        auto a=argNumber(p->getOperand(0));
        auto sizes=p.getMixedSizes(), strides=p.getMixedStrides(), off=p.getMixedOffsets(), shape=p.getMixedShape();
        if (!a || sizes.size()!=1 || strides.size()!=1 || off.size()!=1 || shape.size()!=1 ||
            !p.getOrder().empty() || staticInt(sizes[0])!=tile || staticInt(strides[0])!=1) return false;
        auto period=staticInt(shape[0]); auto base=dyn_cast<Value>(off[0]);
        const auto *offset=base?index(base):nullptr;
        if (!period || !offset || *period<0 || (*period && (*period!=parents[*a].getDimSize(0) || tile%*period))) return false;
        Read r{*a,Indices(total),{}};
        for (int64_t j=0;j<total;++j) {
          if ((*offset)[j]!=(j/tile)*tile) return false;
          r.index[j]=*period?j%*period:j;
        }
        pointers.try_emplace(p->getResult(0),std::move(r));
      } else if (auto l=dyn_cast<tts::LoadOp>(&op)) {
        auto p=pointers.find(l->getOperand(0));
        if (l.hasMask() || l.getOther() || p==pointers.end() || !recordRead(l.getResult(),p->second)) return false;
      } else if (auto l=dyn_cast<tts::GatherOp>(&op)) {
        auto a=argNumber(l.getPtr()); auto idx=index(l.getOffset());
        if (!a || !idx || !tileType(l.getOffset()) ||
            !cast<RankedTensorType>(l.getOffset().getType()).getElementType().isInteger(32)) return false;
        Read r{*a,*idx,{}};
        if (Value mask=l.getMask()) {
          auto m=index(mask);
          if (!m || !tileType(mask) || !cast<RankedTensorType>(mask.getType()).getElementType().isInteger(1) || !l.getOther() || !row_recovery::zero(l.getOther())) return false;
          r.mask=*m;
        } else if (l.getOther()) return false;
        if (!recordRead(l.getResult(),std::move(r))) return false;
      } else if (auto s=dyn_cast<tts::StoreOp>(&op)) {
        auto p=pointers.find(s->getOperand(0));
        if (s.hasMask() || p==pointers.end() || !recordWrite(s.getValue(),p->second.arg,p->second.index)) return false;
      } else if (isa<tts::ScatterOp>(&op)) {
        // The restricted unmasked scatter has exactly one base, integer
        // offset tensor and FP value tensor. Do not accept optional masks.
        if (op.getNumOperands()!=3 || op.getNumResults()) return false;
        std::optional<unsigned> a; const Indices *idx=nullptr; Value data;
        for (Value x:op.getOperands()) {
          if (auto k=argNumber(x)) { if(a) return false; a=k; }
          else if (auto k=index(x)) { if(idx || !tileType(x) || !cast<RankedTensorType>(x.getType()).getElementType().isInteger(32)) return false; idx=k; }
          else if (floats.count(x)) { if(data) return false; data=x; }
          else return false;
        }
        if (!a || !idx || !data || !recordWrite(data,*a,*idx)) return false;
      } else if (isa<triton::ReturnOp>(&op)) {
        if (op.getNumOperands() || &op!=entry->getTerminator()) return false;
      } else return false;
    }
    return pids==1 && writes.count(3) && writes.count(4);
  }
  Value constant(OpBuilder &b, Location loc, ArrayRef<int64_t> dims, Type elem, const Indices &data) {
    auto ty=RankedTensorType::get(dims,elem);
    unsigned bits=cast<IntegerType>(elem).getWidth();
    std::vector<llvm::APInt> values; values.reserve(data.size());
    for (int64_t x:data) values.emplace_back(bits,static_cast<uint64_t>(x));
    return arith::ConstantOp::create(b,loc,ty,DenseIntElementsAttr::get(ty,ArrayRef<llvm::APInt>(values))).getResult();
  }
  Value liftValue(OpBuilder &b, Location loc, Value old) {
    if (Value v=lifted.lookup(old)) return v;
    auto t=cast<RankedTensorType>(old.getType());
    Value v=constant(b,loc,{total},t.getElementType(),*index(old));
    lifted.try_emplace(old,v); return v;
  }
  Value emitRead(OpBuilder &b, Location loc, const Read &r, Value input) {
    Type elem=parents[r.arg].getElementType();
    auto wide=RankedTensorType::get({total},elem);
    bool identity=parents[r.arg].getDimSize(0)==total, repeated=r.mask.empty();
    int64_t period=parents[r.arg].getDimSize(0);
    repeated &= total%period==0;
    for (int64_t i=0;i<total;++i) { identity &= r.index[i]==i; repeated &= r.index[i]==i%period; }
    Value result;
    if (identity) result=input;
    else if (repeated) {
      Value init=tensor::EmptyOp::create(b,loc,ArrayRef<int64_t>{total/period,period},elem).getResult();
      Value broad=linalg::BroadcastOp::create(b,loc,input,init,ArrayRef<int64_t>{0})->getResult(0);
      result=tensor::CollapseShapeOp::create(b,loc,wide,broad,SmallVector<ReassociationIndices>{{0,1}}).getResult();
    } else {
      Value coord=constant(b,loc,{total,1},b.getI32Type(),r.index);
      OperationState state(loc,"tensor.gather"); state.addOperands({input,coord});
      state.addTypes(wide); state.addAttribute("gather_dims",b.getDenseI64ArrayAttr({0}));
      result=b.create(state)->getResult(0);
    }
    if (!r.mask.empty()) {
      Value mask=constant(b,loc,{total},b.getI1Type(),r.mask);
      Value zero=arith::ConstantOp::create(b,loc,wide,DenseElementsAttr::get(wide,b.getFloatAttr(elem,0.0))).getResult();
      result=arith::SelectOp::create(b,loc,mask,result,zero).getResult();
    }
    return result;
  }
  bool run() {
    if (!preflight()) return false;
    OpBuilder b(func); Location loc=func.getLoc();
    SmallVector<Type> inputs(parents.begin(),parents.end()); inputs.push_back(b.getI32Type());
    SmallVector<Type> outputs{parents[3],parents[4]};
    auto newFunc=func::FuncOp::create(b,loc,func->getAttrOfType<StringAttr>("sym_name").getValue(),b.getFunctionType(inputs,outputs));
    for (StringRef key:{"sym_visibility","arg_attrs","tts.grid","tts.assume_disjoint_args"})
      if (auto a=func->getAttr(key)) newFunc->setAttr(key,a);
    newFunc->setAttr("tts.output_args",b.getDenseI64ArrayAttr({3,4}));
    newFunc->setAttr("tts.static_fusion_recovered",b.getUnitAttr());
    Block *body=newFunc.addEntryBlock(); b.setInsertionPointToStart(body);
    for (Operation *op:order) {
      Value old=op->getResult(0); auto it=reads.find(old);
      if (it!=reads.end()) {
        lifted[old]=emitRead(b,loc,it->second,body->getArgument(it->second.arg)); continue;
      }
      auto gen=cast<linalg::GenericOp>(op);
      Type elem=cast<RankedTensorType>(old.getType()).getElementType();
      auto ty=RankedTensorType::get({total},elem);
      SmallVector<Value> operands;
      for (unsigned i=0;i<gen.getNumDpsInputs();++i) operands.push_back(liftValue(b,loc,op->getOperand(i)));
      operands.push_back(tensor::EmptyOp::create(b,loc,ArrayRef<int64_t>{total},elem).getResult());
      Operation *copy=b.clone(*op); copy->setOperands(operands); copy->getResult(0).setType(ty);
      lifted[old]=copy->getResult(0);
    }
    SmallVector<Value> results;
    for (unsigned a:{3u,4u}) {
      const Write &w=writes.find(a)->second; Value v=lifted.lookup(w.value);
      if (!w.shape.empty()) {
        auto m=w.shape[0],h=w.shape[1],c=w.shape[2]; Type elem=parents[a].getElementType();
        Value expanded=tensor::ExpandShapeOp::create(b,loc,RankedTensorType::get({m,h,c},elem),v,SmallVector<ReassociationIndices>{{0,1,2}}).getResult();
        Value init=tensor::EmptyOp::create(b,loc,ArrayRef<int64_t>{h,m,c},elem).getResult();
        Value trans=linalg::TransposeOp::create(b,loc,expanded,init,ArrayRef<int64_t>{1,0,2})->getResult(0);
        v=tensor::CollapseShapeOp::create(b,loc,parents[a],trans,SmallVector<ReassociationIndices>{{0,1,2}}).getResult();
      }
      results.push_back(v);
    }
    func::ReturnOp::create(b,loc,results); func.erase(); return true;
  }
};
} // namespace static_fusion

class WholeGridToTensorPass final
    : public PassWrapper<WholeGridToTensorPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WholeGridToTensorPass)

  StringRef getArgument() const final { return "whole-grid-to-tensor"; }
  StringRef getDescription() const final {
    return "Conservatively recover transpose/broadcast from tiled "
           "whole-grid tensor.gather and recover full-cover row reductions";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect,
                    linalg::LinalgDialect, scf::SCFDialect,
                    tensor::TensorDialect>();
  }
  void runOnOperation() override {
    // Only a single top-level kernel is allowed: changing its ABI must not
    // invalidate in-module call sites.
    if (llvm::hasSingleElement(getOperation().getBody()->getOperations())) {
      if (auto f = dyn_cast<triton::FuncOp>(&getOperation().getBody()->front()))
        static_fusion::Analysis(f).run();
    }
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
    SmallVector<scf::ForOp> rowLoops;
    getOperation().walk([&](scf::ForOp loop) { rowLoops.push_back(loop); });
    // Walk innermost first; a successful outer rewrite cannot invalidate a
    // loop still waiting to be processed.
    for (auto loop : rowLoops)
      row_recovery::Analysis(loop).run();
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
