//===----------------------------------------------------------------------===//
// Independent ABI finalization pass for the StructuredToTensor pipeline.
//===----------------------------------------------------------------------===//
#ifndef TRITON_SHARED_CONVERSION_ARGTOTENSOR_H
#define TRITON_SHARED_CONVERSION_ARGTOTENSOR_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <memory>

namespace mlir {
namespace triton {
std::unique_ptr<OperationPass<ModuleOp>> createArgToTensorPass();
void registerArgToTensorPass();
} // namespace triton
} // namespace mlir

#endif
