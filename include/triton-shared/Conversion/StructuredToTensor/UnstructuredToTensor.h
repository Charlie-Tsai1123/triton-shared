//===----------------------------------------------------------------------===//
// Experimental read-only gather lowering. Further scatter / alias support
// will extend this pass without changing the public API.
//===----------------------------------------------------------------------===//
#ifndef TRITON_SHARED_CONVERSION_UNSTRUCTUREDTOTENSOR_H
#define TRITON_SHARED_CONVERSION_UNSTRUCTUREDTOTENSOR_H
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>
namespace mlir { namespace triton {
std::unique_ptr<OperationPass<ModuleOp>> createUnstructuredToTensorPass();
void registerUnstructuredToTensorPass();
} }
#endif
