
#ifndef UNSTRUCTURED_TO_TENSOR_GENERATE_H
#define UNSTRUCTURED_TO_TENSOR_GENERATE_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
namespace triton {
std::unique_ptr<OperationPass<ModuleOp>>
createUnstructuredToTensorGeneratePass();
void registerUnstructuredToTensorGeneratePass();
}
}
#endif
