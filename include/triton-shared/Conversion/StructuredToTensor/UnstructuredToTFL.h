
#ifndef TRITON_SHARED_UNSTRUCTUREDTOTFL_H
#define TRITON_SHARED_UNSTRUCTUREDTOTFL_H
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>
namespace mlir { namespace triton {
std::unique_ptr<OperationPass<ModuleOp>>
createUnstructuredToTFLPass();
void registerUnstructuredToTFLPass();
} }
#endif
