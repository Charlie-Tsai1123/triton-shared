//===----------------------------------------------------------------------===//
//
// Copyright (c) Meta Platforms, Inc. and affiliates, Microsoft Corporation.
// Licensed under the MIT license.
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_CONVERSION_STRUCTURED_TO_TENSOR_STRUCTURED_TO_TENSOR_H
#define TRITON_CONVERSION_STRUCTURED_TO_TENSOR_STRUCTURED_TO_TENSOR_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace triton {

std::unique_ptr<OperationPass<ModuleOp>> createStructuredToTensorPass();

} // namespace triton
} // namespace mlir

#endif