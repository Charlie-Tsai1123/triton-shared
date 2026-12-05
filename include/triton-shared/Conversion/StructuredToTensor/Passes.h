//===----------------------------------------------------------------------===//
//
// Copyright (c) Meta Platforms, Inc. and affiliates, Microsoft Corporation.
// Licensed under the MIT license.
//
//===----------------------------------------------------------------------===//

#ifndef STRUCTURED_TO_TENSOR_CONVERSION_PASSES_H
#define STRUCTURED_TO_TENSOR_CONVERSION_PASSES_H

#include "triton-shared/Conversion/StructuredToTensor/StructuredToTensor.h"

namespace mlir {
namespace triton {

#define GEN_PASS_REGISTRATION
#include "triton-shared/Conversion/StructuredToTensor/Passes.h.inc"

} // namespace triton
} // namespace mlir

#endif