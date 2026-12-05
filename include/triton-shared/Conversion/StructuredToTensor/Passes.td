//===----------------------------------------------------------------------===//
//
// Copyright (c) Meta Platforms, Inc. and affiliates, Microsoft Corporation.
// Licensed under the MIT license.
//
//===----------------------------------------------------------------------===//

include "mlir/Pass/PassBase.td"

def StructuredToTensor : Pass<"structured-to-tensor", "mlir::ModuleOp"> {
  let summary = "Convert structured Triton memory accesses to tensor semantics";
  let constructor = "triton::createStructuredToTensorPass()";

  let dependentDialects = [
    "arith::ArithDialect",
    "scf::SCFDialect",
    "tensor::TensorDialect"
  ];
}