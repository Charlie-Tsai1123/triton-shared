add_triton_library(StructuredToTensor
  StructuredToTensorPass.cpp
  ArgToTensorPass.cpp
  UnstructuredToTensorPass.cpp
  UnstructuredToTensorGeneratePass.cpp
  UnstructuredToTFLPass.cpp
  WholeGridToTensorPass.cpp

  DEPENDS
  StructuredToTensorConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRPass
  MLIRSCFDialect
  MLIRSupport
  MLIRTensorDialect
  MLIRTransforms
  TritonIR
  TritonStructuredIR
)