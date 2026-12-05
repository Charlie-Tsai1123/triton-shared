// Experimental whole-grid tensor recovery (conservative gather subset).
#pragma once

#include <memory>

namespace mlir {
class Pass;
namespace triton {
std::unique_ptr<Pass> createWholeGridToTensorPass();
void registerWholeGridToTensorPass();
} // namespace triton
} // namespace mlir
