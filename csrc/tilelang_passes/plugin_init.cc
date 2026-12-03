#include "algebra/f2_matrix.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/transform.h>

namespace laypipe {
namespace tilelang_passes {

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("laypipe.tilelang.plugin_version", []() {
    // Verify linkage against both laypipe_core and TVM IR/transform ABI.
    volatile int touch_rank = algebra::F2Matrix::RankU64({1ULL, 2ULL});
    (void)touch_rank;
    return tvm::ffi::String("0.1.0");
  });
}

}  // namespace tilelang_passes
}  // namespace laypipe
