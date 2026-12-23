#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_SILU_AND_MUL_SILU_AND_MUL_H_

#include <cstdint>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/silu_and_mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxSiluAndMulTraits {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr ninetoothed::SiluAndMulMode kMode =
      ninetoothed::SiluAndMulMode::kTile2D;
  static constexpr int64_t kBlock = 2048;
  static constexpr int64_t kMinHalfWidth = 2048;
  static constexpr int64_t kMinRows = 1;
  static constexpr bool kAllowRow16Wide = false;
  static constexpr int64_t kMaxInputElems = 0;

  static constexpr auto bf16() {
    return ::ninetoothed::metax::nt_metax_silu_and_mul_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::metax::nt_metax_silu_and_mul_fp16;
  }
};

}  // namespace detail

template <>
class Operator<SiluAndMul, Device::Type::kMetax, 9>
    : public ninetoothed::SiluAndMulDispatch<detail::MetaxSiluAndMulTraits> {
 public:
  using SiluAndMulDispatch::SiluAndMulDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
