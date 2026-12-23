#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_SILU_AND_MUL_SILU_AND_MUL_H_

#include <cstdint>

#include "ninetoothed/ops/silu_and_mul/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaSiluAndMulTraits {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr ninetoothed::SiluAndMulMode kMode =
      ninetoothed::SiluAndMulMode::kPtr2D;
  static constexpr int64_t kBlock = 2048;
  static constexpr int64_t kMinHalfWidth = 1024;
  static constexpr int64_t kMinRows = 32;
  static constexpr bool kAllowRow16Wide = true;
  static constexpr int64_t kMaxInputElems = 2147475456;

  static constexpr auto bf16() {
    return ::ninetoothed::nvidia::nt_nvidia_silu_and_mul_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::nvidia::nt_nvidia_silu_and_mul_fp16;
  }
};

}  // namespace detail

template <>
class Operator<SiluAndMul, Device::Type::kNvidia, 9>
    : public ninetoothed::SiluAndMulDispatch<detail::NvidiaSiluAndMulTraits> {
 public:
  using SiluAndMulDispatch::SiluAndMulDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
