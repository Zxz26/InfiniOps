#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_SILU_AND_MUL_SILU_AND_MUL_H_

#include <cstdint>

#include "ninetoothed/ops/silu_and_mul/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaSiluAndMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr int64_t kMinRows = 16;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::nvidia::nt_nvidia_silu_and_mul_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::nvidia::nt_nvidia_silu_and_mul_fp16;
};

}  // namespace detail

template <>
class Operator<SiluAndMul, Device::Type::kNvidia, 9>
    : public triton_aot::SiluAndMulDispatch<detail::NvidiaSiluAndMulBackend> {
 public:
  using SiluAndMulDispatch::SiluAndMulDispatch;
  using SiluAndMulDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
