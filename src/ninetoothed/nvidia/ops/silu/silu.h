#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_SILU_SILU_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_SILU_SILU_H_

#include <cstdint>

#include "ninetoothed/ops/silu/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaSiluBackend {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr int64_t kMinElements = 131072;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::nvidia::nt_nvidia_silu_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::nvidia::nt_nvidia_silu_fp16;
};

}  // namespace detail

template <>
class Operator<Silu, Device::Type::kNvidia, 9>
    : public triton_aot::SiluDispatch<detail::NvidiaSiluBackend> {
 public:
  using SiluDispatch::SiluDispatch;
  using SiluDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_SILU_SILU_H_
