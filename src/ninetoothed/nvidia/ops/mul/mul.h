#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_MUL_MUL_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_MUL_MUL_H_

#include <cstdint>

#include "ninetoothed/ops/mul/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr int64_t kMinElements = 131072;
  static constexpr auto kKernelBf16 = ::ninetoothed::nvidia::nt_nvidia_mul_bf16;
  static constexpr auto kKernelFp16 = ::ninetoothed::nvidia::nt_nvidia_mul_fp16;
};

}  // namespace detail

template <>
class Operator<Mul, Device::Type::kNvidia, 9>
    : public triton_aot::MulDispatch<detail::NvidiaMulBackend> {
 public:
  using MulDispatch::MulDispatch;
  using MulDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_MUL_MUL_H_
