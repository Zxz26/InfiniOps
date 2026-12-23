#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_CONVOLUTION_CONVOLUTION_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_CONVOLUTION_CONVOLUTION_H_

#include <cstdint>

#include "ninetoothed/ops/convolution/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaConvolutionTraits {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr int64_t kBlockM = 128;
  static constexpr int64_t kBlockN = 64;
  static constexpr int64_t kMaxElems = 2147475456;
  static constexpr bool kHasAlignedBias = false;

  static constexpr auto bias_bf16() {
    return ::ninetoothed::nvidia::nt_nvidia_conv_bias_bf16;
  }
  static constexpr auto bias_fp16() {
    return ::ninetoothed::nvidia::nt_nvidia_conv_bias_fp16;
  }
  static constexpr auto plain_bf16() {
    return ::ninetoothed::nvidia::nt_nvidia_conv_plain_bf16;
  }
  static constexpr auto plain_fp16() {
    return ::ninetoothed::nvidia::nt_nvidia_conv_plain_fp16;
  }
  static constexpr auto aligned_bias_bf16() { return bias_bf16(); }
  static constexpr auto aligned_bias_fp16() { return bias_fp16(); }
};

}  // namespace detail

template <>
class Operator<Convolution, Device::Type::kNvidia, 9>
    : public ninetoothed::ConvolutionDispatch<detail::NvidiaConvolutionTraits> {
 public:
  using ConvolutionDispatch::ConvolutionDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_CONVOLUTION_CONVOLUTION_H_
