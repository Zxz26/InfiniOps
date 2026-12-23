#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_CONVOLUTION_CONVOLUTION_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_CONVOLUTION_CONVOLUTION_H_

#include <cstdint>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/convolution/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxConvolutionTraits {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr int64_t kBlockM = 64;
  static constexpr int64_t kBlockN = 64;
  static constexpr int64_t kMaxElems = 0;
  static constexpr bool kHasAlignedBias = false;

  static constexpr auto bias_bf16() {
    return ::ninetoothed::metax::nt_metax_conv_bias_bf16;
  }
  static constexpr auto bias_fp16() {
    return ::ninetoothed::metax::nt_metax_conv_bias_fp16;
  }
  static constexpr auto plain_bf16() {
    return ::ninetoothed::metax::nt_metax_conv_plain_bf16;
  }
  static constexpr auto plain_fp16() {
    return ::ninetoothed::metax::nt_metax_conv_plain_fp16;
  }
  static constexpr auto aligned_bias_bf16() { return bias_bf16(); }
  static constexpr auto aligned_bias_fp16() { return bias_fp16(); }
};

}  // namespace detail

template <>
class Operator<Convolution, Device::Type::kMetax, 9>
    : public ninetoothed::ConvolutionDispatch<detail::MetaxConvolutionTraits> {
 public:
  using ConvolutionDispatch::ConvolutionDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_CONVOLUTION_CONVOLUTION_H_
