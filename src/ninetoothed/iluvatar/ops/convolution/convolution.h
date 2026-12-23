#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_CONVOLUTION_CONVOLUTION_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_CONVOLUTION_CONVOLUTION_H_

#include <cstdint>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/convolution/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarConvolutionTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr int64_t kBlockM = 64;
  static constexpr int64_t kBlockN = 64;
  static constexpr int64_t kMaxElems = 0;
  static constexpr bool kHasAlignedBias = true;

  static constexpr auto bias_bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_conv_bf16;
  }
  static constexpr auto bias_fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_conv_fp16;
  }
  static constexpr auto plain_bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_conv_plain_bf16;
  }
  static constexpr auto plain_fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_conv_plain_fp16;
  }
  static constexpr auto aligned_bias_bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_conv_aligned_bf16;
  }
  static constexpr auto aligned_bias_fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_conv_aligned_fp16;
  }
};

}  // namespace detail

template <>
class Operator<Convolution, Device::Type::kIluvatar, 9>
    : public ninetoothed::ConvolutionDispatch<
          detail::IluvatarConvolutionTraits> {
 public:
  using ConvolutionDispatch::ConvolutionDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_CONVOLUTION_CONVOLUTION_H_
