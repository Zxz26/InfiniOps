#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_RMS_NORM_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_RMS_NORM_RMS_NORM_H_

#include "moore_kernels.hpp"
#include "ninetoothed/ops/rms_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreRmsNormBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kKernel256Bf16 =
      ::ninetoothed::moore::nt_moore_rms_norm_256_bf16;
  static constexpr auto kKernel256Fp16 =
      ::ninetoothed::moore::nt_moore_rms_norm_256_fp16;
  static constexpr auto kKernel8192Bf16 =
      ::ninetoothed::moore::nt_moore_rms_norm_8192_bf16;
  static constexpr auto kKernel8192Fp16 =
      ::ninetoothed::moore::nt_moore_rms_norm_8192_fp16;
};

}  // namespace detail

template <>
class Operator<RmsNorm, Device::Type::kMoore, 9>
    : public triton_aot::RmsNormDispatch<detail::MooreRmsNormBackend> {
 public:
  using RmsNormDispatch::RmsNormDispatch;
  using RmsNormDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_RMS_NORM_RMS_NORM_H_
