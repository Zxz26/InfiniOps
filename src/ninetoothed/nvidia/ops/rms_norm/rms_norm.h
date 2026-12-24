#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_RMS_NORM_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_RMS_NORM_RMS_NORM_H_

#include <cstdint>

#include "ninetoothed/ops/rms_norm/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaRmsNormBackend {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr int64_t kMinRows = 1;
  static constexpr auto kKernel256Bf16 =
      ::ninetoothed::nvidia::nt_nvidia_rms_norm_256_bf16;
  static constexpr auto kKernel256Fp16 =
      ::ninetoothed::nvidia::nt_nvidia_rms_norm_256_fp16;
  static constexpr auto kKernel8192Bf16 =
      ::ninetoothed::nvidia::nt_nvidia_rms_norm_8192_bf16;
  static constexpr auto kKernel8192Fp16 =
      ::ninetoothed::nvidia::nt_nvidia_rms_norm_8192_fp16;
};

}  // namespace detail

template <>
class Operator<RmsNorm, Device::Type::kNvidia, 9>
    : public triton_aot::RmsNormDispatch<detail::NvidiaRmsNormBackend> {
 public:
  using RmsNormDispatch::RmsNormDispatch;
  using RmsNormDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_RMS_NORM_RMS_NORM_H_
