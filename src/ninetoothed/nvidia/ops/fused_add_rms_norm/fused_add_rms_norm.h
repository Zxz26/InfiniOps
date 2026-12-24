#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_FUSED_ADD_RMS_NORM_H_

#include <cstdint>

#include "ninetoothed/ops/fused_add_rms_norm/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaFusedAddRmsNormBackend {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr int64_t kMinRows = 1;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::nvidia::nt_nvidia_fused_add_rms_norm_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::nvidia::nt_nvidia_fused_add_rms_norm_fp16;
};

}  // namespace detail

template <>
class Operator<FusedAddRmsNorm, Device::Type::kNvidia, 9>
    : public triton_aot::FusedAddRmsNormDispatch<
          detail::NvidiaFusedAddRmsNormBackend> {
 public:
  using FusedAddRmsNormDispatch::FusedAddRmsNormDispatch;
  using FusedAddRmsNormDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_FUSED_ADD_RMS_NORM_H_
