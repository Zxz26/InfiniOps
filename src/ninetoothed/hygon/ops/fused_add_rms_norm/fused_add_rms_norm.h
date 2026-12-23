#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_ADD_RMS_NORM_H_

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/fused_add_rms_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonFusedAddRmsNormBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::hygon::nt_hygon_fused_add_rms_norm_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::hygon::nt_hygon_fused_add_rms_norm_fp16;
};

}  // namespace detail

template <>
class Operator<FusedAddRmsNorm, Device::Type::kHygon, 9>
    : public triton_aot::FusedAddRmsNormDispatch<
          detail::HygonFusedAddRmsNormBackend> {
 public:
  using FusedAddRmsNormDispatch::FusedAddRmsNormDispatch;
  using FusedAddRmsNormDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_ADD_RMS_NORM_H_
