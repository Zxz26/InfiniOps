#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_ADD_RMS_NORM_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_ADD_RMS_NORM_FUSED_ADD_RMS_NORM_H_

#include <cstddef>

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/fused_add_rms_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonFusedAddRmsNormTraits {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr std::size_t kMinNdim = 2;
  static constexpr bool kCheckNonNegativeEps = true;

  static constexpr auto bf16() {
    return ::ninetoothed::hygon::nt_hygon_fused_add_rms_norm_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::hygon::nt_hygon_fused_add_rms_norm_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FusedAddRmsNorm, Device::Type::kHygon, 9>
    : public ninetoothed::FusedAddRmsNormDispatch<
          detail::HygonFusedAddRmsNormTraits> {
 public:
  using FusedAddRmsNormDispatch::FusedAddRmsNormDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_ADD_RMS_NORM_FUSED_ADD_RMS_NORM_H_
