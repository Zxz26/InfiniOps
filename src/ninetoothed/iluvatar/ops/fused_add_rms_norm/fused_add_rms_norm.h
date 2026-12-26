#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_ADD_RMS_NORM_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_ADD_RMS_NORM_FUSED_ADD_RMS_NORM_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/fused_add_rms_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFusedAddRmsNormTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr std::size_t kMinNdim = 1;
  static constexpr bool kCheckNonNegativeEps = true;

  static constexpr auto bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_fused_add_rms_norm_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_fused_add_rms_norm_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FusedAddRmsNorm, Device::Type::kIluvatar, 9>
    : public ninetoothed::FusedAddRmsNormDispatch<
          detail::IluvatarFusedAddRmsNormTraits> {
 public:
  using FusedAddRmsNormDispatch::FusedAddRmsNormDispatch;

  static bool supports(Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, float epsilon) {
    if (!FusedAddRmsNormDispatch::supports(input, residual, weight, epsilon)) {
      return false;
    }
    const int64_t width = ninetoothed::dim(input, -1);
    return ninetoothed::count(input) / width >= 256;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_ADD_RMS_NORM_FUSED_ADD_RMS_NORM_H_
