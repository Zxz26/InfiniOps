#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_FUSED_ADD_RMS_NORM_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_FUSED_ADD_RMS_NORM_FUSED_ADD_RMS_NORM_H_

#include <cstddef>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/fused_add_rms_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxFusedAddRmsNormTraits {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr std::size_t kMinNdim = 1;
  static constexpr bool kCheckNonNegativeEps = false;

  static constexpr auto bf16() {
    return ::ninetoothed::metax::nt_metax_fused_add_rms_norm_bf16;
  }
  static constexpr auto fp16() {
    return ::ninetoothed::metax::nt_metax_fused_add_rms_norm_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FusedAddRmsNorm, Device::Type::kMetax, 9>
    : public ninetoothed::FusedAddRmsNormDispatch<
          detail::MetaxFusedAddRmsNormTraits> {
 public:
  using FusedAddRmsNormDispatch::FusedAddRmsNormDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_FUSED_ADD_RMS_NORM_FUSED_ADD_RMS_NORM_H_
