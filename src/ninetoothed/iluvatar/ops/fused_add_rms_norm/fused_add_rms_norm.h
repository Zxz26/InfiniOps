#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_ADD_RMS_NORM_H_

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/fused_add_rms_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFusedAddRmsNormBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_fused_add_rms_norm_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_fused_add_rms_norm_fp16;
};

}  // namespace detail

template <>
class Operator<FusedAddRmsNorm, Device::Type::kIluvatar, 9>
    : public triton_aot::FusedAddRmsNormDispatch<
          detail::IluvatarFusedAddRmsNormBackend> {
 public:
  using FusedAddRmsNormDispatch::FusedAddRmsNormDispatch;
  using FusedAddRmsNormDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_ADD_RMS_NORM_H_
