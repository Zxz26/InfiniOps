#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_GATED_DELTA_NET_GATING_H_

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/fused_gated_delta_net_gating/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFusedGatedDeltaNetGatingBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_gdn_gating_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_gdn_gating_fp16;
};

}  // namespace detail

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kIluvatar, 9>
    : public triton_aot::FusedGatedDeltaNetGatingDispatch<
          detail::IluvatarFusedGatedDeltaNetGatingBackend> {
 public:
  using FusedGatedDeltaNetGatingDispatch::FusedGatedDeltaNetGatingDispatch;
  using FusedGatedDeltaNetGatingDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_GATED_DELTA_NET_GATING_H_
