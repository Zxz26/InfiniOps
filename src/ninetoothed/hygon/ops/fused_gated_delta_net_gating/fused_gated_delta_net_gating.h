#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_GATED_DELTA_NET_GATING_H_

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/fused_gated_delta_net_gating/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonFusedGatedDeltaNetGatingBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::hygon::nt_hygon_gdn_gating_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::hygon::nt_hygon_gdn_gating_fp16;
};

}  // namespace detail

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kHygon, 9>
    : public triton_aot::FusedGatedDeltaNetGatingDispatch<
          detail::HygonFusedGatedDeltaNetGatingBackend> {
 public:
  using FusedGatedDeltaNetGatingDispatch::FusedGatedDeltaNetGatingDispatch;
  using FusedGatedDeltaNetGatingDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_GATED_DELTA_NET_GATING_H_
