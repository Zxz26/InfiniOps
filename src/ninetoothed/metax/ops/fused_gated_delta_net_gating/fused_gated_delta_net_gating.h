#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_FUSED_GATED_DELTA_NET_GATING_H_

#include "metax_kernels.hpp"
#include "ninetoothed/ops/fused_gated_delta_net_gating/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxFusedGatedDeltaNetGatingBackend {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::metax::nt_metax_gdn_gating_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::metax::nt_metax_gdn_gating_fp16;
};

}  // namespace detail

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kMetax, 9>
    : public ninetoothed::FusedGatedDeltaNetGatingDispatch<
          detail::MetaxFusedGatedDeltaNetGatingBackend> {
 public:
  using FusedGatedDeltaNetGatingDispatch::FusedGatedDeltaNetGatingDispatch;
  using FusedGatedDeltaNetGatingDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_FUSED_GATED_DELTA_NET_GATING_H_
