#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_GATED_DELTA_NET_GATING_H_

#include "moore_kernels.hpp"
#include "ninetoothed/ops/fused_gated_delta_net_gating/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreFusedGatedDeltaNetGatingBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::moore::nt_moore_gdn_gating_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::moore::nt_moore_gdn_gating_fp16;
};

}  // namespace detail

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kMoore, 9>
    : public triton_aot::FusedGatedDeltaNetGatingDispatch<
          detail::MooreFusedGatedDeltaNetGatingBackend> {
 public:
  using FusedGatedDeltaNetGatingDispatch::FusedGatedDeltaNetGatingDispatch;
  using FusedGatedDeltaNetGatingDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_GATED_DELTA_NET_GATING_H_
