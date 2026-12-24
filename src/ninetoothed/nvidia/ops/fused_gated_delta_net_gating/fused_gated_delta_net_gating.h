#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_FUSED_GATED_DELTA_NET_GATING_H_

#include "ninetoothed/ops/fused_gated_delta_net_gating/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaFusedGatedDeltaNetGatingBackend {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::nvidia::nt_nvidia_gdn_gating_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::nvidia::nt_nvidia_gdn_gating_fp16;
};

}  // namespace detail

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kNvidia, 9>
    : public triton_aot::FusedGatedDeltaNetGatingDispatch<
          detail::NvidiaFusedGatedDeltaNetGatingBackend> {
 public:
  using FusedGatedDeltaNetGatingDispatch::FusedGatedDeltaNetGatingDispatch;
  using FusedGatedDeltaNetGatingDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_FUSED_GATED_DELTA_NET_GATING_H_
