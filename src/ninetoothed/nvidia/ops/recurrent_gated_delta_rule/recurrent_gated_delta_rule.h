#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_RECURRENT_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_RECURRENT_GATED_DELTA_RULE_H_

#include "ninetoothed/ops/recurrent_gated_delta_rule/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaRecurrentGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::nvidia::nt_nvidia_recurrent_gdr_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::nvidia::nt_nvidia_recurrent_gdr_fp16;
};

}  // namespace detail

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kNvidia, 9>
    : public triton_aot::RecurrentGatedDeltaRuleDispatch<
          detail::NvidiaRecurrentGatedDeltaRuleBackend> {
 public:
  using RecurrentGatedDeltaRuleDispatch::RecurrentGatedDeltaRuleDispatch;
  using RecurrentGatedDeltaRuleDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_RECURRENT_GATED_DELTA_RULE_H_
