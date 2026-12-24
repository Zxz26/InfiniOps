#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_RECURRENT_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_RECURRENT_GATED_DELTA_RULE_H_

#include "moore_kernels.hpp"
#include "ninetoothed/ops/recurrent_gated_delta_rule/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreRecurrentGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::moore::nt_moore_recurrent_gdr_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::moore::nt_moore_recurrent_gdr_fp16;
};

}  // namespace detail

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kMoore, 9>
    : public triton_aot::RecurrentGatedDeltaRuleDispatch<
          detail::MooreRecurrentGatedDeltaRuleBackend> {
 public:
  using RecurrentGatedDeltaRuleDispatch::RecurrentGatedDeltaRuleDispatch;
  using RecurrentGatedDeltaRuleDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_RECURRENT_GATED_DELTA_RULE_H_
