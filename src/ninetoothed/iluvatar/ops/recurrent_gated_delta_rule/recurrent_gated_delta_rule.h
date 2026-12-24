#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RECURRENT_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RECURRENT_GATED_DELTA_RULE_H_

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/recurrent_gated_delta_rule/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarRecurrentGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_recurrent_gdr_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_recurrent_gdr_fp16;
};

}  // namespace detail

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kIluvatar, 9>
    : public triton_aot::RecurrentGatedDeltaRuleDispatch<
          detail::IluvatarRecurrentGatedDeltaRuleBackend> {
 public:
  using RecurrentGatedDeltaRuleDispatch::RecurrentGatedDeltaRuleDispatch;
  using RecurrentGatedDeltaRuleDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RECURRENT_GATED_DELTA_RULE_H_
