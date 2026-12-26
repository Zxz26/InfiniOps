#ifndef INFINI_OPS_ASCEND_RECURRENT_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_ASCEND_RECURRENT_GATED_DELTA_RULE_KERNEL_H_

#include <optional>

#include "acl/acl.h"
#include "base/recurrent_gated_delta_rule.h"
#include "native/ascend/gdn_common_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kAscend>
    : public RecurrentGatedDeltaRule {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_state, bool use_qk_l2norm)
      : RecurrentGatedDeltaRule(q, k, v, g, beta, initial_state,
                                initial_state_indices, final_state_indices, out,
                                final_state, use_qk_l2norm) {}

  bool capture_safe() const override { return false; }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state,
                  bool use_qk_l2norm) const override {
    CheckInvocation({q, k, v, g, beta, initial_state, initial_state_indices,
                     final_state_indices, out, final_state},
                    use_qk_l2norm);
    auto stream = static_cast<aclrtStream>(stream_);
    ascend::RunGatedDeltaRuleAclnn(
        q, k, v, g, beta, initial_state, std::nullopt, initial_state_indices,
        final_state_indices, out, final_state, use_qk_l2norm, stream);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_RECURRENT_GATED_DELTA_RULE_KERNEL_H_
