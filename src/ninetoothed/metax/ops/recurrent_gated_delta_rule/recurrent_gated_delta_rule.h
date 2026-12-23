#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_RECURRENT_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_RECURRENT_GATED_DELTA_RULE_H_

#include "metax_kernels.hpp"
#include "ninetoothed/ops/recurrent_gated_delta_rule/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxRecurrentGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::metax::nt_metax_recurrent_gdr_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::metax::nt_metax_recurrent_gdr_fp16;
};

}  // namespace detail

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kMetax, 9>
    : public ninetoothed::RecurrentGatedDeltaRuleDispatch<
          detail::MetaxRecurrentGatedDeltaRuleBackend> {
 public:
  using RecurrentGatedDeltaRuleDispatch::RecurrentGatedDeltaRuleDispatch;
  using RecurrentGatedDeltaRuleDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_RECURRENT_GATED_DELTA_RULE_H_
