#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_RECURRENT_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_RECURRENT_GATED_DELTA_RULE_H_

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/recurrent_gated_delta_rule/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonRecurrentGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::hygon::nt_hygon_recurrent_gdr_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::hygon::nt_hygon_recurrent_gdr_fp16;
};

}  // namespace detail

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kHygon, 9>
    : public triton_aot::RecurrentGatedDeltaRuleDispatch<
          detail::HygonRecurrentGatedDeltaRuleBackend> {
 public:
  using RecurrentGatedDeltaRuleDispatch::RecurrentGatedDeltaRuleDispatch;
  using RecurrentGatedDeltaRuleDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_RECURRENT_GATED_DELTA_RULE_H_
