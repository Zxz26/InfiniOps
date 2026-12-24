#ifndef INFINI_OPS_ILUVATAR_RECURRENT_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_ILUVATAR_RECURRENT_GATED_DELTA_RULE_KERNEL_H_

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/recurrent_gated_delta_rule/kernel.h"

namespace infini::ops {

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kIluvatar>
    : public CudaRecurrentGatedDeltaRule<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaRecurrentGatedDeltaRule<
      Runtime<Device::Type::kIluvatar>>::CudaRecurrentGatedDeltaRule;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_RECURRENT_GATED_DELTA_RULE_KERNEL_H_
