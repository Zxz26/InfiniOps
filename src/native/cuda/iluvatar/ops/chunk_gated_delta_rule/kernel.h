#ifndef INFINI_OPS_ILUVATAR_CHUNK_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_ILUVATAR_CHUNK_GATED_DELTA_RULE_KERNEL_H_

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/chunk_gated_delta_rule/kernel.h"

namespace infini::ops {

template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kIluvatar>
    : public CudaChunkGatedDeltaRule<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaChunkGatedDeltaRule<
      Runtime<Device::Type::kIluvatar>>::CudaChunkGatedDeltaRule;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_CHUNK_GATED_DELTA_RULE_KERNEL_H_
