#ifndef INFINI_OPS_HYGON_CHUNK_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_HYGON_CHUNK_GATED_DELTA_RULE_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/chunk_gated_delta_rule/kernel.h"

namespace infini::ops {

template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kHygon>
    : public CudaChunkGatedDeltaRule<Runtime<Device::Type::kHygon>> {
 public:
  using CudaChunkGatedDeltaRule<
      Runtime<Device::Type::kHygon>>::CudaChunkGatedDeltaRule;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_CHUNK_GATED_DELTA_RULE_KERNEL_H_
