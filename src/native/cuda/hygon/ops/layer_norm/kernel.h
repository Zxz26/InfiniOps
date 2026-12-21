#ifndef INFINI_OPS_HYGON_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_HYGON_LAYER_NORM_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/layer_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kHygon, 0>
    : public CudaLayerNorm<Runtime<Device::Type::kHygon>> {
 public:
  using CudaLayerNorm<Runtime<Device::Type::kHygon>>::CudaLayerNorm;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_LAYER_NORM_KERNEL_H_
