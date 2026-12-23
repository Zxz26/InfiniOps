#ifndef INFINI_OPS_HYGON_FILL_KERNEL_H_
#define INFINI_OPS_HYGON_FILL_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/fill/kernel.h"

namespace infini::ops {

template <>
class Operator<Fill, Device::Type::kHygon>
    : public CudaFill<Runtime<Device::Type::kHygon>> {
 public:
  using CudaFill<Runtime<Device::Type::kHygon>>::CudaFill;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_FILL_KERNEL_H_
