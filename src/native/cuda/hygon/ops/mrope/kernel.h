#ifndef INFINI_OPS_HYGON_MROPE_KERNEL_H_
#define INFINI_OPS_HYGON_MROPE_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/mrope/kernel.h"

namespace infini::ops {

template <>
class Operator<Mrope, Device::Type::kHygon>
    : public CudaMrope<Runtime<Device::Type::kHygon>> {
 public:
  using CudaMrope<Runtime<Device::Type::kHygon>>::CudaMrope;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_MROPE_KERNEL_H_
