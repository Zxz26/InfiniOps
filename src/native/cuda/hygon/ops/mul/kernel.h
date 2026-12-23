#ifndef INFINI_OPS_HYGON_MUL_KERNEL_H_
#define INFINI_OPS_HYGON_MUL_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/mul/kernel.h"

namespace infini::ops {

template <>
class Operator<Mul, Device::Type::kHygon>
    : public CudaMul<Runtime<Device::Type::kHygon>> {
 public:
  using CudaMul<Runtime<Device::Type::kHygon>>::CudaMul;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_MUL_KERNEL_H_
