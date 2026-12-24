#ifndef INFINI_OPS_MOORE_ARGMAX_KERNEL_H_
#define INFINI_OPS_MOORE_ARGMAX_KERNEL_H_

// clang-format off
#include "native/cuda/moore/polyfills.cuh"
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/argmax/kernel.h"

namespace infini::ops {

template <>
class Operator<Argmax, Device::Type::kMoore>
    : public CudaArgmax<Runtime<Device::Type::kMoore>> {
 public:
  using CudaArgmax<Runtime<Device::Type::kMoore>>::CudaArgmax;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MOORE_ARGMAX_KERNEL_H_
