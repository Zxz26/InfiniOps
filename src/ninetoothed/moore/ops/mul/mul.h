#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_MUL_MUL_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_MUL_MUL_H_

#include <cstddef>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  static constexpr std::size_t kMinElements = 524288;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kKernelBf16 = ::ninetoothed::moore::nt_moore_mul_bf16;
  static constexpr auto kKernelFp16 = ::ninetoothed::moore::nt_moore_mul_fp16;
};

}  // namespace detail

template <>
class Operator<Mul, Device::Type::kMoore, 9>
    : public triton_aot::MulDispatch<detail::MooreMulBackend> {
 public:
  using MulDispatch::MulDispatch;
  using MulDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_MUL_MUL_H_
