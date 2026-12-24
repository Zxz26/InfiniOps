#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_MUL_MUL_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_MUL_MUL_H_

#include <cstdint>

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr int64_t kMinElements = 131072;
  static constexpr auto kKernelBf16 = ::ninetoothed::hygon::nt_hygon_mul_bf16;
  static constexpr auto kKernelFp16 = ::ninetoothed::hygon::nt_hygon_mul_fp16;
};

}  // namespace detail

template <>
class Operator<Mul, Device::Type::kHygon, 9>
    : public triton_aot::MulDispatch<detail::HygonMulBackend> {
 public:
  using MulDispatch::MulDispatch;
  using MulDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_MUL_MUL_H_
