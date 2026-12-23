#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_SILU_AND_MUL_SILU_AND_MUL_H_

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/silu_and_mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonSiluAndMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::hygon::nt_hygon_silu_and_mul_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::hygon::nt_hygon_silu_and_mul_fp16;
};

}  // namespace detail

template <>
class Operator<SiluAndMul, Device::Type::kHygon, 9>
    : public triton_aot::SiluAndMulDispatch<detail::HygonSiluAndMulBackend> {
 public:
  using SiluAndMulDispatch::SiluAndMulDispatch;
  using SiluAndMulDispatch::operator();

  static bool supports(const Tensor input, Tensor out) {
    return SiluAndMulDispatch::supports(input, out) &&
           triton_aot::count(out) / triton_aot::dim(out, -1) >= 32;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
