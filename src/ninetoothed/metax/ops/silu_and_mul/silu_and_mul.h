#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_SILU_AND_MUL_SILU_AND_MUL_H_

#include "metax_kernels.hpp"
#include "ninetoothed/ops/silu_and_mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxSiluAndMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr int64_t kMinRows = 32;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::metax::nt_metax_silu_and_mul_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::metax::nt_metax_silu_and_mul_fp16;
};

}  // namespace detail

template <>
class Operator<SiluAndMul, Device::Type::kMetax, 9>
    : public triton_aot::SiluAndMulDispatch<detail::MetaxSiluAndMulBackend> {
 public:
  using SiluAndMulDispatch::SiluAndMulDispatch;
  using SiluAndMulDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
