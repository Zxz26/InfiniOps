#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_MUL_MUL_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_MUL_MUL_H_

#include "metax_kernels.hpp"
#include "ninetoothed/ops/mul/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxMulBackend {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr int64_t kMinElements = 32768;
  static constexpr auto kKernelBf16 = ::ninetoothed::metax::nt_metax_mul_bf16;
  static constexpr auto kKernelFp16 = ::ninetoothed::metax::nt_metax_mul_fp16;
};

}  // namespace detail

template <>
class Operator<Mul, Device::Type::kMetax, 9>
    : public triton_aot::MulDispatch<detail::MetaxMulBackend> {
 public:
  using MulDispatch::MulDispatch;
  using MulDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_MUL_MUL_H_
