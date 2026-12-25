#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_SILU_SILU_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_SILU_SILU_H_

#include "metax_kernels.hpp"
#include "ninetoothed/ops/silu/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxSiluBackend {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr int64_t kMinElements = 32768;
  static constexpr auto kKernelBf16 = ::ninetoothed::metax::nt_metax_silu_bf16;
  static constexpr auto kKernelFp16 = ::ninetoothed::metax::nt_metax_silu_fp16;
};

}  // namespace detail

template <>
class Operator<Silu, Device::Type::kMetax, 9>
    : public triton_aot::SiluDispatch<detail::MetaxSiluBackend> {
 public:
  using SiluDispatch::SiluDispatch;
  using SiluDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_SILU_SILU_H_
