#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_SILU_SILU_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_SILU_SILU_H_

#include <cstdint>

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/silu/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonSiluBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr int64_t kMinElements = 131072;
  static constexpr auto kKernelBf16 = ::ninetoothed::hygon::nt_hygon_silu_bf16;
  static constexpr auto kKernelFp16 = ::ninetoothed::hygon::nt_hygon_silu_fp16;
};

}  // namespace detail

template <>
class Operator<Silu, Device::Type::kHygon, 9>
    : public triton_aot::SiluDispatch<detail::HygonSiluBackend> {
 public:
  using SiluDispatch::SiluDispatch;
  using SiluDispatch::operator();
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_SILU_SILU_H_
