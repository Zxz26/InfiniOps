#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_GELU_GELU_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_GELU_GELU_H_

#include <cstdint>

#include "ninetoothed/ops/gelu/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaGeluTraits {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr int64_t kBlock = 2048;
  static constexpr int64_t kMinTotal = 131072;
  static constexpr int64_t kMaxTotal = 2147475456;
  static constexpr ninetoothed::GeluDiv16 kDiv16 =
      ninetoothed::GeluDiv16::kWidth;
  static constexpr bool kSupportTanh = false;

  static constexpr auto none_bf16() {
    return ::ninetoothed::nvidia::nt_nvidia_gelu_none_bf16;
  }
  static constexpr auto none_fp16() {
    return ::ninetoothed::nvidia::nt_nvidia_gelu_none_fp16;
  }
  static constexpr auto tanh_bf16() { return none_bf16(); }
  static constexpr auto tanh_fp16() { return none_fp16(); }
};

}  // namespace detail

template <>
class Operator<Gelu, Device::Type::kNvidia, 9>
    : public ninetoothed::GeluDispatch<detail::NvidiaGeluTraits> {
 public:
  using GeluDispatch::GeluDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_GELU_GELU_H_
