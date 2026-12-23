#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_GELU_GELU_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_GELU_GELU_H_

#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/gelu/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreGeluTraits {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr int64_t kBlock = 2048;
  static constexpr int64_t kMinTotal = 524288;
  static constexpr int64_t kMaxTotal = 2147475456;
  static constexpr ninetoothed::GeluDiv16 kDiv16 =
      ninetoothed::GeluDiv16::kTotal;
  static constexpr bool kSupportTanh = false;

  static constexpr auto none_bf16() {
    return ::ninetoothed::moore::nt_moore_gelu_none_bf16;
  }
  static constexpr auto none_fp16() {
    return ::ninetoothed::moore::nt_moore_gelu_none_fp16;
  }
  static constexpr auto tanh_bf16() { return none_bf16(); }
  static constexpr auto tanh_fp16() { return none_fp16(); }
};

}  // namespace detail

template <>
class Operator<Gelu, Device::Type::kMoore, 9>
    : public ninetoothed::GeluDispatch<detail::MooreGeluTraits> {
 public:
  using GeluDispatch::GeluDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_GELU_GELU_H_
