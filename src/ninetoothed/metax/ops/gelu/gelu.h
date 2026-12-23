#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_GELU_GELU_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_GELU_GELU_H_

#include <cstdint>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/gelu/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxGeluTraits {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr int64_t kBlock = 2048;
  static constexpr int64_t kMinTotal = 16384;
  static constexpr int64_t kMaxTotal = 2147475456;
  static constexpr ninetoothed::GeluDiv16 kDiv16 =
      ninetoothed::GeluDiv16::kWidth;
  static constexpr bool kSupportTanh = true;

  static constexpr auto none_bf16() {
    return ::ninetoothed::metax::nt_metax_gelu_none_bf16;
  }
  static constexpr auto none_fp16() {
    return ::ninetoothed::metax::nt_metax_gelu_none_fp16;
  }
  static constexpr auto tanh_bf16() {
    return ::ninetoothed::metax::nt_metax_gelu_tanh_bf16;
  }
  static constexpr auto tanh_fp16() {
    return ::ninetoothed::metax::nt_metax_gelu_tanh_fp16;
  }
};

}  // namespace detail

template <>
class Operator<Gelu, Device::Type::kMetax, 9>
    : public ninetoothed::GeluDispatch<detail::MetaxGeluTraits> {
 public:
  using GeluDispatch::GeluDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_GELU_GELU_H_
