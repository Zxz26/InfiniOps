#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GELU_GELU_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GELU_GELU_H_

#include <cstdint>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/gelu/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarGeluTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr int64_t kBlock = 1024;
  static constexpr int64_t kMinTotal = 131072;
  static constexpr int64_t kMaxTotal = 0;
  static constexpr ninetoothed::GeluDiv16 kDiv16 =
      ninetoothed::GeluDiv16::kNone;
  static constexpr bool kSupportTanh = false;

  static constexpr auto none_bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_gelu_bf16;
  }
  static constexpr auto none_fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_gelu_fp16;
  }
  static constexpr auto tanh_bf16() { return none_bf16(); }
  static constexpr auto tanh_fp16() { return none_fp16(); }
};

}  // namespace detail

template <>
class Operator<Gelu, Device::Type::kIluvatar, 9>
    : public ninetoothed::GeluDispatch<detail::IluvatarGeluTraits> {
 public:
  using GeluDispatch::GeluDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GELU_GELU_H_
