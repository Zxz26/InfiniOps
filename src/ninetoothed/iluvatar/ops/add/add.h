#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_ADD_ADD_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_ADD_ADD_H_

#include <cstdint>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/add/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarAddTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr bool kHasResidual = false;
  static constexpr ninetoothed::AddBroadcastMode kBroadcastMode =
      ninetoothed::AddBroadcastMode::kFlat2D;
  static constexpr int64_t kResidualBlock = 0;
  static constexpr int64_t kBroadcastBlock = 2048;
  static constexpr int64_t kResidualMinTotal = 0;
  static constexpr bool kResidualCheckTotalDiv16 = false;
  static constexpr int64_t kBroadcastMinTotal = 1179648;
  static constexpr bool kBroadcastRequire1D = true;
  static constexpr int64_t kMaxTotal = 2147475456;

  static constexpr auto broadcast_bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_bias_aligned_bf16;
  }
  static constexpr auto broadcast_fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_bias_aligned_fp16;
  }
  static constexpr auto residual_bf16() { return broadcast_bf16(); }
  static constexpr auto residual_fp16() { return broadcast_fp16(); }
};

}  // namespace detail

template <>
class Operator<Add, Device::Type::kIluvatar, 9>
    : public ninetoothed::AddDispatch<detail::IluvatarAddTraits> {
 public:
  using AddDispatch::AddDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_ADD_ADD_H_
