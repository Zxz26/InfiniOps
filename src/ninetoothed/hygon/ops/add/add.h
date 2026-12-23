#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_ADD_ADD_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_ADD_ADD_H_

#include <cstdint>

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/add/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonAddTraits {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr bool kHasResidual = true;
  static constexpr ninetoothed::AddBroadcastMode kBroadcastMode =
      ninetoothed::AddBroadcastMode::kTile2D;
  static constexpr int64_t kResidualBlock = 2048;
  static constexpr int64_t kBroadcastBlock = 2048;
  static constexpr int64_t kResidualMinTotal = 131072;
  static constexpr bool kResidualCheckTotalDiv16 = false;
  static constexpr int64_t kBroadcastMinTotal = 131072;
  static constexpr bool kBroadcastRequire1D = false;
  static constexpr int64_t kMaxTotal = 2147475456;

  static constexpr auto residual_bf16() {
    return ::ninetoothed::hygon::nt_hygon_add_residual_bf16;
  }
  static constexpr auto residual_fp16() {
    return ::ninetoothed::hygon::nt_hygon_add_residual_fp16;
  }
  static constexpr auto broadcast_bf16() {
    return ::ninetoothed::hygon::nt_hygon_add_broadcast_bf16;
  }
  static constexpr auto broadcast_fp16() {
    return ::ninetoothed::hygon::nt_hygon_add_broadcast_fp16;
  }
};

}  // namespace detail

template <>
class Operator<Add, Device::Type::kHygon, 9>
    : public ninetoothed::AddDispatch<detail::HygonAddTraits> {
 public:
  using AddDispatch::AddDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_ADD_ADD_H_
