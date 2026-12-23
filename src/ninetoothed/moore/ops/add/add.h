#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_ADD_ADD_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_ADD_ADD_H_

#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/add/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreAddTraits {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr bool kHasResidual = true;
  static constexpr ninetoothed::AddBroadcastMode kBroadcastMode =
      ninetoothed::AddBroadcastMode::kPtr2D;
  static constexpr int64_t kResidualBlock = 4096;
  static constexpr int64_t kBroadcastBlock = 2048;
  static constexpr int64_t kResidualMinTotal = 524288;
  static constexpr bool kResidualCheckTotalDiv16 = true;
  static constexpr int64_t kBroadcastMinTotal = 262144;
  static constexpr bool kBroadcastRequire1D = false;
  static constexpr int64_t kMaxTotal = 2147475456;

  static constexpr auto residual_bf16() {
    return ::ninetoothed::moore::nt_moore_add_residual_bf16;
  }
  static constexpr auto residual_fp16() {
    return ::ninetoothed::moore::nt_moore_add_residual_fp16;
  }
  static constexpr auto broadcast_bf16() {
    return ::ninetoothed::moore::nt_moore_add_broadcast_bf16;
  }
  static constexpr auto broadcast_fp16() {
    return ::ninetoothed::moore::nt_moore_add_broadcast_fp16;
  }
};

}  // namespace detail

template <>
class Operator<Add, Device::Type::kMoore, 9>
    : public ninetoothed::AddDispatch<detail::MooreAddTraits> {
 public:
  using AddDispatch::AddDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_ADD_ADD_H_
