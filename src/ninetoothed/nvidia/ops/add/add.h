#ifndef INFINI_OPS_NINETOOTHED_NVIDIA_OPS_ADD_ADD_H_
#define INFINI_OPS_NINETOOTHED_NVIDIA_OPS_ADD_ADD_H_

#include <cstdint>

#include "ninetoothed/ops/add/dispatch.h"
#include "nvidia_kernels.hpp"

namespace infini::ops {

namespace detail {

struct NvidiaAddTraits {
  static constexpr Device::Type kDevice = Device::Type::kNvidia;
  using View = ::ninetoothed::nvidia::View;
  static constexpr bool kHasResidual = true;
  static constexpr ninetoothed::AddBroadcastMode kBroadcastMode =
      ninetoothed::AddBroadcastMode::kPtr2D;
  static constexpr int64_t kResidualBlock = 1024;
  static constexpr int64_t kBroadcastBlock = 1024;
  static constexpr int64_t kResidualMinTotal = 57344;
  static constexpr bool kResidualCheckTotalDiv16 = true;
  static constexpr int64_t kBroadcastMinTotal = 131072;
  static constexpr bool kBroadcastRequire1D = false;
  static constexpr int64_t kMaxTotal = 2147475456;

  static constexpr auto residual_bf16() {
    return ::ninetoothed::nvidia::nt_nvidia_add_residual_bf16;
  }
  static constexpr auto residual_fp16() {
    return ::ninetoothed::nvidia::nt_nvidia_add_residual_fp16;
  }
  static constexpr auto broadcast_bf16() {
    return ::ninetoothed::nvidia::nt_nvidia_add_broadcast_bf16;
  }
  static constexpr auto broadcast_fp16() {
    return ::ninetoothed::nvidia::nt_nvidia_add_broadcast_fp16;
  }
};

}  // namespace detail

template <>
class Operator<Add, Device::Type::kNvidia, 9>
    : public ninetoothed::AddDispatch<detail::NvidiaAddTraits> {
 public:
  using AddDispatch::AddDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_NVIDIA_OPS_ADD_ADD_H_
