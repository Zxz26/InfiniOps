#ifndef INFINI_OPS_NINETOOTHED_METAX_OPS_ADD_ADD_H_
#define INFINI_OPS_NINETOOTHED_METAX_OPS_ADD_ADD_H_

#include <cstdint>

#include "metax_kernels.hpp"
#include "ninetoothed/ops/add/dispatch.h"

namespace infini::ops {

namespace detail {

struct MetaxAddTraits {
  static constexpr Device::Type kDevice = Device::Type::kMetax;
  using View = ::ninetoothed::metax::View;
  static constexpr bool kHasResidual = true;
  static constexpr ninetoothed::AddBroadcastMode kBroadcastMode =
      ninetoothed::AddBroadcastMode::kTile2D;
  static constexpr int64_t kResidualBlock = 2048;
  static constexpr int64_t kBroadcastBlock = 2048;
  static constexpr int64_t kResidualMinTotal = 3584;
  static constexpr bool kResidualCheckTotalDiv16 = false;
  static constexpr int64_t kBroadcastMinTotal = 3584;
  static constexpr bool kBroadcastRequire1D = false;
  static constexpr int64_t kMaxTotal = 2147475456;

  static constexpr auto residual_bf16() {
    return ::ninetoothed::metax::nt_metax_add_residual_bf16;
  }
  static constexpr auto residual_fp16() {
    return ::ninetoothed::metax::nt_metax_add_residual_fp16;
  }
  static constexpr auto broadcast_bf16() {
    return ::ninetoothed::metax::nt_metax_add_broadcast_bf16;
  }
  static constexpr auto broadcast_fp16() {
    return ::ninetoothed::metax::nt_metax_add_broadcast_fp16;
  }
};

}  // namespace detail

template <>
class Operator<Add, Device::Type::kMetax, 9>
    : public ninetoothed::AddDispatch<detail::MetaxAddTraits> {
 public:
  using AddDispatch::AddDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_METAX_OPS_ADD_ADD_H_
