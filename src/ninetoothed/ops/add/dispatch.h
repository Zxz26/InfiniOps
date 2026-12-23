#ifndef INFINI_OPS_NINETOOTHED_OPS_ADD_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_ADD_DISPATCH_H_

#include <cstdint>

#include "base/add.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

enum class AddBroadcastMode {
  kPtr2D,
  kTile2D,
  kFlat2D,
};

template <typename Traits>
class AddDispatch : public Add {
 public:
  using Add::Add;

  using Add::operator();

  static bool supports(Tensor x, Tensor y, double alpha, Tensor out) {
    if (alpha != 1.0 || x.ndim() == 0 || x.shape() != out.shape() ||
        !all_on_device(Traits::kDevice, x, y, out) ||
        !all_same_dtype(x, y, out) || !all_contiguous(x, y, out) ||
        !all_aligned_16(x, y, out)) {
      return false;
    }

    const int64_t total = count(x);
    if (total <= 0 || total > Traits::kMaxTotal) {
      return false;
    }

    const int64_t width = dim(x, -1);
    if constexpr (Traits::kHasResidual) {
      if (x.shape() == y.shape()) {
        if (total < Traits::kResidualMinTotal) {
          return false;
        }
        if constexpr (Traits::kResidualCheckTotalDiv16) {
          return total % 16 == 0;
        } else {
          return width % 16 == 0;
        }
      }
    }

    if (total < Traits::kBroadcastMinTotal || width < 1152 || width % 16 != 0) {
      return false;
    }
    if constexpr (Traits::kBroadcastRequire1D) {
      return y.ndim() == 1 && dim(y, 0) == width;
    } else {
      return is_row_broadcast(x, y);
    }
  }

  static bool supports(Tensor x, Tensor y, Tensor out) {
    return supports(x, y, 1.0, out);
  }

  void operator()(Tensor x, Tensor y, double, Tensor out) const override {
    using Arg = TritonArg<typename Traits::View>;

    if constexpr (Traits::kHasResidual) {
      if (x.shape() == y.shape()) {
        const int64_t total = count(x);
        launch_by_dtype<typename Traits::View>(
            Traits::residual_bf16(), Traits::residual_fp16(), x,
            div_up(total, Traits::kResidualBlock), stream_,
            {Arg{x.data(), {total}, {1}}, Arg{y.data(), {total}, {1}},
             Arg{out.data(), {total}, {1}}});
        return;
      }
    }

    const int64_t width = dim(x, -1);
    const int64_t rows = count(x) / width;

    if constexpr (Traits::kBroadcastMode == AddBroadcastMode::kPtr2D) {
      const uint64_t grid =
          static_cast<uint64_t>(rows) * div_up(width, Traits::kBroadcastBlock);
      launch_by_dtype<typename Traits::View>(
          Traits::broadcast_bf16(), Traits::broadcast_fp16(), x, grid, stream_,
          {Arg{x.data(), {rows, width}, {0, 0}},
           Arg{y.data(), {rows, width}, {0, 0}}, Arg{&width},
           Arg{out.data(), {rows, width}, {width, 1}}});
    } else if constexpr (Traits::kBroadcastMode == AddBroadcastMode::kTile2D) {
      const uint64_t grid =
          static_cast<uint64_t>(rows) * div_up(width, Traits::kBroadcastBlock);
      launch_by_dtype<typename Traits::View>(
          Traits::broadcast_bf16(), Traits::broadcast_fp16(), x, grid, stream_,
          {Arg{x.data(), {rows, width}, {width, 1}},
           Arg{y.data(), {rows, width}, {0, 1}},
           Arg{out.data(), {rows, width}, {width, 1}}});
    } else {
      const uint64_t grid = div_up(count(x), Traits::kBroadcastBlock);
      launch_by_dtype<typename Traits::View>(
          Traits::broadcast_bf16(), Traits::broadcast_fp16(), x, grid, stream_,
          {Arg{x.data(), {rows, width}, {width, 1}},
           Arg{y.data(), {rows, width}, {0, 1}},
           Arg{out.data(), {rows, width}, {width, 1}}});
    }
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_ADD_DISPATCH_H_
