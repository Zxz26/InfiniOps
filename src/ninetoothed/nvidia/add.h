#pragma once

#include "base/add.h"
#include "ninetoothed/nvidia/views.hpp"

namespace infini::ops {

template <>
class Operator<Add, Device::Type::kNvidia, 9> : public Add {
 public:
  using Add::Add;

  using Add::operator();

  static bool supports(Tensor x, Tensor y, double alpha, Tensor out) {
    using namespace nvidia_nt;
    if (alpha != 1.0 || x.ndim() == 0 || x.shape() != out.shape() ||
        !is_compatible(x, y) || !is_compatible(x, out) || !is_aligned_16(x) ||
        !is_aligned_16(y) || !is_aligned_16(out)) {
      return false;
    }

    const int64_t total = count(x);
    if (total > 2147475456) {
      return false;
    }
    if (x.shape() == y.shape()) {
      return total >= 57344 && total % 16 == 0;
    }
    const int64_t width = dim(x, -1);
    return total >= 131072 && is_row_broadcast(x, y) && width % 16 == 0 &&
           width >= 1152;
  }

  static bool supports(Tensor x, Tensor y, Tensor out) {
    return supports(x, y, 1.0, out);
  }

  void operator()(Tensor x, Tensor y, double alpha, Tensor out) const override {
    using namespace nvidia_nt;
    using namespace ::ninetoothed::nvidia;

    if (x.shape() == y.shape()) {
      const int64_t total = count(x);
      launch_by_dtype(nt_nvidia_add_residual_bf16, nt_nvidia_add_residual_fp16,
                      x, div_up(total, 1024), stream_,
                      {Arg{x.data(), {total}, {1}}, Arg{y.data(), {total}, {1}},
                       Arg{out.data(), {total}, {1}}});
      return;
    }

    const int64_t width = dim(x, -1);
    const int64_t rows = count(x) / width;
    const uint64_t grid = static_cast<uint64_t>(rows) * div_up(width, 1024);
    launch_by_dtype(nt_nvidia_add_broadcast_bf16, nt_nvidia_add_broadcast_fp16,
                    x, grid, stream_,
                    {Arg{x.data(), {rows, width}, {0, 0}},
                     Arg{y.data(), {rows, width}, {0, 0}}, Arg{&width},
                     Arg{out.data(), {rows, width}, {width, 1}}});
  }
};

}  // namespace infini::ops
