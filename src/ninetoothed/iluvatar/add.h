#pragma once

#include "base/add.h"
#include "ninetoothed/iluvatar/views.hpp"

namespace infini::ops {

template <>
class Operator<Add, Device::Type::kIluvatar, 9> : public Add {
 public:
  using Add::Add;

  using Add::operator();

  static bool supports(Tensor x, Tensor y, double alpha, Tensor out) {
    using namespace iluvatar_nt;
    return alpha == 1.0 && x.ndim() > 0 && compatible(x, y) &&
           compatible(x, out) && x.shape() == out.shape() && vector(x, y) &&
           dim(x, -1) % 16 == 0 && dim(x, -1) >= 1152 && count(x) >= 1179648 &&
           count(x) <= 2147475456;
  }

  static bool supports(Tensor x, Tensor y, Tensor out) {
    return supports(x, y, 1.0, out);
  }

  void operator()(Tensor x, Tensor y, double /*alpha*/,
                  Tensor out) const override {
    using namespace iluvatar_nt;
    const int64_t n = dim(x, -1);
    const int64_t m = count(x) / n;
    run(nt_iluvatar_bias_aligned_bf16, nt_iluvatar_bias_aligned_fp16, x,
        div_up(static_cast<uint64_t>(count(x)), 2048), stream_,
        {matrix(x, m, n, n), matrix(y, m, n, 0), matrix(out, m, n, n)});
  }
};

}  // namespace infini::ops
