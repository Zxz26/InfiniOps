#pragma once

#include <optional>

#include "base/layer_norm.h"
#include "ninetoothed/iluvatar/views.hpp"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kIluvatar, 9> : public LayerNorm {
 public:
  using LayerNorm::LayerNorm;

  using LayerNorm::operator();

  // This kernel handles a hidden width of 3584 (32 to 192 rows). Other shapes
  // fall back to the native implementation.
  static bool supports(Tensor x, Tensor weight,
                       const std::optional<Tensor> bias, float /*eps*/,
                       Tensor out) {
    using namespace iluvatar_nt;
    if (x.ndim() == 0) {
      return false;
    }
    const int64_t n = dim(x, -1);
    const int64_t m = count(x) / n;
    // BI-V150 Wave64 4096-wide reduction beats native in the 32..192 row band.
    return n == 3584 && m >= 32 && m <= 192 && compatible(x, out) &&
           x.shape() == out.shape() && vector(x, weight) && bias &&
           vector(x, *bias);
  }

  void operator()(Tensor x, Tensor weight, const std::optional<Tensor> bias,
                  float eps, Tensor out) const override {
    using namespace iluvatar_nt;
    const int64_t n = dim(x, -1);
    const int64_t m = count(x) / n;
    run(nt_iluvatar_layer_bf16, nt_iluvatar_layer_fp16, x,
        static_cast<uint64_t>(m), stream_,
        {matrix(x, m, n, n), matrix(weight, m, n, 0), matrix(*bias, m, n, 0),
         Arg{&n}, Arg{&eps}, matrix(out, m, n, n)});
  }
};

}  // namespace infini::ops
