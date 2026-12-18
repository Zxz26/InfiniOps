#pragma once

#include <optional>

#include "base/fused_add_rms_norm.h"
#include "ninetoothed/hygon/views.hpp"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kHygon, 9>
    : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;
  using FusedAddRmsNorm::operator();

  // Specialized for hidden width 3584 (div16); other shapes fall back to native.
  static bool supports(Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, float epsilon) {
    using namespace hygon_nt;
    if (!weight || input.ndim() < 2 || input.shape() != residual.shape() ||
        weight->ndim() != 1 || !is_compatible(input, residual) ||
        !is_compatible(input, *weight) || !is_aligned_16(input) ||
        !is_aligned_16(residual) || !is_aligned_16(*weight) || epsilon < 0.0f) {
      return false;
    }

    const int64_t width = dim(input, -1);
    if (width <= 2048 || width > 4096 || width % 16 != 0 ||
        dim(*weight, 0) != width) {
      return false;
    }
    const int64_t rows = count(input) / width;
    return rows >= 1;
  }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float epsilon) const override {
    using namespace hygon_nt;
    using namespace ::ninetoothed::hygon;

    const int64_t width = dim(input, -1);
    const int64_t rows = count(input) / width;
    const Arg row_in{input.data(), {rows, width}, {width, 1}};
    const Arg row_res{residual.data(), {rows, width}, {width, 1}};
    const Arg row_w{weight->data(), {rows, width}, {0, 1}};
    launch_by_dtype(nt_hygon_fused_add_rms_norm_bf16,
                    nt_hygon_fused_add_rms_norm_fp16, input,
                    static_cast<uint64_t>(rows), stream_,
                    {row_in, row_res, row_w, Arg{&width}, Arg{&epsilon}, row_in,
                     row_res});
  }
};

}  // namespace infini::ops
