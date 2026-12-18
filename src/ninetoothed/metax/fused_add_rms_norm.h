#pragma once

#include <optional>

#include "base/fused_add_rms_norm.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kMetax, 9>
    : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;
  using FusedAddRmsNorm::operator();

  // Specialized for div16 hidden widths <=4096; other shapes fall back to native.
  static bool supports(Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, const float) {
    using namespace metax_nt;
    if (!weight.has_value() || input.ndim() < 1 ||
        input.shape() != residual.shape() || weight->ndim() != 1 ||
        !is_compatible(input, residual) || !is_compatible(input, *weight) ||
        !is_aligned_16(input) || !is_aligned_16(residual) ||
        !is_aligned_16(*weight)) {
      return false;
    }
    const int64_t width = dim(input, -1);
    return dim(*weight, 0) == width && width > 2048 && width <= 4096 &&
           width % 16 == 0 && count(input) / width >= 1;
  }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  const float epsilon) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t width = dim(input, -1);
    const int64_t rows = count(input) / width;
    const float eps = epsilon;
    const Arg x_view{input.data(), {rows, width}, {width, 1}};
    const Arg r_view{residual.data(), {rows, width}, {width, 1}};
    const Arg w_view{weight->data(), {rows, width}, {0, 1}};

    launch_by_dtype(nt_metax_fused_add_rms_norm_bf16,
                    nt_metax_fused_add_rms_norm_fp16, input,
                    static_cast<uint64_t>(rows), stream_,
                    {x_view, r_view, w_view, Arg{&width}, Arg{&eps}, x_view,
                     r_view});
  }
};

}  // namespace infini::ops
