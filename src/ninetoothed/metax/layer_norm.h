#pragma once

#include <optional>

#include "base/layer_norm.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kMetax, 9> : public LayerNorm {
 public:
  using LayerNorm::LayerNorm;
  using LayerNorm::operator();

  // Specialized for div16 hidden widths in (2048, 4096]; other shapes fall back
  // to native.
  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, const float,
                       Tensor out) {
    using namespace metax_nt;
    if (!bias.has_value() || input.ndim() < 1 || input.shape() != out.shape() ||
        weight.ndim() != 1 || bias->ndim() != 1 ||
        !is_compatible(input, weight) || !is_compatible(input, *bias) ||
        !is_compatible(input, out) || !is_aligned_16(input) ||
        !is_aligned_16(weight) || !is_aligned_16(*bias) ||
        !is_aligned_16(out)) {
      return false;
    }
    const int64_t width = dim(input, -1);
    return dim(weight, 0) == width && dim(*bias, 0) == width && width > 2048 &&
           width <= 4096 && width % 16 == 0 && count(input) / width >= 1;
  }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, const float epsilon,
                  Tensor out) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t width = dim(input, -1);
    const int64_t rows = count(input) / width;
    const float eps = epsilon;
    launch_by_dtype(nt_metax_layer_norm_bf16, nt_metax_layer_norm_fp16, input,
                    static_cast<uint64_t>(rows), stream_,
                    {Arg{input.data(), {rows, width}, {width, 1}},
                     Arg{weight.data(), {rows, width}, {0, 1}},
                     Arg{bias->data(), {rows, width}, {0, 1}}, Arg{&width},
                     Arg{&eps}, Arg{out.data(), {rows, width}, {width, 1}}});
  }
};

}  // namespace infini::ops
