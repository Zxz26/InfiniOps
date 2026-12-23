#ifndef INFINI_OPS_NINETOOTHED_OPS_LAYER_NORM_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_LAYER_NORM_DISPATCH_H_

#include <cstdint>
#include <optional>

#include "base/layer_norm.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Traits>
class LayerNormDispatch : public LayerNorm {
 public:
  using LayerNorm::LayerNorm;

  using LayerNorm::operator();

  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, const float,
                       Tensor out) {
    if (!bias.has_value() || input.ndim() < 1 || input.shape() != out.shape() ||
        weight.ndim() != 1 || bias->ndim() != 1 ||
        !all_on_device(Traits::kDevice, input, weight, *bias, out) ||
        !all_same_dtype(input, weight, *bias, out) ||
        !all_contiguous(input, weight, *bias, out) ||
        !all_aligned_16(input, weight, *bias, out)) {
      return false;
    }

    const int64_t width = dim(input, -1);
    if (dim(weight, 0) != width || dim(*bias, 0) != width) {
      return false;
    }
    if constexpr (Traits::kExactWidth > 0) {
      if (width != Traits::kExactWidth) {
        return false;
      }
    } else {
      if (width <= 2048 || width > 4096 || width % 16 != 0) {
        return false;
      }
    }

    const int64_t rows = count(input) / width;
    if (rows < Traits::kMinRows) {
      return false;
    }
    if constexpr (Traits::kMaxRows > 0) {
      if (rows > Traits::kMaxRows) {
        return false;
      }
    }
    return true;
  }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, const float epsilon,
                  Tensor out) const override {
    using Arg = TritonArg<typename Traits::View>;

    const int64_t width = dim(input, -1);
    const int64_t rows = count(input) / width;
    const float eps = epsilon;

    launch_by_dtype<typename Traits::View>(
        Traits::bf16(), Traits::fp16(), input, static_cast<uint64_t>(rows),
        stream_,
        {Arg{input.data(), {rows, width}, {width, 1}},
         Arg{weight.data(), {rows, width}, {0, 1}},
         Arg{bias->data(), {rows, width}, {0, 1}}, Arg{&width}, Arg{&eps},
         Arg{out.data(), {rows, width}, {width, 1}}});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_LAYER_NORM_DISPATCH_H_
