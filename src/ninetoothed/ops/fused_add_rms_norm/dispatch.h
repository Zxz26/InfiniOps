#ifndef INFINI_OPS_NINETOOTHED_OPS_FUSED_ADD_RMS_NORM_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_FUSED_ADD_RMS_NORM_DISPATCH_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "base/fused_add_rms_norm.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Traits>
class FusedAddRmsNormDispatch : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;

  using FusedAddRmsNorm::operator();

  static bool supports(Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, float epsilon) {
    if (!weight || input.ndim() < Traits::kMinNdim ||
        input.shape() != residual.shape() || weight->ndim() != 1 ||
        !all_on_device(Traits::kDevice, input, residual, *weight) ||
        !all_same_dtype(input, residual, *weight) ||
        !all_contiguous(input, residual, *weight) ||
        !all_aligned_16(input, residual, *weight)) {
      return false;
    }
    if constexpr (Traits::kCheckNonNegativeEps) {
      if (epsilon < 0.0f) {
        return false;
      }
    }

    const int64_t width = dim(input, -1);
    return dim(*weight, 0) == width && width > 2048 && width <= 4096 &&
           width % 16 == 0 && count(input) / width >= 1;
  }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float epsilon) const override {
    using Arg = TritonArg<typename Traits::View>;

    const int64_t width = dim(input, -1);
    const int64_t rows = count(input) / width;
    const Arg row_in{input.data(), {rows, width}, {width, 1}};
    const Arg row_res{residual.data(), {rows, width}, {width, 1}};
    const Arg row_w{weight->data(), {rows, width}, {0, 1}};

    launch_by_dtype<typename Traits::View>(
        Traits::bf16(), Traits::fp16(), input, static_cast<uint64_t>(rows),
        stream_,
        {row_in, row_res, row_w, Arg{&width}, Arg{&epsilon}, row_in, row_res});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_FUSED_ADD_RMS_NORM_DISPATCH_H_
