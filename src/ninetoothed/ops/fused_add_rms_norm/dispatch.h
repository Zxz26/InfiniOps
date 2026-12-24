#ifndef INFINI_OPS_NINETOOTHED_OPS_FUSED_ADD_RMS_NORM_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_FUSED_ADD_RMS_NORM_DISPATCH_H_

#include <cstdint>
#include <optional>

#include "base/fused_add_rms_norm.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::triton_aot {

template <typename Backend>
class FusedAddRmsNormDispatch : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;
  using FusedAddRmsNorm::operator();

  bool capture_safe() const override { return true; }

  static bool supports(Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, const float) {
    if (!weight.has_value() || input.ndim() < 1 ||
        input.shape() != residual.shape() || weight->ndim() != 1 ||
        !all_on_device(Backend::kDevice, input, residual, *weight) ||
        !all_same_dtype(input, residual, *weight) ||
        !all_contiguous(input, residual, *weight) ||
        !all_aligned_16(input, residual, *weight)) {
      return false;
    }
    const int64_t width = dim(input, -1);
    return dim(*weight, 0) == width && width > 2048 && width <= 8192 &&
           width % 16 == 0 &&
           count(input) / width >= MinRowsPolicy<Backend>::kValue;
  }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  const float epsilon) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t width = dim(input, -1);
    const int64_t rows = count(input) / width;
    const float eps = epsilon;

    launch_by_dtype<View>(
        Backend::kKernelBf16, Backend::kKernelFp16, input,
        static_cast<uint64_t>(rows), stream_,
        {ptr_arg<View>(input.data()), ptr_arg<View>(residual.data()),
         ptr_arg<View>(weight->data()), Arg{&rows}, Arg{&width}, Arg{&eps}});
  }
};

}  // namespace infini::ops::triton_aot

#endif  // INFINI_OPS_NINETOOTHED_OPS_FUSED_ADD_RMS_NORM_DISPATCH_H_
