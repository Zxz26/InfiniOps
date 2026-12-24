#ifndef INFINI_OPS_NINETOOTHED_OPS_RMS_NORM_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_RMS_NORM_DISPATCH_H_

#include <cstdint>

#include "base/rms_norm.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::triton_aot {

template <typename Backend>
class RmsNormDispatch : public RmsNorm {
 public:
  using RmsNorm::RmsNorm;
  using RmsNorm::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const Tensor weight, float,
                       const Tensor out) {
    return supports(input, weight, out);
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor out) {
    if (!Valid(input, weight, out) ||
        !all_on_device(Backend::kDevice, input, weight, out) ||
        !all_same_dtype(input, weight, out) || !weight.IsContiguous() ||
        !all_aligned_16(input, weight, out)) {
      return false;
    }
    const int64_t width = dim(input, -1);
    if (width <= 0 || width > 8192 || width % 16 != 0 ||
        count(input) / width < MinRowsPolicy<Backend>::kValue) {
      return false;
    }
    if (input.IsContiguous() && out.IsContiguous()) {
      return true;
    }
    return input.ndim() == 2 && input.strides()[1] == 1 &&
           out.strides()[1] == 1 && input.strides()[0] % 16 == 0 &&
           out.strides()[0] % 16 == 0;
  }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t width = dim(input, -1);
    const int64_t rows = count(input) / width;
    const int64_t row_stride =
        input.IsContiguous() ? width : input.strides()[0];
    const int64_t out_stride = out.IsContiguous() ? width : out.strides()[0];

    const auto bf16_fn =
        width <= 256 ? Backend::kKernel256Bf16 : Backend::kKernel8192Bf16;
    const auto fp16_fn =
        width <= 256 ? Backend::kKernel256Fp16 : Backend::kKernel8192Fp16;
    launch_by_dtype<View>(
        bf16_fn, fp16_fn, input, static_cast<uint64_t>(rows), stream_,
        {ptr_arg<View>(input.data()), ptr_arg<View>(weight.data()),
         ptr_arg<View>(out.data()), Arg{&rows}, Arg{&width}, Arg{&row_stride},
         Arg{&out_stride}, Arg{&eps}});
  }
};

}  // namespace infini::ops::triton_aot

#endif  // INFINI_OPS_NINETOOTHED_OPS_RMS_NORM_DISPATCH_H_
