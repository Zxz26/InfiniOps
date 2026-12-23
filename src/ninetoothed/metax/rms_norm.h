#pragma once

#include <cstdint>

#include "base/rms_norm.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<RmsNorm, Device::Type::kMetax, 9> : public RmsNorm {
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
    using namespace metax_nt;
    if (!Valid(input, weight, out) ||
        input.device().type() != Device::Type::kMetax ||
        !is_supported_dtype(input.dtype()) || weight.dtype() != input.dtype() ||
        !weight.IsContiguous() || !is_aligned_16(input) ||
        !is_aligned_16(weight) || !is_aligned_16(out)) {
      return false;
    }
    const int64_t width = dim(input, -1);
    if (width <= 0 || width > 8192 || width % 16 != 0 ||
        count(input) / width < 1) {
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
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t width = dim(input, -1);
    const int64_t rows = count(input) / width;
    const int64_t row_stride = input.IsContiguous() ? width : input.strides()[0];
    const int64_t out_stride = out.IsContiguous() ? width : out.strides()[0];

    if (width <= 256) {
      launch_by_dtype(nt_metax_rms_norm_256_bf16, nt_metax_rms_norm_256_fp16,
                      input, static_cast<uint64_t>(rows), stream_,
                      {ptr_arg(input.data()), ptr_arg(weight.data()),
                       ptr_arg(out.data()), Arg{&rows}, Arg{&width},
                       Arg{&row_stride}, Arg{&out_stride}, Arg{&eps}});
    } else {
      launch_by_dtype(nt_metax_rms_norm_8192_bf16, nt_metax_rms_norm_8192_fp16,
                      input, static_cast<uint64_t>(rows), stream_,
                      {ptr_arg(input.data()), ptr_arg(weight.data()),
                       ptr_arg(out.data()), Arg{&rows}, Arg{&width},
                       Arg{&row_stride}, Arg{&out_stride}, Arg{&eps}});
    }
  }
};

}  // namespace infini::ops
