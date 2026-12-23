#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "base/upsample_bilinear2d.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<UpsampleBilinear2d, Device::Type::kMetax, 9>
    : public UpsampleBilinear2d {
 public:
  using UpsampleBilinear2d::UpsampleBilinear2d;

  using UpsampleBilinear2d::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input,
                       const std::vector<int64_t> output_size, const bool,
                       const std::optional<double>, const std::optional<double>,
                       Tensor out) {
    using namespace metax_nt;
    if (input.device().type() != Device::Type::kMetax ||
        input.device() != out.device() || !is_supported_dtype(input.dtype()) ||
        input.dtype() != out.dtype() || input.ndim() != 4 || out.ndim() != 4 ||
        output_size.size() != 2 || output_size[0] <= 0 || output_size[1] <= 0 ||
        input.size(0) != out.size(0) || input.size(1) != out.size(1) ||
        static_cast<int64_t>(out.size(2)) != output_size[0] ||
        static_cast<int64_t>(out.size(3)) != output_size[1] ||
        input.size(2) == 0 || input.size(3) == 0) {
      return false;
    }
    for (int d = 0; d < 4; ++d) {
      if (input.strides()[d] < 0 || out.strides()[d] < 0) {
        return false;
      }
    }
    return true;
  }

  void operator()(const Tensor input, const std::vector<int64_t>,
                  const bool align_corners,
                  const std::optional<double> scales_h,
                  const std::optional<double> scales_w,
                  Tensor out) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t n_dim = dim(input, 0);
    const int64_t c_dim = dim(input, 1);
    const int64_t hin = dim(input, 2);
    const int64_t win = dim(input, 3);
    const int64_t hout = dim(out, 2);
    const int64_t wout = dim(out, 3);

    const int64_t is0 = input.strides()[0], is1 = input.strides()[1];
    const int64_t is2 = input.strides()[2], is3 = input.strides()[3];
    const int64_t os0 = out.strides()[0], os1 = out.strides()[1];
    const int64_t os2 = out.strides()[2], os3 = out.strides()[3];

    float scale_h = 0.0f;
    float scale_w = 0.0f;
    if (align_corners) {
      scale_h = hout > 1 ? static_cast<float>(hin - 1) /
                               static_cast<float>(hout - 1)
                         : 0.0f;
      scale_w = wout > 1 ? static_cast<float>(win - 1) /
                               static_cast<float>(wout - 1)
                         : 0.0f;
    } else {
      scale_h = scales_h.has_value()
                    ? static_cast<float>(1.0 / *scales_h)
                    : static_cast<float>(hin) / static_cast<float>(hout);
      scale_w = scales_w.has_value()
                    ? static_cast<float>(1.0 / *scales_w)
                    : static_cast<float>(win) / static_cast<float>(wout);
    }
    const int64_t ac_flag = align_corners ? 1 : 0;

    const uint64_t grid =
        static_cast<uint64_t>(n_dim * hout * wout) * div_up(c_dim, 256);
    launch_by_dtype(
        nt_metax_upsample_bilinear2d_bf16, nt_metax_upsample_bilinear2d_fp16,
        input, grid, stream_,
        {ptr_arg(input.data()), ptr_arg(out.data()), Arg{&n_dim}, Arg{&c_dim},
         Arg{&hin}, Arg{&win}, Arg{&hout}, Arg{&wout}, Arg{&is0}, Arg{&is1},
         Arg{&is2}, Arg{&is3}, Arg{&os0}, Arg{&os1}, Arg{&os2}, Arg{&os3},
         Arg{&scale_h}, Arg{&scale_w}, Arg{&ac_flag}});
  }
};

}  // namespace infini::ops
