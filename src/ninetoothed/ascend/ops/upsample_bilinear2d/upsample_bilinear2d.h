#ifndef INFINI_OPS_NINETOOTHED_ASCEND_UPSAMPLE_BILINEAR2D_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_UPSAMPLE_BILINEAR2D_H_

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "base/upsample_bilinear2d.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<UpsampleBilinear2d, Device::Type::kAscend, 9>
    : public UpsampleBilinear2d {
 public:
  using UpsampleBilinear2d::UpsampleBilinear2d;
  using UpsampleBilinear2d::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input,
                       const std::vector<int64_t> output_size, const bool,
                       const std::optional<double>, const std::optional<double>,
                       Tensor out) {
    if (input.device().type() != Device::Type::kAscend ||
        out.device() != input.device()) {
      return false;
    }
    const auto dt = input.dtype();
    if ((dt != DataType::kBFloat16 && dt != DataType::kFloat16) ||
        out.dtype() != dt) {
      return false;
    }
    if (input.ndim() != 4 || out.ndim() != 4 || output_size.size() != 2 ||
        output_size[0] <= 0 || output_size[1] <= 0 ||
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
    const int64_t n_dim = static_cast<int64_t>(input.size(0));
    const int64_t c_dim = static_cast<int64_t>(input.size(1));
    const int64_t h_in = static_cast<int64_t>(input.size(2));
    const int64_t w_in = static_cast<int64_t>(input.size(3));
    const int64_t h_out = static_cast<int64_t>(out.size(2));
    const int64_t w_out = static_cast<int64_t>(out.size(3));

    float scale_h = 0.0F;
    float scale_w = 0.0F;
    if (align_corners) {
      scale_h = h_out > 1 ? static_cast<float>(h_in - 1) /
                                static_cast<float>(h_out - 1)
                          : 0.0F;
      scale_w = w_out > 1 ? static_cast<float>(w_in - 1) /
                                static_cast<float>(w_out - 1)
                          : 0.0F;
    } else {
      scale_h = scales_h.has_value()
                    ? static_cast<float>(1.0 / *scales_h)
                    : static_cast<float>(h_in) / static_cast<float>(h_out);
      scale_w = scales_w.has_value()
                    ? static_cast<float>(1.0 / *scales_w)
                    : static_cast<float>(w_in) / static_cast<float>(w_out);
    }

    const auto launch = input.dtype() == DataType::kFloat16
                            ? launch_nt_ascend_upsample_bilinear2d_fp16
                            : launch_nt_ascend_upsample_bilinear2d_bf16;
    const int status =
        launch(reinterpret_cast<int64_t>(input.data()),
               reinterpret_cast<int64_t>(out.data()), n_dim, c_dim, h_in, w_in,
               h_out, w_out, static_cast<int64_t>(input.strides()[0]),
               static_cast<int64_t>(input.strides()[1]),
               static_cast<int64_t>(input.strides()[2]),
               static_cast<int64_t>(input.strides()[3]),
               static_cast<int64_t>(out.strides()[0]),
               static_cast<int64_t>(out.strides()[1]),
               static_cast<int64_t>(out.strides()[2]),
               static_cast<int64_t>(out.strides()[3]), scale_h, scale_w,
               align_corners ? 1 : 0, static_cast<aclrtStream>(stream_));
    if (status != 0) {
      throw std::runtime_error(
          "NineToothed Ascend UpsampleBilinear2d launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_UPSAMPLE_BILINEAR2D_H_
