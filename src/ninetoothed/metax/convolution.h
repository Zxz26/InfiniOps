#pragma once

#include <optional>
#include <vector>

#include "base/convolution.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kMetax, 9> : public Convolution {
 public:
  using Convolution::Convolution;

  using Convolution::operator();

  static bool supports(Tensor input, Tensor weight, std::optional<Tensor> bias,
                       std::vector<int64_t> stride,
                       std::vector<int64_t> padding,
                       std::vector<int64_t> dilation, bool transposed,
                       std::vector<int64_t> output_padding, int64_t groups,
                       Tensor out) {
    using namespace metax_nt;
    if (transposed || groups != 1 || input.ndim() != 4 || weight.ndim() != 4 ||
        out.ndim() != 4 || stride.size() != 2 || padding.size() != 2 ||
        dilation.size() != 2 || output_padding.size() != 2 || padding[0] != 0 ||
        padding[1] != 0 || dilation[0] != 1 || dilation[1] != 1 ||
        output_padding[0] != 0 || output_padding[1] != 0) {
      return false;
    }
    if (!is_compatible(input, weight) || !is_compatible(input, out) ||
        !is_aligned_16(input) || !is_aligned_16(weight) ||
        !is_aligned_16(out)) {
      return false;
    }

    const int64_t n = dim(input, 0);
    const int64_t c = dim(input, 1);
    const int64_t h = dim(input, 2);
    const int64_t w = dim(input, 3);
    const int64_t oc = dim(weight, 0);
    const int64_t kh = dim(weight, 2);
    const int64_t kw = dim(weight, 3);
    if (n < 1 || oc < 1 || kh < 1 || kw < 1 || dim(weight, 1) != c ||
        stride[0] != kh || stride[1] != kw || h % kh != 0 || w % kw != 0 ||
        c * kh * kw < 72) {
      return false;
    }
    if (dim(out, 0) != n || dim(out, 1) != oc || dim(out, 2) != h / kh ||
        dim(out, 3) != w / kw) {
      return false;
    }
    if (bias.has_value()) {
      if (bias->ndim() != 1 || dim(*bias, 0) != oc ||
          !is_compatible(input, *bias) || !is_aligned_16(*bias)) {
        return false;
      }
    }
    return true;
  }

  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias,
                  std::vector<int64_t>, std::vector<int64_t>,
                  std::vector<int64_t>, bool, std::vector<int64_t>, int64_t,
                  Tensor out) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t n = dim(input, 0);
    const int64_t c = dim(input, 1);
    const int64_t h = dim(input, 2);
    const int64_t w = dim(input, 3);
    const int64_t oc = dim(weight, 0);
    const int64_t kh = dim(weight, 2);
    const int64_t kw = dim(weight, 3);
    const int64_t oh = h / kh;
    const int64_t ow = w / kw;
    const int64_t k_dim = c * kh * kw;

    const Arg patch_view{input.data(),
                         {n, oh, ow, c, kh, kw},
                         {c * h * w, kh * w, kw, h * w, w, 1}};
    const Arg weight_view{weight.data(), {k_dim, oc}, {1, k_dim}};
    const Arg out_view{
        out.data(), {n, oh, ow, oc}, {oc * oh * ow, ow, 1, oh * ow}};
    const uint64_t grid = div_up(oc, 64) * div_up(n * oh * ow, 64);

    if (bias.has_value()) {
      const Arg bias_view{bias->data(), {oc, n * oh * ow}, {1, 0}};
      launch_by_dtype(nt_metax_conv_bias_bf16, nt_metax_conv_bias_fp16, input,
                      grid, stream_,
                      {patch_view, weight_view, bias_view, Arg{&oc}, out_view});
    } else {
      launch_by_dtype(nt_metax_conv_plain_bf16, nt_metax_conv_plain_fp16, input,
                      grid, stream_, {patch_view, weight_view, out_view});
    }
  }
};

}  // namespace infini::ops
