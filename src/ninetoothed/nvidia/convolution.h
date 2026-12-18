#pragma once

#include <optional>
#include <vector>

#include "base/convolution.h"
#include "ninetoothed/nvidia/views.hpp"

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kNvidia, 9> : public Convolution {
 public:
  using Convolution::Convolution;
  using Convolution::operator();

  static bool supports(Tensor x, Tensor weight, std::optional<Tensor> bias,
                       const std::vector<int64_t> stride,
                       const std::vector<int64_t> pad,
                       const std::vector<int64_t> dilation, bool transposed,
                       const std::vector<int64_t> outpad, int64_t groups,
                       Tensor out) {
    using namespace nvidia_nt;
    if (x.ndim() != 4 || weight.ndim() != 4 || out.ndim() != 4 ||
        !is_compatible(x, weight) || !is_compatible(x, out) ||
        !is_aligned_16(x) || !is_aligned_16(weight) || !is_aligned_16(out) ||
        transposed || groups != 1 || stride.size() != 2 ||
        pad.size() != 2 || pad[0] != 0 || pad[1] != 0 ||
        outpad.size() != 2 || outpad[0] != 0 || outpad[1] != 0 ||
        dilation.size() != 2 || dilation[0] != 1 || dilation[1] != 1) {
      return false;
    }

    const int64_t kh = dim(weight, 2);
    const int64_t kw = dim(weight, 3);
    if (kh <= 0 || kw <= 0 || dim(x, 0) < 1 || dim(x, 1) < 1 ||
        dim(weight, 0) < 1 || dim(x, 2) <= 0 || dim(x, 3) <= 0) {
      return false;
    }

    const bool shape_ok =
        dim(x, 1) * kh * kw >= 72 && stride[0] == kh && stride[1] == kw &&
        dim(x, 2) % kh == 0 && dim(x, 3) % kw == 0 &&
        dim(x, 1) == dim(weight, 1) && dim(out, 0) == dim(x, 0) &&
        dim(out, 1) == dim(weight, 0) && dim(out, 2) == dim(x, 2) / kh &&
        dim(out, 3) == dim(x, 3) / kw;
    if (!shape_ok || count(x) > 2147475456 || count(out) > 2147475456) {
      return false;
    }

    if (bias) {
      return is_compatible(x, *bias) && is_aligned_16(*bias) &&
             bias->ndim() == 1 && dim(*bias, 0) == dim(weight, 0);
    }
    return true;
  }

  void operator()(Tensor x, Tensor weight, std::optional<Tensor> bias,
                  const std::vector<int64_t> stride,
                  const std::vector<int64_t> pad,
                  const std::vector<int64_t> dilation, bool transposed,
                  const std::vector<int64_t> outpad, int64_t groups,
                  Tensor out) const override {
    using namespace nvidia_nt;
    using namespace ::ninetoothed::nvidia;

    const int64_t n = dim(x, 0);
    const int64_t c = dim(x, 1);
    const int64_t h = dim(x, 2);
    const int64_t w = dim(x, 3);
    const int64_t oc = dim(weight, 0);
    const int64_t kh = dim(weight, 2);
    const int64_t kw = dim(weight, 3);
    const int64_t oh = h / kh;
    const int64_t ow = w / kw;
    const int64_t rows = n * oh * ow;
    const int64_t inner = c * kh * kw;

    const Arg patch{x.data(),
                    {n, oh, ow, c, kh, kw},
                    {c * h * w, kh * w, kw, h * w, w, 1}};
    const Arg filt{weight.data(), {inner, oc}, {1, inner}};
    const Arg dst{out.data(), {n, oh, ow, oc}, {oc * oh * ow, ow, 1, oh * ow}};
    const uint64_t grid = div_up(oc, 128) * div_up(rows, 64);

    if (bias) {
      launch_by_dtype(nt_nvidia_conv_bias_bf16, nt_nvidia_conv_bias_fp16, x,
                      grid, stream_,
                      {patch, filt, Arg{bias->data(), {oc, rows}, {1, 0}},
                       Arg{&oc}, dst});
    } else {
      launch_by_dtype(nt_nvidia_conv_plain_bf16, nt_nvidia_conv_plain_fp16, x,
                      grid, stream_, {patch, filt, dst});
    }
  }
};

}  // namespace infini::ops
