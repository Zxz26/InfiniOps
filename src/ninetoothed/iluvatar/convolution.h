#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "base/convolution.h"
#include "ninetoothed/iluvatar/views.hpp"

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kIluvatar, 9> : public Convolution {
 public:
  using Convolution::Convolution;

  using Convolution::operator();

  static bool supports(Tensor x, Tensor w, std::optional<Tensor> bias,
                       const std::vector<int64_t> stride,
                       const std::vector<int64_t> pad,
                       const std::vector<int64_t> dilation, bool transposed,
                       const std::vector<int64_t> outpad, int64_t groups,
                       Tensor out) {
    using namespace iluvatar_nt;
    if (x.ndim() != 4 || w.ndim() != 4 || out.ndim() != 4 ||
        !compatible(x, w) || !compatible(x, out) || transposed || groups != 1 ||
        stride.size() != 2 || pad != std::vector<int64_t>{0, 0} ||
        outpad != pad || dilation != std::vector<int64_t>{1, 1}) {
      return false;
    }
    const int64_t kh = dim(w, 2);
    const int64_t kw = dim(w, 3);
    return dim(x, 0) >= 1 && dim(x, 1) * kh * kw >= 72 && stride[0] == kh &&
           stride[1] == kw && dim(x, 2) % kh == 0 && dim(x, 3) % kw == 0 &&
           dim(x, 1) == dim(w, 1) && dim(out, 0) == dim(x, 0) &&
           dim(out, 1) == dim(w, 0) && dim(out, 2) == dim(x, 2) / kh &&
           dim(out, 3) == dim(x, 3) / kw &&
           (!bias || (compatible(x, *bias) && bias->ndim() == 1 &&
                      dim(*bias, 0) == dim(w, 0)));
  }

  void operator()(Tensor x, Tensor w, std::optional<Tensor> bias,
                  const std::vector<int64_t> /*stride*/,
                  const std::vector<int64_t> /*pad*/,
                  const std::vector<int64_t> /*dilation*/, bool /*transposed*/,
                  const std::vector<int64_t> /*outpad*/, int64_t /*groups*/,
                  Tensor out) const override {
    using namespace iluvatar_nt;
    const int64_t n = dim(x, 0);
    const int64_t c = dim(x, 1);
    const int64_t h = dim(x, 2);
    const int64_t width = dim(x, 3);
    const int64_t oc = dim(w, 0);
    const int64_t kh = dim(w, 2);
    const int64_t kw = dim(w, 3);
    const int64_t oh = h / kh;
    const int64_t ow = width / kw;
    const int64_t rows = n * oh * ow;
    const int64_t inner = c * kh * kw;

    const Arg patch{x.data(),
                    {n, oh, ow, c, kh, kw},
                    {c * h * width, kh * width, kw, h * width, width, 1}};
    const Arg filt{w.data(), {inner, oc}, {1, inner}};
    const Arg dst{out.data(), {n, oh, ow, oc}, {oc * oh * ow, ow, 1, oh * ow}};
    const uint64_t grid = div_up(static_cast<uint64_t>(rows), 64) *
                          div_up(static_cast<uint64_t>(oc), 64);

    if (bias) {
      const bool aligned = oh % 16 == 0 && ow % 16 == 0 && oc % 16 == 0 &&
                           width % 16 == 0 && inner % 4 == 0;
      run(aligned ? nt_iluvatar_conv_aligned_bf16 : nt_iluvatar_conv_bf16,
          aligned ? nt_iluvatar_conv_aligned_fp16 : nt_iluvatar_conv_fp16, x,
          grid, stream_,
          {patch, filt, Arg{bias->data(), {oc, rows}, {1, 0}}, Arg{&oc}, dst});
    } else {
      run(nt_iluvatar_conv_plain_bf16, nt_iluvatar_conv_plain_fp16, x, grid,
          stream_, {patch, filt, dst});
    }
  }
};

}  // namespace infini::ops
