#ifndef INFINI_OPS_NINETOOTHED_OPS_CONVOLUTION_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_CONVOLUTION_DISPATCH_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "base/convolution.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Traits>
class ConvolutionDispatch : public Convolution {
 public:
  using Convolution::Convolution;

  using Convolution::operator();

  static bool supports(Tensor x, Tensor weight, std::optional<Tensor> bias,
                       const std::vector<int64_t> stride,
                       const std::vector<int64_t> pad,
                       const std::vector<int64_t> dilation, bool transposed,
                       const std::vector<int64_t> outpad, int64_t groups,
                       Tensor out) {
    if (x.ndim() != 4 || weight.ndim() != 4 || out.ndim() != 4 ||
        !all_on_device(Traits::kDevice, x, weight, out) ||
        !all_same_dtype(x, weight, out) || !all_contiguous(x, weight, out) ||
        !all_aligned_16(x, weight, out) || transposed || groups != 1 ||
        stride.size() != 2 || pad.size() != 2 || pad[0] != 0 || pad[1] != 0 ||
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
    if (!shape_ok) {
      return false;
    }

    if constexpr (Traits::kMaxElems > 0) {
      if (count(x) > Traits::kMaxElems || count(out) > Traits::kMaxElems) {
        return false;
      }
    }

    if (bias) {
      return all_on_device(Traits::kDevice, x, *bias) &&
             all_same_dtype(x, *bias) && bias->IsContiguous() &&
             is_aligned_16(*bias) && bias->ndim() == 1 &&
             dim(*bias, 0) == dim(weight, 0);
    }
    return true;
  }

  void operator()(Tensor x, Tensor weight, std::optional<Tensor> bias,
                  const std::vector<int64_t>, const std::vector<int64_t>,
                  const std::vector<int64_t>, bool, const std::vector<int64_t>,
                  int64_t, Tensor out) const override {
    using Arg = TritonArg<typename Traits::View>;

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

    const Arg patch{
        x.data(), {n, oh, ow, c, kh, kw}, {c * h * w, kh * w, kw, h * w, w, 1}};
    const Arg filt{weight.data(), {inner, oc}, {1, inner}};
    const Arg dst{out.data(), {n, oh, ow, oc}, {oc * oh * ow, ow, 1, oh * ow}};
    const uint64_t grid =
        div_up(oc, Traits::kBlockM) * div_up(rows, Traits::kBlockN);

    if (bias) {
      auto bf16_fn = Traits::bias_bf16();
      auto fp16_fn = Traits::bias_fp16();
      if constexpr (Traits::kHasAlignedBias) {
        if (oh % 16 == 0 && ow % 16 == 0 && oc % 16 == 0 && w % 16 == 0 &&
            inner % 4 == 0) {
          bf16_fn = Traits::aligned_bias_bf16();
          fp16_fn = Traits::aligned_bias_fp16();
        }
      }
      launch_by_dtype<typename Traits::View>(
          bf16_fn, fp16_fn, x, grid, stream_,
          {patch, filt, Arg{bias->data(), {oc, rows}, {1, 0}}, Arg{&oc}, dst});
    } else {
      launch_by_dtype<typename Traits::View>(Traits::plain_bf16(),
                                             Traits::plain_fp16(), x, grid,
                                             stream_, {patch, filt, dst});
    }
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_CONVOLUTION_DISPATCH_H_
