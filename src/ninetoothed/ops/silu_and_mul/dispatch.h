#ifndef INFINI_OPS_NINETOOTHED_OPS_SILU_AND_MUL_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_SILU_AND_MUL_DISPATCH_H_

#include <cstddef>
#include <cstdint>

#include "base/silu_and_mul.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::triton_aot {

template <typename Backend>
class SiluAndMulDispatch : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;
  using SiluAndMul::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, Tensor out) {
    if (input.ndim() < 2 || input.ndim() != out.ndim() ||
        !all_on_device(Backend::kDevice, input, out) ||
        !all_same_dtype(input, out) || !all_contiguous(input, out) ||
        !all_aligned_16(input, out)) {
      return false;
    }
    const int64_t hidden = dim(out, -1);
    if (hidden < 2048 || hidden % 16 != 0 || dim(input, -1) != 2 * hidden) {
      return false;
    }
    for (std::size_t i = 0; i + 1 < out.ndim(); ++i) {
      if (input.size(i) != out.size(i)) {
        return false;
      }
    }
    return count(out) / hidden >= MinRowsPolicy<Backend>::kValue;
  }

  void operator()(const Tensor input, Tensor out) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t hidden = dim(out, -1);
    const int64_t rows = count(out) / hidden;
    const auto* base = static_cast<const uint8_t*>(input.data());
    const Arg gate{base, {rows, hidden}, {2 * hidden, 1}};
    const Arg up{base + hidden * 2, {rows, hidden}, {2 * hidden, 1}};
    const Arg dst{out.data(), {rows, hidden}, {hidden, 1}};
    const uint64_t grid = static_cast<uint64_t>(rows) * div_up(hidden, 2048);

    launch_by_dtype<View>(Backend::kKernelBf16, Backend::kKernelFp16, input,
                          grid, stream_, {gate, up, dst});
  }
};

}  // namespace infini::ops::triton_aot

#endif  // INFINI_OPS_NINETOOTHED_OPS_SILU_AND_MUL_DISPATCH_H_
