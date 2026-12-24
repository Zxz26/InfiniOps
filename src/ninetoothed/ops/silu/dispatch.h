#ifndef INFINI_OPS_NINETOOTHED_OPS_SILU_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_SILU_DISPATCH_H_

#include <cstdint>

#include "base/silu.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::triton_aot {

template <typename Backend>
class SiluDispatch : public Silu {
 public:
  using Silu::Silu;
  using Silu::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, Tensor out) {
    if (!all_on_device(Backend::kDevice, input, out) ||
        !all_same_dtype(input, out) || !all_contiguous(input, out) ||
        input.shape() != out.shape() || !all_aligned_16(input, out)) {
      return false;
    }
    const int64_t n = count(out);
    return n >= MinElementsPolicy<Backend>::kValue && n % 16 == 0;
  }

  void operator()(const Tensor input, Tensor out) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t n = count(out);
    const Arg src{input.data(), {n}, {1}};
    const Arg dst{out.data(), {n}, {1}};
    launch_by_dtype<View>(Backend::kKernelBf16, Backend::kKernelFp16, input,
                          div_up(n, 2048), stream_, {src, dst});
  }
};

}  // namespace infini::ops::triton_aot

#endif  // INFINI_OPS_NINETOOTHED_OPS_SILU_DISPATCH_H_
