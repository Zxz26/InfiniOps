#ifndef INFINI_OPS_NINETOOTHED_OPS_MUL_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_MUL_DISPATCH_H_

#include <cstdint>

#include "base/mul.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::triton_aot {

template <typename Backend>
class MulDispatch : public Mul {
 public:
  using Mul::Mul;
  using Mul::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const Tensor other, Tensor out) {
    if (!all_on_device(Backend::kDevice, input, other, out) ||
        !all_same_dtype(input, other, out) ||
        !all_contiguous(input, other, out) || input.shape() != other.shape() ||
        input.shape() != out.shape() || !all_aligned_16(input, other, out)) {
      return false;
    }
    const int64_t n = count(out);
    return n >= MinElementsPolicy<Backend>::kValue && n % 16 == 0;
  }

  static bool supports(const Tensor, const double, Tensor) { return false; }

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const int64_t n = count(out);
    const Arg a{input.data(), {n}, {1}};
    const Arg b{other.data(), {n}, {1}};
    const Arg dst{out.data(), {n}, {1}};
    launch_by_dtype<View>(Backend::kKernelBf16, Backend::kKernelFp16, input,
                          div_up(n, 2048), stream_, {a, b, dst});
  }
};

}  // namespace infini::ops::triton_aot

#endif  // INFINI_OPS_NINETOOTHED_OPS_MUL_DISPATCH_H_
