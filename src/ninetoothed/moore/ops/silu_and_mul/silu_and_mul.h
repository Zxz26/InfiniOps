#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_SILU_AND_MUL_SILU_AND_MUL_H_

#include <cstddef>
#include <cstdint>

#include "base/silu_and_mul.h"
#include "moore_kernels.hpp"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kMoore, 9> : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;
  using SiluAndMul::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, Tensor out) {
    using namespace triton_aot;
    if (input.ndim() < 2 || input.ndim() != out.ndim() ||
        !all_on_device(Device::Type::kMoore, input, out) ||
        !all_same_dtype(input, out) || !all_contiguous(input, out) ||
        !all_aligned_16(input, out)) {
      return false;
    }
    const int64_t hidden = dim(out, -1);
    if (hidden < 1024 || hidden % 16 != 0 || dim(input, -1) != 2 * hidden) {
      return false;
    }
    for (std::size_t i = 0; i + 1 < out.ndim(); ++i) {
      if (input.size(i) != out.size(i)) {
        return false;
      }
    }
    return count(out) >= 16 * hidden;
  }

  void operator()(const Tensor input, Tensor out) const override {
    using namespace triton_aot;
    using View = ::ninetoothed::moore::View;
    using Arg = TritonArg<View>;

    const int64_t hidden = dim(out, -1);
    const int64_t rows = count(out) / hidden;
    const uint64_t grid = static_cast<uint64_t>(rows) * div_up(hidden, 1024);

    launch_by_dtype<View>(
        ::ninetoothed::moore::nt_moore_silu_and_mul_ptr2d_bf16,
        ::ninetoothed::moore::nt_moore_silu_and_mul_ptr2d_fp16, input, grid,
        stream_,
        {ptr_arg<View>(input.data()), ptr_arg<View>(out.data()), Arg{&rows},
         Arg{&hidden}});
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_SILU_AND_MUL_SILU_AND_MUL_H_
