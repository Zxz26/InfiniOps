#pragma once

#include "base/silu_and_mul.h"
#include "ninetoothed/nvidia/views.hpp"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kNvidia, 9> : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;
  using SiluAndMul::operator();

  static bool supports(const Tensor input, Tensor out) {
    using namespace nvidia_nt;
    if (input.ndim() < 2 || input.ndim() != out.ndim() ||
        !is_compatible(input, out) || !is_aligned_16(input) ||
        !is_aligned_16(out)) {
      return false;
    }
    for (std::size_t axis = 0; axis + 1 < input.ndim(); ++axis) {
      if (input.size(axis) != out.size(axis)) {
        return false;
      }
    }

    const int64_t half_width = dim(out, -1);
    if (half_width < 1024 || half_width % 16 != 0 ||
        dim(input, -1) != 2 * half_width) {
      return false;
    }
    const int64_t rows = count(out) / half_width;
    return (rows >= 32 || (rows == 16 && half_width >= 16384)) &&
           count(input) <= 2147475456;
  }

  void operator()(const Tensor input, Tensor out) const override {
    using namespace nvidia_nt;
    using namespace ::ninetoothed::nvidia;

    const int64_t half_width = dim(out, -1);
    const int64_t rows = count(out) / half_width;
    const uint64_t grid =
        static_cast<uint64_t>(rows) * div_up(half_width, 2048);
    launch_by_dtype(nt_nvidia_silu_and_mul_bf16, nt_nvidia_silu_and_mul_fp16,
                    input, grid, stream_,
                    {Arg{input.data(), {rows, half_width}, {0, 0}},
                     Arg{&half_width},
                     Arg{out.data(), {rows, half_width}, {half_width, 1}}});
  }
};

}  // namespace infini::ops
