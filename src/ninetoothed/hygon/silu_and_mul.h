#pragma once

#include <cstdint>

#include "base/silu_and_mul.h"
#include "ninetoothed/hygon/views.hpp"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kHygon, 9> : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;

  using SiluAndMul::operator();

  static bool supports(const Tensor input, Tensor out) {
    using namespace hygon_nt;
    if (input.ndim() < 2 || input.ndim() != out.ndim() ||
        !is_compatible(input, out) || !is_aligned_16(input) ||
        !is_aligned_16(out)) {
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

    const int64_t rows = count(out) / hidden;
    return rows >= 32;
  }

  void operator()(const Tensor input, Tensor out) const override {
    using namespace hygon_nt;
    using namespace ::ninetoothed::hygon;

    const int64_t hidden = dim(out, -1);
    const int64_t rows = count(out) / hidden;
    const auto* base = static_cast<const uint8_t*>(input.data());
    const Arg gate{base, {rows, hidden}, {2 * hidden, 1}};
    const Arg up{base + hidden * 2, {rows, hidden}, {2 * hidden, 1}};
    const Arg dst{out.data(), {rows, hidden}, {hidden, 1}};
    const uint64_t grid_x = static_cast<uint64_t>(rows) *
                            ((static_cast<uint64_t>(hidden) + 4095) / 4096);
    launch_by_dtype(nt_hygon_silu_and_mul_bf16, nt_hygon_silu_and_mul_fp16,
                    input, grid_x, stream_, {gate, up, dst});
  }
};

}  // namespace infini::ops
