#pragma once

#include <cstdint>

#include "base/mul.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<Mul, Device::Type::kMetax, 9> : public Mul {
 public:
  using Mul::Mul;

  using Mul::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const Tensor other, Tensor out) {
    using namespace metax_nt;
    if (!is_compatible(input, other) || !is_compatible(input, out) ||
        input.shape() != other.shape() || input.shape() != out.shape() ||
        !is_aligned_16(input) || !is_aligned_16(other) || !is_aligned_16(out)) {
      return false;
    }
    const int64_t n = count(out);
    return n >= 2048 && n % 16 == 0;
  }

  static bool supports(const Tensor, const double, Tensor) { return false; }

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t n = count(out);
    const Arg a{input.data(), {n}, {1}};
    const Arg b{other.data(), {n}, {1}};
    const Arg dst{out.data(), {n}, {1}};
    launch_by_dtype(nt_metax_mul_bf16, nt_metax_mul_fp16, input,
                    div_up(n, 2048), stream_, {a, b, dst});
  }
};

}  // namespace infini::ops
