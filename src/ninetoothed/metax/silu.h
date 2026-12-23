#pragma once

#include <cstdint>

#include "base/silu.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<Silu, Device::Type::kMetax, 9> : public Silu {
 public:
  using Silu::Silu;

  using Silu::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, Tensor out) {
    using namespace metax_nt;
    if (!is_compatible(input, out) || input.shape() != out.shape() ||
        !is_aligned_16(input) || !is_aligned_16(out)) {
      return false;
    }
    const int64_t n = count(out);
    return n >= 2048 && n % 16 == 0;
  }

  void operator()(const Tensor input, Tensor out) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t n = count(out);
    const Arg src{input.data(), {n}, {1}};
    const Arg dst{out.data(), {n}, {1}};
    launch_by_dtype(nt_metax_silu_bf16, nt_metax_silu_fp16, input,
                    div_up(n, 2048), stream_, {src, dst});
  }
};

}  // namespace infini::ops
