#pragma once

#include <string>

#include "base/gelu.h"
#include "ninetoothed/metax/views.hpp"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kMetax, 9> : public Gelu {
 public:
  using Gelu::Gelu;
  using Gelu::operator();

  static bool supports(const Tensor input, const std::string approximate,
                       Tensor out) {
    using namespace metax_nt;
    if ((approximate != "none" && approximate != "tanh") || input.ndim() == 0 ||
        input.shape() != out.shape() || !is_compatible(input, out) ||
        !is_aligned_16(input) || !is_aligned_16(out)) {
      return false;
    }
    const int64_t total = count(input);
    return dim(input, -1) % 16 == 0 && total >= 16384 && total <= 2147475456;
  }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    using namespace metax_nt;
    using namespace ::ninetoothed::metax;

    const int64_t total = count(input);
    const bool is_tanh = approximate == "tanh";
    launch_by_dtype(is_tanh ? nt_metax_gelu_tanh_bf16 : nt_metax_gelu_none_bf16,
                    is_tanh ? nt_metax_gelu_tanh_fp16 : nt_metax_gelu_none_fp16,
                    input, div_up(total, 2048), stream_,
                    {Arg{input.data(), {total}, {1}},
                     Arg{out.data(), {total}, {1}}});
  }
};

}  // namespace infini::ops
