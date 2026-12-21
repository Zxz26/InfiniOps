#pragma once

#include <string>

#include "base/gelu.h"
#include "ninetoothed/iluvatar/views.hpp"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kIluvatar, 9> : public Gelu {
 public:
  using Gelu::Gelu;

  using Gelu::operator();

  static bool supports(Tensor x, const std::string mode, Tensor out) {
    using namespace iluvatar_nt;
    return x.ndim() > 0 && count(x) >= 131072 && compatible(x, out) &&
           x.shape() == out.shape() && mode == "none";
  }

  void operator()(Tensor x, const std::string /*mode*/,
                  Tensor out) const override {
    using namespace iluvatar_nt;
    run(nt_iluvatar_gelu_bf16, nt_iluvatar_gelu_fp16, x,
        div_up(static_cast<uint64_t>(count(x)), 1024), stream_,
        {flat(x), flat(out)});
  }
};

}  // namespace infini::ops
