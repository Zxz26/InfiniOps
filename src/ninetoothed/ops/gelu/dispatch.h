#ifndef INFINI_OPS_NINETOOTHED_OPS_GELU_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_GELU_DISPATCH_H_

#include <cstdint>
#include <string>

#include "base/gelu.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

enum class GeluDiv16 {
  kNone,
  kWidth,
  kTotal,
};

template <typename Traits>
class GeluDispatch : public Gelu {
 public:
  using Gelu::Gelu;

  using Gelu::operator();

  static bool supports(const Tensor input, const std::string approximate,
                       Tensor out) {
    const bool mode_ok = approximate == "none" ||
                         (Traits::kSupportTanh && approximate == "tanh");
    if (!mode_ok || input.ndim() == 0 || input.shape() != out.shape() ||
        !all_on_device(Traits::kDevice, input, out) ||
        !all_same_dtype(input, out) || !all_contiguous(input, out) ||
        !all_aligned_16(input, out)) {
      return false;
    }

    const int64_t total = count(input);
    if (total < Traits::kMinTotal) {
      return false;
    }
    if constexpr (Traits::kMaxTotal > 0) {
      if (total > Traits::kMaxTotal) {
        return false;
      }
    }
    if constexpr (Traits::kDiv16 == GeluDiv16::kWidth) {
      return dim(input, -1) % 16 == 0;
    } else if constexpr (Traits::kDiv16 == GeluDiv16::kTotal) {
      return total % 16 == 0;
    } else {
      return true;
    }
  }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    using Arg = TritonArg<typename Traits::View>;

    const int64_t total = count(input);
    auto bf16_fn = Traits::none_bf16();
    auto fp16_fn = Traits::none_fp16();
    if constexpr (Traits::kSupportTanh) {
      if (approximate == "tanh") {
        bf16_fn = Traits::tanh_bf16();
        fp16_fn = Traits::tanh_fp16();
      }
    }
    launch_by_dtype<typename Traits::View>(
        bf16_fn, fp16_fn, input, div_up(total, Traits::kBlock), stream_,
        {Arg{input.data(), {total}, {1}}, Arg{out.data(), {total}, {1}}});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_GELU_DISPATCH_H_
