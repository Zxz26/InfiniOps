#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GEMM_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GEMM_H_

#include <cstdint>
#include <optional>

#include "base/gemm.h"
#include "iluvatar_kernels.hpp"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kIluvatar, 9> : public Gemm {
 public:
  using Gemm::Gemm;
  using Gemm::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       Tensor y) {
    return supports(config, a, b, std::nullopt, std::nullopt, std::nullopt,
                    std::nullopt, std::nullopt, y);
  }

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const std::optional<Tensor> c, std::optional<float>,
                       std::optional<float> beta, std::optional<int> trans_a,
                       std::optional<int> trans_b, Tensor y) {
    if (GemmConfig::PrecisionFrom(config) !=
        GemmConfig::Fp32Precision::DefaultFast) {
      return false;
    }
    if (c.has_value() || beta.value_or(0.0f) != 0.0f) {
      return false;
    }
    if (static_cast<bool>(trans_a.value_or(0))) {
      return false;
    }
    if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2) {
      return false;
    }
    if (!triton_aot::all_on_device(Device::Type::kIluvatar, a, b, y) ||
        !triton_aot::all_same_dtype(a, b, y) ||
        !triton_aot::all_aligned_16(a, b, y)) {
      return false;
    }

    const bool tb = static_cast<bool>(trans_b.value_or(0));
    const int64_t m = triton_aot::dim(y, 0);
    const int64_t n = triton_aot::dim(y, 1);
    const int64_t k = triton_aot::dim(a, 1);
    if (triton_aot::dim(a, 0) != 1 || m != 1 || k < 1536 || k % 256 != 0 ||
        n < 256) {
      return false;
    }
    if (a.stride(1) != 1 || y.stride(1) != 1) {
      return false;
    }

    if (!tb) {
      if (triton_aot::dim(b, 0) != k || triton_aot::dim(b, 1) != n ||
          b.stride(0) != 1 || b.stride(1) < k || b.stride(1) % 16 != 0) {
        return false;
      }
    } else {
      if (triton_aot::dim(b, 0) != n || triton_aot::dim(b, 1) != k ||
          b.stride(1) != 1 || b.stride(0) < k || b.stride(0) % 16 != 0) {
        return false;
      }
    }
    return true;
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor>,
                  std::optional<float> alpha, std::optional<float>,
                  std::optional<int>, std::optional<int> trans_b,
                  Tensor y) const override {
    using View = ::ninetoothed::iluvatar::View;
    using Arg = triton_aot::TritonArg<View>;

    const bool tb = static_cast<bool>(trans_b.value_or(trans_b_));
    const int64_t n = triton_aot::dim(y, 1);
    const int64_t k = triton_aot::dim(a, 1);
    const int64_t w_s0 = tb ? b.stride(0) : b.stride(1);
    const float alpha_val = alpha.value_or(alpha_);

    triton_aot::launch_by_dtype<View>(
        ::ninetoothed::iluvatar::nt_iluvatar_gemv_1row_bf16,
        ::ninetoothed::iluvatar::nt_iluvatar_gemv_1row_fp16, a,
        static_cast<uint64_t>(n), stream_,
        {triton_aot::ptr_arg<View>(a.data()),
         triton_aot::ptr_arg<View>(b.data()),
         triton_aot::ptr_arg<View>(y.data()), Arg{&k}, Arg{&w_s0},
         Arg{&alpha_val}});
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GEMM_H_
