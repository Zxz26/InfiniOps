#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GEMM_GEMM_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GEMM_GEMM_H_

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

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const std::optional<Tensor> c,
                       std::optional<float> /*alpha*/,
                       std::optional<float> beta, std::optional<int> trans_a,
                       std::optional<int> trans_b, Tensor y) {
    if (GemmConfig::PrecisionFrom(config) !=
        GemmConfig::Fp32Precision::DefaultFast) {
      return false;
    }
    if (c || (beta && *beta != 0.0f) || trans_a.value_or(0) != 0) {
      return false;
    }
    if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
        !ninetoothed::all_on_device(Device::Type::kIluvatar, a, b, y) ||
        !ninetoothed::all_same_dtype(a, b, y) ||
        !ninetoothed::all_aligned_16(a, b, y) ||
        !ninetoothed::all_contiguous(a, y)) {
      return false;
    }

    const int64_t m = ninetoothed::dim(y, 0);
    const int64_t n = ninetoothed::dim(y, 1);
    const int64_t k = ninetoothed::dim(a, 1);
    if (m != 1 || n <= 0 || k < 8192 || (k % 256) != 0) {
      return false;
    }
    if (ninetoothed::dim(a, 0) != m ||
        !is_row_major_n_by_k(b, n, k, trans_b.value_or(0))) {
      return false;
    }
    return ninetoothed::is_bf16_or_fp16(a.dtype());
  }

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       Tensor y) {
    return supports(config, a, b, std::nullopt, std::nullopt, std::nullopt,
                    std::nullopt, std::nullopt, y);
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor>,
                  std::optional<float> alpha, std::optional<float>,
                  std::optional<int>, std::optional<int>,
                  Tensor y) const override {
    using View = ::ninetoothed::iluvatar::View;
    using Arg = ninetoothed::TritonArg<View>;
    const int64_t n = ninetoothed::dim(y, 1);
    const int64_t k = ninetoothed::dim(a, 1);
    const float alpha_val = alpha.value_or(alpha_);

    ninetoothed::launch_by_dtype<View>(
        ::ninetoothed::iluvatar::nt_iluvatar_gemv_1row_bf16,
        ::ninetoothed::iluvatar::nt_iluvatar_gemv_1row_fp16, a,
        static_cast<uint64_t>(n), stream_,
        {Arg{a.data(), {n, k}, {0, 1}}, Arg{b.data(), {n, k}, {k, 1}},
         Arg{&alpha_val}, Arg{y.data(), {n, 1}, {1, 1}}});
  }

 private:
  static bool is_row_major_n_by_k(const Tensor b, int64_t n, int64_t k,
                                  int trans_b) {
    if (trans_b != 0) {
      return ninetoothed::dim(b, 0) == n && ninetoothed::dim(b, 1) == k &&
             b.stride(0) == k && b.stride(1) == 1;
    }
    return ninetoothed::dim(b, 0) == k && ninetoothed::dim(b, 1) == n &&
           b.stride(0) == 1 && b.stride(1) == k;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GEMM_GEMM_H_
