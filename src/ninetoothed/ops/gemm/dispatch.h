#ifndef INFINI_OPS_NINETOOTHED_OPS_GEMM_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_GEMM_DISPATCH_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "base/gemm.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::triton_aot {

template <typename Backend>
class GemmDispatch : public Gemm {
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
    if (!all_on_device(Backend::kDevice, a, b, y) || !all_same_dtype(a, b, y) ||
        !all_aligned_16(a, b, y)) {
      return false;
    }

    const bool tb = static_cast<bool>(trans_b.value_or(0));
    const int64_t m = dim(y, 0);
    const int64_t n = dim(y, 1);
    const int64_t k = dim(a, 1);
    if (dim(a, 0) != m || m < 1 || m > Backend::kMaxM || k < Backend::kMinK ||
        n < Backend::kMinN || k % 16 != 0 || n % 16 != 0) {
      return false;
    }
    if (a.stride(1) != 1 || a.stride(0) < k || a.stride(0) % 16 != 0 ||
        y.stride(1) != 1 || y.stride(0) < n || y.stride(0) % 16 != 0) {
      return false;
    }

    if (!tb) {
      if (dim(b, 0) != k || dim(b, 1) != n || b.stride(0) != 1 ||
          b.stride(1) < k || b.stride(1) % 16 != 0) {
        return false;
      }
    } else {
      if (dim(b, 0) != n || dim(b, 1) != k || b.stride(1) != 1 ||
          b.stride(0) < k || b.stride(0) % 16 != 0) {
        return false;
      }
    }
    return true;
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor>,
                  std::optional<float> alpha, std::optional<float>,
                  std::optional<int>, std::optional<int> trans_b,
                  Tensor y) const override {
    using View = typename Backend::View;
    using Arg = TritonArg<View>;

    const bool tb = static_cast<bool>(trans_b.value_or(trans_b_));
    const int64_t m = dim(y, 0);
    const int64_t n = dim(y, 1);
    const int64_t k = dim(a, 1);
    const int64_t a_s0 = a.stride(0);
    const int64_t w_s0 = tb ? b.stride(0) : b.stride(1);
    const int64_t y_s0 = y.stride(0);
    const float alpha_val = alpha.value_or(alpha_);

    const int64_t splits = Backend::split_count(m, n, k);
    const bool use_s8 = (splits == 8);

    const std::size_t partial_bytes = align_up(
        static_cast<std::size_t>(splits) * static_cast<std::size_t>(m) *
        static_cast<std::size_t>(n) * sizeof(float));
    auto* partial =
        static_cast<float*>(Backend::scratch(stream_, partial_bytes));

    if (m == 1) {
      const uint64_t grid = div_up(n, 16) * static_cast<uint64_t>(splits);
      const auto k_bf16 = use_s8 ? Backend::kGemv8Bf16 : Backend::kGemv4Bf16;
      const auto k_fp16 = use_s8 ? Backend::kGemv8Fp16 : Backend::kGemv4Fp16;
      launch_by_dtype<View>(
          k_bf16, k_fp16, a, grid, stream_,
          {ptr_arg<View>(a.data()), ptr_arg<View>(b.data()),
           ptr_arg<View>(partial), Arg{&n}, Arg{&k}, Arg{&w_s0}});
    } else {
      const uint64_t grid = div_up(n, 64) * static_cast<uint64_t>(splits);
      const auto k_bf16 =
          use_s8 ? Backend::kSkinny8Bf16 : Backend::kSkinny4Bf16;
      const auto k_fp16 =
          use_s8 ? Backend::kSkinny8Fp16 : Backend::kSkinny4Fp16;
      launch_by_dtype<View>(k_bf16, k_fp16, a, grid, stream_,
                            {ptr_arg<View>(a.data()), ptr_arg<View>(b.data()),
                             ptr_arg<View>(partial), Arg{&m}, Arg{&n}, Arg{&k},
                             Arg{&a_s0}, Arg{&w_s0}});
    }

    const uint64_t reduce_grid = static_cast<uint64_t>(m) * div_up(n, 256);
    const auto r_bf16 = use_s8 ? Backend::kReduce8Bf16 : Backend::kReduce4Bf16;
    const auto r_fp16 = use_s8 ? Backend::kReduce8Fp16 : Backend::kReduce4Fp16;
    launch_by_dtype<View>(r_bf16, r_fp16, a, reduce_grid, stream_,
                          {ptr_arg<View>(partial), ptr_arg<View>(y.data()),
                           Arg{&m}, Arg{&n}, Arg{&y_s0}, Arg{&alpha_val}});
  }
};

}  // namespace infini::ops::triton_aot

#endif  // INFINI_OPS_NINETOOTHED_OPS_GEMM_DISPATCH_H_
