#ifndef INFINI_OPS_NINETOOTHED_OPS_GEMM_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_GEMM_DISPATCH_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "base/gemm.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

template <typename Traits>
class GemmDispatch : public Gemm {
 public:
  using Gemm::Gemm;

  using Gemm::operator();

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const std::optional<Tensor> c,
                       std::optional<float> /*alpha*/,
                       std::optional<float> beta, std::optional<int> trans_a,
                       std::optional<int> trans_b, Tensor y) {
    if constexpr (!Traits::kEnableSlot9) {
      return false;
    }
    if (GemmConfig::PrecisionFrom(config) !=
        GemmConfig::Fp32Precision::DefaultFast) {
      return false;
    }
    if (c || (beta && *beta != 0.0f) || trans_a.value_or(0) != 0) {
      return false;
    }
    if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
        !all_on_device(Traits::kDevice, a, b, y) || !all_same_dtype(a, b, y) ||
        !all_aligned_16(a, b, y) || !all_contiguous(a, y)) {
      return false;
    }

    const int64_t m = dim(y, 0);
    const int64_t n = dim(y, 1);
    const int64_t k = dim(a, 1);
    if (dim(a, 0) != m || m < Traits::kMinM || m > Traits::kMaxM) {
      return false;
    }
    if (m == 1) {
      if constexpr (!Traits::kEnableM1) {
        return false;
      }
    } else {
      if constexpr (!Traits::kEnableMultiM) {
        return false;
      }
    }
    if (k < Traits::kMinK || k % 64 != 0 || n < 64 || n % 64 != 0) {
      return false;
    }

    const bool tb = trans_b.value_or(0) != 0;
    if (!tb) {
      // InfiniLM dense_projection permutes contiguous [N, K] weights to a
      // [K, N] view with strides [1, K], keeping K contiguous in memory.
      return dim(b, 0) == k && dim(b, 1) == n && b.stride(0) == 1 &&
             b.stride(1) == k;
    }
    return dim(b, 0) == n && dim(b, 1) == k && b.stride(0) == k &&
           b.stride(1) == 1;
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
    using Arg = TritonArg<typename Traits::View>;

    const int64_t m = dim(y, 0);
    const int64_t n = dim(y, 1);
    const int64_t k = dim(a, 1);
    const float alpha_val = alpha.value_or(alpha_);
    const int64_t split_k = Traits::select_split_k(m, n, k);
    const bool use_s8 = (split_k == 8);
    const int64_t total = m * n;

    float* partial =
        Traits::scratch(stream_, static_cast<std::size_t>(split_k * total));

    const uint64_t stage1_grid =
        static_cast<uint64_t>(split_k * (n / Traits::kBlockN));
    const Arg a_view{a.data(), {split_k, n, m}, {0, 0, 0}};
    const Arg b_view{b.data(), {split_k, n, m}, {0, 0, 0}};
    // Logical [split_k, n, m] with strides [m * n, 1, n] writes directly into
    // contiguous [split_k, m, n] layout for vectorized Stage 2 reduction.
    const Arg part_stage1{partial, {split_k, n, m}, {total, 1, n}};

    launch_by_dtype<typename Traits::View>(
        Traits::split_bf16(use_s8), Traits::split_fp16(use_s8), a, stage1_grid,
        stream_, {a_view, b_view, Arg{&m}, Arg{&k}, Arg{&n}, part_stage1});

    const uint64_t stage2_grid = static_cast<uint64_t>(total / 64);
    launch_by_dtype<typename Traits::View>(
        Traits::reduce_bf16(use_s8), Traits::reduce_fp16(use_s8), a,
        stage2_grid, stream_,
        {Arg{partial, {total}, {0}}, Arg{&total}, Arg{&alpha_val},
         Arg{y.data(), {total}, {1}}});
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_GEMM_DISPATCH_H_
