#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_GEMM_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_GEMM_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "base/gemm.h"
#include "moore_kernels.hpp"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMoore, 9> : public Gemm {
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
    using namespace ninetoothed;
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
    if (!all_on_device(Device::Type::kMoore, a, b, y) ||
        !all_same_dtype(a, b, y) || !all_aligned_16(a, b, y)) {
      return false;
    }

    const bool tb = static_cast<bool>(trans_b.value_or(0));
    const int64_t m = dim(y, 0);
    const int64_t n = dim(y, 1);
    const int64_t k = dim(a, 1);
    if (dim(a, 0) != m || m != 1 || k < kMinK || k > kMaxK || n < kMinN ||
        k % 16 != 0) {
      return false;
    }
    if (a.stride(1) != 1 || y.stride(1) != 1) {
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
    using namespace ninetoothed;
    using View = ::ninetoothed::moore::View;
    using Arg = TritonArg<View>;

    const bool tb = static_cast<bool>(trans_b.value_or(trans_b_));
    const int64_t n = dim(y, 1);
    const int64_t k = dim(a, 1);
    const int64_t w_s0 = tb ? b.stride(0) : b.stride(1);
    const float alpha_val = alpha.value_or(alpha_);

    if (k <= kBlockK) {
      launch_by_dtype<View>(
          ::ninetoothed::moore::nt_moore_gemv_1stage_bf16,
          ::ninetoothed::moore::nt_moore_gemv_1stage_fp16, a,
          static_cast<uint64_t>(n), stream_,
          {Arg{a.data(), {n, k}, {0, 1}}, Arg{b.data(), {n, k}, {w_s0, 1}},
           Arg{&alpha_val}, Arg{y.data(), {n, 1}, {1, 1}}});
      return;
    }

    const int64_t splits = div_up(k, kBlockK);
    float* partial = static_cast<float*>(::ninetoothed::moore::moore_scratch(
        stream_, static_cast<std::size_t>(n * splits) * sizeof(float)));
    const auto* a_bytes = static_cast<const uint8_t*>(a.data());
    const auto* b_bytes = static_cast<const uint8_t*>(b.data());
    for (int64_t s = 0; s < splits; ++s) {
      const int64_t k_off = s * kBlockK;
      const int64_t k_len = std::min(kBlockK, k - k_off);
      const std::size_t byte_off = static_cast<std::size_t>(k_off) * 2;
      launch_by_dtype<View>(::ninetoothed::moore::nt_moore_gemv_splitk_s1_bf16,
                            ::ninetoothed::moore::nt_moore_gemv_splitk_s1_fp16,
                            a, static_cast<uint64_t>(n), stream_,
                            {Arg{a_bytes + byte_off, {n, k_len}, {0, 1}},
                             Arg{b_bytes + byte_off, {n, k_len}, {w_s0, 1}},
                             Arg{partial + s, {n, 1}, {splits, 1}}});
    }
    launch_by_dtype<View>(::ninetoothed::moore::nt_moore_gemv_splitk_s2_bf16,
                          ::ninetoothed::moore::nt_moore_gemv_splitk_s2_fp16, a,
                          static_cast<uint64_t>(n), stream_,
                          {Arg{partial, {n, splits}, {splits, 1}},
                           Arg{&alpha_val}, Arg{y.data(), {n, 1}, {1, 1}}});
  }

 private:
  static constexpr int64_t kBlockK = 4096;
  static constexpr int64_t kMaxSplits = 16;
  static constexpr int64_t kMaxK = kBlockK * kMaxSplits;
  static constexpr int64_t kMinK = 1024;
  static constexpr int64_t kMinN = 16;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_GEMM_H_
