#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_GEMM_GEMM_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_GEMM_GEMM_H_

#include <cstdint>
#include <optional>

#include "base/gemm.h"
#include "hygon_kernels.hpp"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kHygon, 9> : public Gemm {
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
        !ninetoothed::all_on_device(Device::Type::kHygon, a, b, y) ||
        !ninetoothed::all_same_dtype(a, b, y) ||
        !ninetoothed::all_aligned_16(a, b, y) ||
        !ninetoothed::all_contiguous(a, y)) {
      return false;
    }

    const int64_t m = ninetoothed::dim(y, 0);
    const int64_t n = ninetoothed::dim(y, 1);
    const int64_t k = ninetoothed::dim(a, 1);
    if (ninetoothed::dim(a, 0) != m || k < 2048 ||
        !is_row_major_n_by_k(b, n, k, trans_b.value_or(0))) {
      return false;
    }
    if (m == 1) {
      return n >= 16384 && (k % 512) == 0 &&
             ninetoothed::is_bf16_or_fp16(a.dtype());
    }
    if (m >= 2 && m <= 16) {
      return a.dtype() == DataType::kBFloat16 && n >= 65536 && (n % 64) != 0 &&
             (k % 256) == 0;
    }
    return false;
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
    using View = ::ninetoothed::hygon::View;
    using Arg = ninetoothed::TritonArg<View>;

    const int64_t m = ninetoothed::dim(y, 0);
    const int64_t n = ninetoothed::dim(y, 1);
    const int64_t k = ninetoothed::dim(a, 1);
    const float alpha_val = alpha.value_or(alpha_);

    if (m == 1) {
      const int64_t k_tiles = k / 512;
      const uint64_t grid = static_cast<uint64_t>((n + 7) / 8);
      ninetoothed::launch_by_dtype<View>(
          ::ninetoothed::hygon::nt_hygon_gemv_wide_bf16,
          ::ninetoothed::hygon::nt_hygon_gemv_wide_fp16, a, grid, stream_,
          {Arg{a.data(), {1, n, 1}, {0, 0, 0}},
           Arg{b.data(), {1, n, 1}, {0, 0, 0}}, Arg{&n}, Arg{&k_tiles},
           Arg{&alpha_val}, Arg{y.data(), {1, n, 1}, {0, 1, 1}}});
      return;
    }

    const int64_t k_tiles = k / 256;
    const uint64_t grid = static_cast<uint64_t>((n + 63) / 64);
    ninetoothed::launch_by_dtype<View>(
        ::ninetoothed::hygon::nt_hygon_skinny_wide_bf16,
        ::ninetoothed::hygon::nt_hygon_skinny_wide_bf16, a, grid, stream_,
        {Arg{a.data(), {1, n, m}, {0, 0, 0}},
         Arg{b.data(), {1, n, m}, {0, 0, 0}}, Arg{&m}, Arg{&n}, Arg{&k_tiles},
         Arg{&alpha_val}, Arg{y.data(), {1, n, m}, {0, 1, n}}});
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

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_GEMM_GEMM_H_
