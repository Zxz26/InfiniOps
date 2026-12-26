#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_GEMM_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_GEMM_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/gemm/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonGemmBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  // BW1000: use split-K for wide MLP GEMV; rocBLAS wins for M=16 and lm_head.
  static constexpr int64_t kMaxM = 1;
  static constexpr int64_t kMinK = 5120;
  static constexpr int64_t kMinN = 8192;
  static constexpr int64_t kMaxN = 17408;
  using View = ::ninetoothed::hygon::View;
  static constexpr auto kGemv4Bf16 =
      ::ninetoothed::hygon::nt_hygon_gemv_splitk_s4_bf16;
  static constexpr auto kGemv4Fp16 =
      ::ninetoothed::hygon::nt_hygon_gemv_splitk_s4_fp16;
  static constexpr auto kGemv8Bf16 =
      ::ninetoothed::hygon::nt_hygon_gemv_splitk_s8_bf16;
  static constexpr auto kGemv8Fp16 =
      ::ninetoothed::hygon::nt_hygon_gemv_splitk_s8_fp16;
  static constexpr auto kSkinny4Bf16 =
      ::ninetoothed::hygon::nt_hygon_skinny_gemm_splitk_s4_bf16;
  static constexpr auto kSkinny4Fp16 =
      ::ninetoothed::hygon::nt_hygon_skinny_gemm_splitk_s4_fp16;
  static constexpr auto kSkinny8Bf16 =
      ::ninetoothed::hygon::nt_hygon_skinny_gemm_splitk_s8_bf16;
  static constexpr auto kSkinny8Fp16 =
      ::ninetoothed::hygon::nt_hygon_skinny_gemm_splitk_s8_fp16;
  static constexpr auto kReduce4Bf16 =
      ::ninetoothed::hygon::nt_hygon_gemm_reduce_s4_bf16;
  static constexpr auto kReduce4Fp16 =
      ::ninetoothed::hygon::nt_hygon_gemm_reduce_s4_fp16;
  static constexpr auto kReduce8Bf16 =
      ::ninetoothed::hygon::nt_hygon_gemm_reduce_s8_bf16;
  static constexpr auto kReduce8Fp16 =
      ::ninetoothed::hygon::nt_hygon_gemm_reduce_s8_fp16;

  static int64_t split_count(int64_t, int64_t n, int64_t k) {
    return (n < 16384 && k >= 2048) ? 8 : 4;
  }

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::hygon::hygon_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<Gemm, Device::Type::kHygon, 9>
    : public triton_aot::GemmDispatch<detail::HygonGemmBackend> {
 public:
  using GemmDispatch::GemmDispatch;

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       Tensor y) {
    return GemmDispatch::supports(config, a, b, y) &&
           y.size(1) <= detail::HygonGemmBackend::kMaxN;
  }

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const std::optional<Tensor> c,
                       std::optional<float> alpha, std::optional<float> beta,
                       std::optional<int> trans_a, std::optional<int> trans_b,
                       Tensor y) {
    return GemmDispatch::supports(config, a, b, c, alpha, beta, trans_a,
                                  trans_b, y) &&
           y.size(1) <= detail::HygonGemmBackend::kMaxN;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_GEMM_H_
