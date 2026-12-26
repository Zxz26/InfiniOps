#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_H_

#include <cstddef>
#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/gemm/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreGemmBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  static constexpr int64_t kMaxM = 16;
  static constexpr int64_t kMinK = 1024;
  static constexpr int64_t kMinN = 256;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kGemv4Bf16 =
      ::ninetoothed::moore::nt_moore_gemv_splitk_s4_bf16;
  static constexpr auto kGemv4Fp16 =
      ::ninetoothed::moore::nt_moore_gemv_splitk_s4_fp16;
  static constexpr auto kGemv8Bf16 =
      ::ninetoothed::moore::nt_moore_gemv_splitk_s8_bf16;
  static constexpr auto kGemv8Fp16 =
      ::ninetoothed::moore::nt_moore_gemv_splitk_s8_fp16;
  static constexpr auto kSkinny4Bf16 =
      ::ninetoothed::moore::nt_moore_skinny_gemm_splitk_s4_bf16;
  static constexpr auto kSkinny4Fp16 =
      ::ninetoothed::moore::nt_moore_skinny_gemm_splitk_s4_fp16;
  static constexpr auto kSkinny8Bf16 =
      ::ninetoothed::moore::nt_moore_skinny_gemm_splitk_s8_bf16;
  static constexpr auto kSkinny8Fp16 =
      ::ninetoothed::moore::nt_moore_skinny_gemm_splitk_s8_fp16;
  static constexpr auto kReduce4Bf16 =
      ::ninetoothed::moore::nt_moore_gemm_reduce_s4_bf16;
  static constexpr auto kReduce4Fp16 =
      ::ninetoothed::moore::nt_moore_gemm_reduce_s4_fp16;
  static constexpr auto kReduce8Bf16 =
      ::ninetoothed::moore::nt_moore_gemm_reduce_s8_bf16;
  static constexpr auto kReduce8Fp16 =
      ::ninetoothed::moore::nt_moore_gemm_reduce_s8_fp16;

  static int64_t split_count(int64_t, int64_t n, int64_t k) {
    return (n < 16384 && k >= 2048) ? 8 : 4;
  }

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::moore::moore_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<Gemm, Device::Type::kMoore, 9>
    : public triton_aot::GemmDispatch<detail::MooreGemmBackend> {
 public:
  using GemmDispatch::GemmDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_H_
