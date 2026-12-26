#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_GEMM_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_GEMM_H_

#include <cstddef>
#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/gemm/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreGemmTraits {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr bool kEnableSlot9 = true;
  static constexpr bool kEnableM1 = true;
  static constexpr bool kEnableMultiM = true;
  static constexpr int64_t kMinM = 1;
  static constexpr int64_t kMaxM = 16;
  static constexpr int64_t kMinK = 2048;
  static constexpr int64_t kBlockN = 64;

  static int64_t select_split_k(int64_t /*m*/, int64_t n, int64_t k) {
    return (k >= 8192 || n <= 8192) ? 8 : 4;
  }

  static float* scratch(void* stream, std::size_t needed_floats) {
    return static_cast<float*>(::ninetoothed::moore::moore_scratch(
        stream, needed_floats * sizeof(float)));
  }

  static ninetoothed::TritonKernelFn<View> split_bf16(bool s8) {
    return s8 ? ::ninetoothed::moore::nt_moore_gemm_split_s8_bf16
              : ::ninetoothed::moore::nt_moore_gemm_split_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> split_fp16(bool s8) {
    return s8 ? ::ninetoothed::moore::nt_moore_gemm_split_s8_fp16
              : ::ninetoothed::moore::nt_moore_gemm_split_s4_fp16;
  }
  static ninetoothed::TritonKernelFn<View> reduce_bf16(bool s8) {
    return s8 ? ::ninetoothed::moore::nt_moore_gemm_reduce_s8_bf16
              : ::ninetoothed::moore::nt_moore_gemm_reduce_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> reduce_fp16(bool s8) {
    return s8 ? ::ninetoothed::moore::nt_moore_gemm_reduce_s8_fp16
              : ::ninetoothed::moore::nt_moore_gemm_reduce_s4_fp16;
  }
};

}  // namespace detail

template <>
class Operator<Gemm, Device::Type::kMoore, 9>
    : public ninetoothed::GemmDispatch<detail::MooreGemmTraits> {
 public:
  using GemmDispatch::GemmDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_GEMM_H_
