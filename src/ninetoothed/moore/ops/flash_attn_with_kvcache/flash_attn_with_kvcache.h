#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_WITH_KVCACHE_H_

#include <cstddef>
#include <cstdint>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/flash_attn_with_kvcache/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreFlashAttnWithKvcacheBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  static constexpr bool kEnableVisionHd72 = true;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kSplit4Bf16 =
      ::ninetoothed::moore::nt_moore_decode_split_hd256_s4_bf16;
  static constexpr auto kSplit4Fp16 =
      ::ninetoothed::moore::nt_moore_decode_split_hd256_s4_fp16;
  static constexpr auto kSplit8Bf16 =
      ::ninetoothed::moore::nt_moore_decode_split_hd256_s8_bf16;
  static constexpr auto kSplit8Fp16 =
      ::ninetoothed::moore::nt_moore_decode_split_hd256_s8_fp16;
  static constexpr auto kSplit16Bf16 =
      ::ninetoothed::moore::nt_moore_decode_split_hd256_s16_bf16;
  static constexpr auto kSplit16Fp16 =
      ::ninetoothed::moore::nt_moore_decode_split_hd256_s16_fp16;
  static constexpr auto kMerge4Bf16 =
      ::ninetoothed::moore::nt_moore_decode_merge_hd256_s4_bf16;
  static constexpr auto kMerge4Fp16 =
      ::ninetoothed::moore::nt_moore_decode_merge_hd256_s4_fp16;
  static constexpr auto kMerge8Bf16 =
      ::ninetoothed::moore::nt_moore_decode_merge_hd256_s8_bf16;
  static constexpr auto kMerge8Fp16 =
      ::ninetoothed::moore::nt_moore_decode_merge_hd256_s8_fp16;
  static constexpr auto kMerge16Bf16 =
      ::ninetoothed::moore::nt_moore_decode_merge_hd256_s16_bf16;
  static constexpr auto kMerge16Fp16 =
      ::ninetoothed::moore::nt_moore_decode_merge_hd256_s16_fp16;
  static constexpr auto kVisionHd128Bf16 =
      ::ninetoothed::moore::nt_moore_vision_dense_hd128_bf16;
  static constexpr auto kVisionHd128Fp16 =
      ::ninetoothed::moore::nt_moore_vision_dense_hd128_fp16;

  static int64_t split_count(int64_t batch, int64_t bound, int64_t) {
    return (batch <= 4) && (bound == 0 || bound >= 128) ? 16 : 4;
  }

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::moore::moore_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMoore, 9>
    : public triton_aot::FlashAttnWithKvcacheDispatch<
          detail::MooreFlashAttnWithKvcacheBackend> {
 public:
  using FlashAttnWithKvcacheDispatch::FlashAttnWithKvcacheDispatch;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_WITH_KVCACHE_H_
