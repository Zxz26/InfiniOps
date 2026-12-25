#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/flash_attn_varlen_func/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreFlashAttnVarlenFuncBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::moore::nt_moore_prefill_hd256_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::moore::nt_moore_prefill_hd256_fp16;
};

}  // namespace detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMoore, 9>
    : public triton_aot::FlashAttnVarlenFuncDispatch<
          detail::MooreFlashAttnVarlenFuncBackend> {
 public:
  using Base = triton_aot::FlashAttnVarlenFuncDispatch<
      detail::MooreFlashAttnVarlenFuncBackend>;
  using Base::Base;
  using Base::operator();

  static bool supports(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    // Batched short prefill (B > 1, L <= 64) favors the native slot-0 kernel.
    if (cu_seqlens_q.numel() > 2 && max_seqlen_q <= 64) {
      return false;
    }
    return Base::supports(q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes,
                          block_table, max_seqlen_q, max_seqlen_k, dropout_p,
                          softmax_scale, causal, window_size, softcap,
                          deterministic, return_attn_probs, out, softmax_lse,
                          s_dmask);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_H_
