#ifndef INFINI_OPS_ILUVATAR_FLASH_ATTN_VARLEN_FUNC_KERNEL_H_
#define INFINI_OPS_ILUVATAR_FLASH_ATTN_VARLEN_FUNC_KERNEL_H_

#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "dispatcher.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/paged_attention_prefill_infinilm/kernel.h"

namespace infini::ops {
namespace flash_attn_varlen_func_iluvatar_detail {

inline Tensor LegacyCacheView(Tensor cache) {
  return {cache.data(),
          {cache.size(0), cache.size(2), cache.size(1), cache.size(3)},
          cache.dtype(),
          cache.device(),
          {cache.stride(0), cache.stride(2), cache.stride(1), cache.stride(3)}};
}

// The compatibility kernel consumes one total KV length per sequence. This
// metadata view keeps the canonical cumulative buffer and lets the native
// kernel derive adjacent differences without allocating another device tensor.
inline Tensor CumulativeLengthsView(Tensor cumulative_lengths) {
  return {cumulative_lengths.data(),
          {cumulative_lengths.size(0) - 1},
          cumulative_lengths.dtype(),
          cumulative_lengths.device(),
          {cumulative_lengths.stride(0)}};
}

// Verbatim baseline 32-lane warp global prefill kernel instantiated for
// head_dim=256 (bypassing the 64/128-only base PagedAttentionPrefillInfinilm).
template <typename TIndex, typename TData>
__global__ void PagedAttentionPrefillWarpHd256Kernel(
    TData* out, const TData* q, const TData* k_cache, const TData* v_cache,
    const TIndex* block_tables,
    op::paged_attention_prefill::cuda::CumulativeSequenceLengths<TIndex>
        total_kv_lens,
    const TIndex* cu_seqlens_q, const float* alibi_slopes, size_t num_heads,
    size_t num_seqs, size_t num_kv_heads, size_t total_qtokens, float scale,
    size_t max_num_blocks_per_seq, size_t page_block_size,
    ptrdiff_t block_table_batch_stride, ptrdiff_t qstride,
    ptrdiff_t qhead_stride, ptrdiff_t k_batch_stride, ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride, ptrdiff_t v_batch_stride, ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride, ptrdiff_t o_stride, ptrdiff_t o_head_stride) {
  constexpr int kWarpSize = 32;
  constexpr int kHeadSize = 256;
  constexpr int kDimsPerThread = kHeadSize / kWarpSize;

  const int lane = threadIdx.x;
  const size_t head_idx = static_cast<size_t>(blockIdx.x);
  const size_t global_token_idx = static_cast<size_t>(blockIdx.y) +
                                  static_cast<size_t>(blockIdx.z) * gridDim.y;

  if (lane >= kWarpSize || head_idx >= num_heads ||
      global_token_idx >= total_qtokens) {
    return;
  }

  const size_t seqidx = op::paged_attention_prefill::cuda::FindSeqId<TIndex>(
      global_token_idx, cu_seqlens_q, num_seqs);
  const TIndex qstart = cu_seqlens_q[seqidx];
  const TIndex qend = cu_seqlens_q[seqidx + 1];
  const int qlen = static_cast<int>(qend - qstart);
  const int qtoken_local =
      static_cast<int>(global_token_idx - static_cast<size_t>(qstart));
  if (qtoken_local < 0 || qtoken_local >= qlen) {
    return;
  }

  const int kv_len_total = static_cast<int>(total_kv_lens[seqidx]);
  const int history_len = kv_len_total - qlen;
  const int allowed_k_len = history_len + qtoken_local + 1;
  TData* outptr = out + static_cast<int64_t>(global_token_idx) * o_stride +
                  static_cast<int64_t>(head_idx) * o_head_stride;
  if (allowed_k_len <= 0) {
#pragma unroll
    for (int i = 0; i < kDimsPerThread; ++i) {
      outptr[lane * kDimsPerThread + i] = TData{};
    }
    return;
  }

  const int num_queries_per_kv = static_cast<int>(num_heads / num_kv_heads);
  const int kv_head_idx = static_cast<int>(head_idx) / num_queries_per_kv;
  const float alibi_slope =
      (alibi_slopes == nullptr) ? 0.0f : alibi_slopes[head_idx];
  constexpr float kLog2e = 1.4426950408889634f;
  const float scale_log2 = scale * kLog2e;

  const TData* qptr = q + static_cast<int64_t>(global_token_idx) * qstride +
                      static_cast<int64_t>(head_idx) * qhead_stride;
  const TIndex* block_table =
      block_tables + static_cast<int64_t>(seqidx) *
                         static_cast<int64_t>(block_table_batch_stride);
  const int pbs = static_cast<int>(page_block_size);

  float qreg[kDimsPerThread];
  float acc[kDimsPerThread];
#pragma unroll
  for (int i = 0; i < kDimsPerThread; ++i) {
    qreg[i] = static_cast<float>(qptr[lane * kDimsPerThread + i]);
    acc[i] = 0.0f;
  }

  float m = -INFINITY;
  float l = 0.0f;
  int t_base = 0;
  for (int logical_block = 0;
       t_base < allowed_k_len &&
       logical_block < static_cast<int>(max_num_blocks_per_seq);
       ++logical_block, t_base += pbs) {
    const int32_t phys = static_cast<int32_t>(block_table[logical_block]);
    const TData* k_base = k_cache +
                          static_cast<int64_t>(phys) * k_batch_stride +
                          static_cast<int64_t>(kv_head_idx) * k_head_stride;
    const TData* v_base = v_cache +
                          static_cast<int64_t>(phys) * v_batch_stride +
                          static_cast<int64_t>(kv_head_idx) * v_head_stride;
    const int token_end = min(pbs, allowed_k_len - t_base);
    for (int token_in_block = 0; token_in_block < token_end; ++token_in_block) {
      const int t = t_base + token_in_block;
      const TData* k_ptr =
          k_base + static_cast<int64_t>(token_in_block) * k_row_stride;
      const TData* v_ptr =
          v_base + static_cast<int64_t>(token_in_block) * v_row_stride;
      float qk = 0.0f;
#pragma unroll
      for (int i = 0; i < kDimsPerThread; ++i) {
        qk += qreg[i] * static_cast<float>(k_ptr[lane * kDimsPerThread + i]);
      }
      qk = op::paged_attention::cuda::WarpReduceSum(qk);

      float alpha = 1.0f;
      float beta = 0.0f;
      if (lane == 0) {
        float score = qk * scale_log2;
        if (alibi_slope != 0.0f) {
          score += (alibi_slope * static_cast<float>(t - (allowed_k_len - 1))) *
                   kLog2e;
        }
        const float m_new = fmaxf(m, score);
        alpha = exp2f(m - m_new);
        beta = exp2f(score - m_new);
        l = l * alpha + beta;
        m = m_new;
      }
      alpha = op::paged_attention::cuda::WarpBroadcast(alpha, 0);
      beta = op::paged_attention::cuda::WarpBroadcast(beta, 0);

#pragma unroll
      for (int i = 0; i < kDimsPerThread; ++i) {
        const float v_val =
            static_cast<float>(v_ptr[lane * kDimsPerThread + i]);
        acc[i] = acc[i] * alpha + beta * v_val;
      }
    }
  }

  float inv_l = 0.0f;
  if (lane == 0) {
    inv_l = 1.0f / (l + 1e-6f);
  }
  inv_l = op::paged_attention::cuda::WarpBroadcast(inv_l, 0);

#pragma unroll
  for (int i = 0; i < kDimsPerThread; ++i) {
    outptr[lane * kDimsPerThread + i] =
        infini::ops::Caster<Device::Type::kIluvatar>::template Cast<TData>(
            acc[i] * inv_l);
  }
}

}  // namespace flash_attn_varlen_func_iluvatar_detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kIluvatar>
    : public FlashAttnVarlenFunc {
 public:
  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;
  using FlashAttnVarlenFunc::operator();

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<Tensor> block_table,
                  const int64_t /*max_seqlen_q*/,
                  const int64_t /*max_seqlen_k*/, const double dropout_p,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool deterministic, const bool return_attn_probs,
                  Tensor out, std::optional<Tensor> softmax_lse,
                  std::optional<Tensor> s_dmask) const override {
    const auto head_dim = q.size(2);
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
      throw std::invalid_argument(
          "Iluvatar native FlashAttnVarlenFunc supports head_dim 64/128/256.");
    }
    assert(block_table && dropout_p == 0.0 && causal &&
           window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
           !deterministic && !return_attn_probs && !softmax_lse && !s_dmask &&
           (!alibi_slopes || alibi_slopes->ndim() == 1) &&
           "Iluvatar native `FlashAttnVarlenFunc` supports only causal paged "
           "inference without dropout, local windows, softcap, deterministic "
           "mode, or auxiliary outputs.");

    const float scale = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));

    if (head_dim == 256) {
      const size_t total_q_tokens = q.size(0);
      const size_t num_heads = q.size(1);
      const size_t num_seqs = block_table->size(0);
      if (total_q_tokens == 0 || num_heads == 0 || num_seqs == 0) {
        return;
      }
      auto cuda_stream =
          static_cast<typename Runtime<Device::Type::kIluvatar>::Stream>(
              stream_ ? stream_ : nullptr);
      dim3 grid(static_cast<unsigned>(num_heads),
                static_cast<unsigned>(total_q_tokens));
      if (total_q_tokens > 65535) {
        grid.y = 65535;
        grid.z = static_cast<unsigned>((total_q_tokens + 65534) / 65535);
      }
      DispatchFunc<ReducedFloatTypes, PagedAttentionPrefillInfinilmIndexTypes>(
          {static_cast<int64_t>(q.dtype()),
           static_cast<int64_t>(block_table->dtype())},
          [&](auto list_tag) {
            using TData =
                TypeMapType<Device::Type::kIluvatar, ListGet<0>(list_tag)>;
            using TIndex =
                TypeMapType<Device::Type::kIluvatar, ListGet<1>(list_tag)>;
            op::paged_attention_prefill::cuda::CumulativeSequenceLengths<TIndex>
                total_kv_lens{
                    reinterpret_cast<const TIndex*>(cu_seqlens_k.data())};
            flash_attn_varlen_func_iluvatar_detail::
                PagedAttentionPrefillWarpHd256Kernel<TIndex, TData>
                <<<grid, 32, 0, cuda_stream>>>(
                    reinterpret_cast<TData*>(out.data()),
                    reinterpret_cast<const TData*>(q.data()),
                    reinterpret_cast<const TData*>(k.data()),
                    reinterpret_cast<const TData*>(v.data()),
                    reinterpret_cast<const TIndex*>(block_table->data()),
                    total_kv_lens,
                    reinterpret_cast<const TIndex*>(cu_seqlens_q.data()),
                    alibi_slopes.has_value()
                        ? reinterpret_cast<const float*>(alibi_slopes->data())
                        : nullptr,
                    num_heads, num_seqs, k.size(2), total_q_tokens, scale,
                    block_table->size(1), k.size(1), block_table->stride(0),
                    q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                    k.stride(2), v.stride(0), v.stride(1), v.stride(2),
                    out.stride(0), out.stride(1));
          },
          "Iluvatar FlashAttnVarlenFunc(head_dim=256)");
      return;
    }

    auto legacy_k_cache =
        flash_attn_varlen_func_iluvatar_detail::LegacyCacheView(k);
    auto legacy_v_cache =
        flash_attn_varlen_func_iluvatar_detail::LegacyCacheView(v);
    auto cumulative_lengths =
        flash_attn_varlen_func_iluvatar_detail::CumulativeLengthsView(
            cu_seqlens_k);

    CudaPagedAttentionPrefillInfinilm<Runtime<Device::Type::kIluvatar>, true>
        provider{q,
                 legacy_k_cache,
                 legacy_v_cache,
                 *block_table,
                 cumulative_lengths,
                 cu_seqlens_q,
                 alibi_slopes,
                 scale,
                 out};
    provider.set_stream(stream_);
    provider(q, legacy_k_cache, legacy_v_cache, *block_table,
             cumulative_lengths, cu_seqlens_q, alibi_slopes, scale, out);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_FLASH_ATTN_VARLEN_FUNC_KERNEL_H_
