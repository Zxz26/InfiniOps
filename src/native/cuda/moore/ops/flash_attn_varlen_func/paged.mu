#include <cassert>
#include <stdexcept>

#include "dispatcher.h"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/flash_attn_varlen_func/paged.h"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/paged_attention_prefill_infinilm/kernel.cuh"

namespace infini::ops {

namespace moore_flash_attn_varlen_detail {

// Verbatim baseline 32-lane warp global prefill kernel instantiated for
// head_dim=256 (matching the 64/128 baseline without modifying src/base/ or
// src/native/cuda/ops/).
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

  __shared__ float reduce_buf[kWarpSize];
  __shared__ float state_buf[2];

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
      outptr[lane * kDimsPerThread + i] =
          infini::ops::Caster<Device::Type::kMoore>::template Cast<TData>(0.0f);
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
    qreg[i] = infini::ops::Caster<Device::Type::kMoore>::template Cast<float>(
        qptr[lane * kDimsPerThread + i]);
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
        qk += qreg[i] *
              infini::ops::Caster<Device::Type::kMoore>::template Cast<float>(
                  k_ptr[lane * kDimsPerThread + i]);
      }

      reduce_buf[lane] = qk;
      __syncthreads();
      for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
          reduce_buf[lane] += reduce_buf[lane + offset];
        }
        __syncthreads();
      }

      if (lane == 0) {
        float score = reduce_buf[0] * scale_log2;
        if (alibi_slope != 0.0f) {
          score += (alibi_slope * static_cast<float>(t - (allowed_k_len - 1))) *
                   kLog2e;
        }
        const float m_new = fmaxf(m, score);
        const float alpha = exp2f(m - m_new);
        const float beta = exp2f(score - m_new);
        l = l * alpha + beta;
        m = m_new;
        state_buf[0] = alpha;
        state_buf[1] = beta;
      }
      __syncthreads();
      const float alpha = state_buf[0];
      const float beta = state_buf[1];

#pragma unroll
      for (int i = 0; i < kDimsPerThread; ++i) {
        const float v_val =
            infini::ops::Caster<Device::Type::kMoore>::template Cast<float>(
                v_ptr[lane * kDimsPerThread + i]);
        acc[i] = acc[i] * alpha + beta * v_val;
      }
    }
  }

  if (lane == 0) {
    state_buf[0] = 1.0f / (l + 1e-6f);
  }
  __syncthreads();
  const float inv_l = state_buf[0];

#pragma unroll
  for (int i = 0; i < kDimsPerThread; ++i) {
    outptr[lane * kDimsPerThread + i] =
        infini::ops::Caster<Device::Type::kMoore>::template Cast<TData>(
            acc[i] * inv_l);
  }
}

}  // namespace moore_flash_attn_varlen_detail

void LaunchMoorePagedFlashAttnVarlenFunc(
    const MoorePagedFlashAttnVarlenParams& params) {
  using Backend = Runtime<Device::Type::kMoore>;
  using Index = int32_t;
  using Lengths =
      op::paged_attention_prefill::cuda::CumulativeSequenceLengths<Index>;

  if (params.total_q_tokens == 0) {
    return;
  }

  if (params.out == nullptr || params.q == nullptr ||
      params.k_cache == nullptr || params.v_cache == nullptr ||
      params.block_table == nullptr || params.cu_seqlens_q == nullptr ||
      params.cu_seqlens_k == nullptr) {
    throw std::invalid_argument(
        "LaunchMoorePagedFlashAttnVarlenFunc received null pointer");
  }

  const auto stream =
      static_cast<Backend::Stream>(params.stream ? params.stream : 0);
  const Lengths kv_lengths{params.cu_seqlens_k};

  constexpr std::size_t kMaxGridDimension = 65535;
  const std::size_t grid_y = params.total_q_tokens < kMaxGridDimension
                                 ? params.total_q_tokens
                                 : kMaxGridDimension;
  const std::size_t grid_z = (params.total_q_tokens - 1) / grid_y + 1;
  if (grid_z > kMaxGridDimension) {
    throw std::invalid_argument("packed Q exceeds MUSA grid limit");
  }
  const dim3 grid(static_cast<unsigned>(params.num_heads),
                  static_cast<unsigned>(grid_y),
                  static_cast<unsigned>(grid_z));

  if (params.head_size == 256) {
    DispatchFunc<ReducedFloatTypes>(
        {static_cast<int64_t>(params.dtype)},
        [&](auto list_tag) {
          using TData = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          moore_flash_attn_varlen_detail::PagedAttentionPrefillWarpHd256Kernel<
              Index, TData><<<grid, 32, 0, stream>>>(
              reinterpret_cast<TData*>(params.out),
              reinterpret_cast<const TData*>(params.q),
              reinterpret_cast<const TData*>(params.k_cache),
              reinterpret_cast<const TData*>(params.v_cache),
              params.block_table, kv_lengths, params.cu_seqlens_q,
              params.alibi_slopes, params.num_heads, params.num_seqs,
              params.num_kv_heads, params.total_q_tokens, params.scale,
              params.max_num_blocks_per_seq, params.page_size,
              params.block_table_batch_stride, params.q_stride,
              params.q_head_stride, params.k_cache_block_stride,
              params.k_cache_slot_stride, params.k_cache_head_stride,
              params.v_cache_block_stride, params.v_cache_slot_stride,
              params.v_cache_head_stride, params.out_stride,
              params.out_head_stride);
        },
        "LaunchMoorePagedFlashAttnVarlenFunc(head_dim=256)");
    return;
  }

  DispatchFunc<ReducedFloatTypes, List<64, 128>>(
      {static_cast<int64_t>(params.dtype),
       static_cast<int64_t>(params.head_size)},
      [&](auto list_tag) {
        using TData = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
        constexpr int kHeadSize = ListGet<1>(list_tag);

        op::paged_attention_prefill::cuda::
            PagedAttentionPrefillWarpGlobalKernel<Device::Type::kMoore, Index,
                                                  TData, kHeadSize, Lengths>
            <<<grid, 32, 0, stream>>>(
                reinterpret_cast<TData*>(params.out),
                reinterpret_cast<const TData*>(params.q),
                reinterpret_cast<const TData*>(params.k_cache),
                reinterpret_cast<const TData*>(params.v_cache),
                params.block_table, kv_lengths, params.cu_seqlens_q,
                params.alibi_slopes, params.num_heads, params.num_seqs,
                params.num_kv_heads, params.total_q_tokens, params.scale,
                params.max_num_blocks_per_seq, params.page_size,
                params.block_table_batch_stride, params.q_stride,
                params.q_head_stride, params.k_cache_block_stride,
                params.k_cache_slot_stride, params.k_cache_head_stride,
                params.v_cache_block_stride, params.v_cache_slot_stride,
                params.v_cache_head_stride, params.out_stride,
                params.out_head_stride);
      },
      "LaunchMoorePagedFlashAttnVarlenFunc");
}

}  // namespace infini::ops
