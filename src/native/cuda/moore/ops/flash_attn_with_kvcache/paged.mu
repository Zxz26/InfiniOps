#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include "dispatcher.h"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/flash_attn_with_kvcache/paged.h"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/paged_attention_infinilm/kernel.cuh"

namespace infini::ops {

namespace moore_flash_attn_kvcache_detail {

// Verbatim baseline 32-lane warp decode kernel instantiated for head_dim=256
// (matching the 64/128 baseline without modifying src/base/ or
// src/native/cuda/ops/).
template <typename TIndex, typename TData>
__global__ void PagedAttentionDecodeWarpHd256Kernel(
    TData* __restrict__ out, const TData* __restrict__ q,
    const TData* __restrict__ k_cache, const TData* __restrict__ v_cache,
    const TIndex* __restrict__ block_tables, const TIndex* __restrict__ seqlens,
    const float* __restrict__ alibi_slopes, std::size_t num_heads,
    std::size_t num_kv_heads, float scale, std::size_t max_num_blocks_per_seq,
    std::size_t block_size, std::ptrdiff_t k_cacheblock_stride,
    std::ptrdiff_t k_cachehead_stride, std::ptrdiff_t k_cacheslot_stride,
    std::ptrdiff_t v_cacheblock_stride, std::ptrdiff_t v_cachehead_stride,
    std::ptrdiff_t v_cacheslot_stride, std::ptrdiff_t qstride,
    std::ptrdiff_t qhead_stride, std::ptrdiff_t outstride,
    std::ptrdiff_t outhead_stride, std::ptrdiff_t block_table_batch_stride,
    std::ptrdiff_t seqlens_stride) {
  constexpr int kWarpSize = 32;
  constexpr int kHeadSize = 256;
  constexpr int kDimsPerThread = kHeadSize / kWarpSize;
  constexpr float kLog2e = 1.4426950408889634f;

  const int seqidx = blockIdx.y;
  const int head_idx = blockIdx.x;
  const int lane = threadIdx.x;

  __shared__ float reduce_buf[kWarpSize];
  __shared__ float state_buf[2];

  const int seqlen = static_cast<int>(seqlens[seqidx * seqlens_stride]);
  TData* outptr = out + seqidx * outstride + head_idx * outhead_stride;
  if (seqlen <= 0) {
#pragma unroll
    for (int i = 0; i < kDimsPerThread; ++i) {
      outptr[lane * kDimsPerThread + i] =
          infini::ops::Caster<Device::Type::kMoore>::template Cast<TData>(0.0f);
    }
    return;
  }

  const int queries_per_kv = static_cast<int>(num_heads / num_kv_heads);
  const int kv_head_idx = head_idx / queries_per_kv;
  const float alibi_slope =
      alibi_slopes == nullptr ? 0.0f : alibi_slopes[head_idx];
  const float scale_log2 = scale * kLog2e;
  const TIndex* block_table = block_tables + seqidx * block_table_batch_stride;
  const TData* qptr = q + seqidx * qstride + head_idx * qhead_stride;

  float qreg[kDimsPerThread];
  float acc[kDimsPerThread];
#pragma unroll
  for (int i = 0; i < kDimsPerThread; ++i) {
    qreg[i] = infini::ops::Caster<Device::Type::kMoore>::template Cast<float>(
        qptr[lane * kDimsPerThread + i]);
    acc[i] = 0.0f;
  }

  float m = -FLT_MAX;
  float l = 0.0f;
  const int page_block_size = static_cast<int>(block_size);
  int t_base = 0;
  for (int logical_block = 0;
       t_base < seqlen &&
       logical_block < static_cast<int>(max_num_blocks_per_seq);
       ++logical_block, t_base += page_block_size) {
    const int physical_block = static_cast<int>(block_table[logical_block]);
    const TData* k_base = k_cache + physical_block * k_cacheblock_stride +
                          kv_head_idx * k_cachehead_stride;
    const TData* v_base = v_cache + physical_block * v_cacheblock_stride +
                          kv_head_idx * v_cachehead_stride;
    const int token_end = min(page_block_size, seqlen - t_base);

    for (int token_in_block = 0; token_in_block < token_end; ++token_in_block) {
      const int token_idx = t_base + token_in_block;
      const TData* k_ptr = k_base + token_in_block * k_cacheslot_stride;
      const TData* v_ptr = v_base + token_in_block * v_cacheslot_stride;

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
          score +=
              (alibi_slope * static_cast<float>(token_idx - (seqlen - 1))) *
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
        acc[i] =
            acc[i] * alpha +
            beta *
                infini::ops::Caster<Device::Type::kMoore>::template Cast<float>(
                    v_ptr[lane * kDimsPerThread + i]);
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

}  // namespace moore_flash_attn_kvcache_detail

void Operator<FlashAttnWithKvcache, Device::Type::kMoore, 8>::operator()(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin, const int64_t cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) const {
  (void)q;
  (void)k_cache;
  (void)v_cache;
  (void)k;
  (void)v;
  (void)rotary_cos;
  (void)rotary_sin;
  (void)cache_seqlens;
  (void)cache_batch_idx;
  (void)cache_leftpad;
  (void)block_table;
  (void)alibi_slopes;
  (void)softmax_scale;
  (void)causal;
  (void)window_size;
  (void)softcap;
  (void)rotary_interleaved;
  (void)num_splits;
  (void)return_softmax_lse;
  (void)out;
  (void)softmax_lse;
  throw std::invalid_argument(
      "Moore paged FlashAttnWithKvcache requires tensor cache_seqlens");
}

void Operator<FlashAttnWithKvcache, Device::Type::kMoore, 8>::operator()(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin,
    const std::optional<Tensor> cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) const {
  if (!cache_seqlens.has_value() || !block_table.has_value()) {
    throw std::invalid_argument(
        "Moore FlashAttnWithKvcache requires paged tensor metadata");
  }
  if (k.has_value() || v.has_value() || rotary_cos.has_value() ||
      rotary_sin.has_value() || cache_batch_idx.has_value() ||
      cache_leftpad.has_value() || q_shape_[1] != 1 || !causal ||
      window_size[0] != -1 || window_size[1] != -1 || softcap != 0.0 ||
      num_splits != 0 || return_softmax_lse || softmax_lse.has_value()) {
    throw std::invalid_argument(
        "Moore FlashAttnWithKvcache supports read-only causal paged decode");
  }
  if (head_size_ != 64 && head_size_ != 128 && head_size_ != 256) {
    throw std::invalid_argument(
        "Moore FlashAttnWithKvcache supports head sizes 64, 128, and 256");
  }
  if (alibi_slopes.has_value() && alibi_slopes_shape_.size() != 1) {
    throw std::invalid_argument(
        "Moore FlashAttnWithKvcache supports one-dimensional ALiBi slopes");
  }

  (void)rotary_interleaved;

  using Backend = Runtime<Device::Type::kMoore>;
  using Index = int32_t;
  const auto stream = static_cast<Backend::Stream>(stream_ ? stream_ : 0);
  const dim3 grid(static_cast<unsigned>(q_shape_[2]),
                  static_cast<unsigned>(q_shape_[0]));
  const float scale = static_cast<float>(
      softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_size_))));

  if (head_size_ == 256) {
    DispatchFunc<ReducedFloatTypes>(
        {static_cast<int64_t>(q_dtype_)},
        [&](auto list_tag) {
          using TData = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          moore_flash_attn_kvcache_detail::PagedAttentionDecodeWarpHd256Kernel<
              Index, TData><<<grid, 32, 0, stream>>>(
              reinterpret_cast<TData*>(out.data()),
              reinterpret_cast<const TData*>(q.data()),
              reinterpret_cast<const TData*>(k_cache.data()),
              reinterpret_cast<const TData*>(v_cache.data()),
              reinterpret_cast<const Index*>(block_table->data()),
              reinterpret_cast<const Index*>(cache_seqlens->data()),
              alibi_slopes.has_value()
                  ? reinterpret_cast<const float*>(alibi_slopes->data())
                  : nullptr,
              q_shape_[2], k_cache_shape_[2], scale, block_table_shape_[1],
              k_cache_shape_[1], k_cache_strides_[0], k_cache_strides_[2],
              k_cache_strides_[1], v_cache_strides_[0], v_cache_strides_[2],
              v_cache_strides_[1], q_strides_[0], q_strides_[2],
              out_strides_[0], out_strides_[2], block_table_strides_[0],
              cache_seqlens_strides_[0]);
        },
        "MooreFlashAttnWithKvcache(head_dim=256)");
    return;
  }

  DispatchFunc<ReducedFloatTypes, List<64, 128>>(
      {static_cast<int64_t>(q_dtype_), static_cast<int64_t>(head_size_)},
      [&](auto list_tag) {
        using TData = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
        constexpr int kHeadSize = ListGet<1>(list_tag);

        PagedAttentionInfinilmDecodeWarpKernel<Index, TData, kHeadSize>
            <<<grid, 32, 0, stream>>>(
                reinterpret_cast<TData*>(out.data()),
                reinterpret_cast<const TData*>(q.data()),
                reinterpret_cast<const TData*>(k_cache.data()),
                reinterpret_cast<const TData*>(v_cache.data()),
                reinterpret_cast<const Index*>(block_table->data()),
                reinterpret_cast<const Index*>(cache_seqlens->data()),
                alibi_slopes.has_value()
                    ? reinterpret_cast<const float*>(alibi_slopes->data())
                    : nullptr,
                q_shape_[2], k_cache_shape_[2], scale, block_table_shape_[1],
                k_cache_shape_[1], k_cache_strides_[0], k_cache_strides_[2],
                k_cache_strides_[1], v_cache_strides_[0], v_cache_strides_[2],
                v_cache_strides_[1], q_strides_[0], q_strides_[2],
                out_strides_[0], out_strides_[2], block_table_strides_[0],
                cache_seqlens_strides_[0]);
      },
      "MooreFlashAttnWithKvcache");
}

}  // namespace infini::ops
