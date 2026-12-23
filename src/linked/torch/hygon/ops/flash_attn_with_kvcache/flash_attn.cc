#include "linked/torch/hygon/ops/flash_attn_with_kvcache/flash_attn.h"

#include "linked/torch/ops/flash_attn_with_kvcache.h"
#include "torch/hygon/c10.h"

extern "C" std::vector<at::Tensor> mha_fwd_kvcache(
    at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    std::optional<const at::Tensor>& k, std::optional<const at::Tensor>& v,
    std::optional<const at::Tensor>& cache_seqlens,
    std::optional<const at::Tensor>& rotary_cos,
    std::optional<const at::Tensor>& rotary_sin,
    std::optional<const at::Tensor>& cache_batch_idx,
    std::optional<const at::Tensor>& cache_leftpad,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, std::optional<at::Tensor>& out,
    float softmax_scale, bool causal, int window_size_left,
    int window_size_right, float softcap, bool rotary_interleaved,
    int num_splits, const std::optional<at::Tensor>& s_aux);

extern "C" std::vector<at::Tensor> mha_varlen_fwd(
    at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    std::optional<at::Tensor>& out, const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k, std::optional<at::Tensor>& seqused_k,
    std::optional<const at::Tensor>& leftpad_k,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, int max_seqlen_q, int max_seqlen_k,
    float dropout_p, float softmax_scale, bool zero_tensors, bool causal,
    int window_size_left, int window_size_right, float softcap,
    bool return_softmax, std::optional<at::Tensor> q_descale,
    std::optional<at::Tensor> k_descale, std::optional<at::Tensor> v_descale,
    std::optional<at::Generator> generator,
    const std::optional<at::Tensor>& s_aux);

namespace infini::ops::linked::torch::hygon {

struct FlashAttnKvcache : C10<Device::Type::kHygon> {
  static std::vector<at::Tensor> Call(
      at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
      std::optional<const at::Tensor>& k, std::optional<const at::Tensor>& v,
      std::optional<const at::Tensor>& cache_seqlens,
      std::optional<const at::Tensor>& rotary_cos,
      std::optional<const at::Tensor>& rotary_sin,
      std::optional<const at::Tensor>& cache_batch_idx,
      std::optional<const at::Tensor>& cache_leftpad,
      std::optional<at::Tensor>& block_table,
      std::optional<at::Tensor>& alibi_slopes, std::optional<at::Tensor>& out,
      float softmax_scale, bool causal, int window_size_left,
      int window_size_right, float softcap, bool rotary_interleaved,
      int num_splits);
};

std::vector<at::Tensor> FlashAttnKvcache::Call(
    at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    std::optional<const at::Tensor>& k, std::optional<const at::Tensor>& v,
    std::optional<const at::Tensor>& cache_seqlens,
    std::optional<const at::Tensor>& rotary_cos,
    std::optional<const at::Tensor>& rotary_sin,
    std::optional<const at::Tensor>& cache_batch_idx,
    std::optional<const at::Tensor>& cache_leftpad,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, std::optional<at::Tensor>& out,
    float softmax_scale, bool causal, int window_size_left,
    int window_size_right, float softcap, bool rotary_interleaved,
    int num_splits) {
  const int64_t head_dim = q.size(-1);
  if (head_dim > 128 && !k.has_value() && !v.has_value() &&
      !rotary_cos.has_value() && !rotary_sin.has_value() &&
      !cache_batch_idx.has_value()) {
    // Hygon DTK flash_attn mha_fwd_kvcache returns NaN for head_dim > 128;
    // route through unpaged mha_varlen_fwd with seqused_k (zero host sync).
    const int64_t batch_size = q.size(0);
    const int64_t seqlen_q = q.size(1);
    const int64_t num_heads = q.size(2);
    const int64_t num_kv_heads = k_cache.size(2);
    const auto int_opts =
        at::TensorOptions().dtype(at::kInt).device(q.device());

    auto q_varlen =
        q.contiguous().reshape({batch_size * seqlen_q, num_heads, head_dim});
    auto cu_seqlens_q =
        (at::arange(batch_size + 1, int_opts) * static_cast<int32_t>(seqlen_q))
            .contiguous();

    at::Tensor k_varlen;
    at::Tensor v_varlen;
    int64_t padded_k_len = 0;
    if (block_table.has_value()) {
      const int64_t num_blocks = k_cache.size(0);
      const int64_t block_size = k_cache.size(1);
      const int64_t max_blocks_per_seq = block_table->size(1);
      padded_k_len = max_blocks_per_seq * block_size;
      auto flat_indices =
          block_table->reshape({-1}).to(at::kLong).clamp(0, num_blocks - 1);
      k_varlen =
          k_cache.contiguous()
              .index_select(0, flat_indices)
              .reshape({batch_size * padded_k_len, num_kv_heads, head_dim})
              .contiguous();
      v_varlen =
          v_cache.contiguous()
              .index_select(0, flat_indices)
              .reshape({batch_size * padded_k_len, num_kv_heads, head_dim})
              .contiguous();
    } else {
      padded_k_len = k_cache.size(1);
      k_varlen = k_cache.contiguous().reshape(
          {batch_size * padded_k_len, num_kv_heads, head_dim});
      v_varlen = v_cache.contiguous().reshape(
          {batch_size * padded_k_len, num_kv_heads, head_dim});
    }

    auto cu_seqlens_k = (at::arange(batch_size + 1, int_opts) *
                         static_cast<int32_t>(padded_k_len))
                            .contiguous();
    std::optional<at::Tensor> seqused_k;
    if (cache_seqlens.has_value()) {
      seqused_k = cache_seqlens->to(at::kInt).contiguous();
    }
    std::optional<at::Tensor> out_varlen;
    std::optional<at::Tensor> no_block_table;
    std::optional<at::Tensor> q_descale;
    std::optional<at::Tensor> k_descale;
    std::optional<at::Tensor> v_descale;
    std::optional<at::Generator> generator;
    std::optional<at::Tensor> s_aux;

    auto res = ::mha_varlen_fwd(
        q_varlen, k_varlen, v_varlen, out_varlen, cu_seqlens_q, cu_seqlens_k,
        seqused_k, cache_leftpad, no_block_table, alibi_slopes,
        static_cast<int>(seqlen_q), static_cast<int>(padded_k_len), 0.0f,
        softmax_scale, false, causal, window_size_left, window_size_right,
        softcap, false, q_descale, k_descale, v_descale, generator, s_aux);
    auto out_4d = res[0].reshape({batch_size, seqlen_q, num_heads, head_dim});
    if (out.has_value()) {
      out->copy_(out_4d);
    }
    if (res.size() > 5) {
      return {out_4d, res[5]};
    }
    return {out_4d};
  }

  std::optional<at::Tensor> s_aux;
  return ::mha_fwd_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, rotary_cos,
                           rotary_sin, cache_batch_idx, cache_leftpad,
                           block_table, alibi_slopes, out, softmax_scale,
                           causal, window_size_left, window_size_right, softcap,
                           rotary_interleaved, num_splits, s_aux);
}

}  // namespace infini::ops::linked::torch::hygon

namespace infini::ops::linked::torch {

template class TorchFlashAttnWithKvcache<
    ::infini::ops::linked::torch::hygon::FlashAttnKvcache>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

void Operator<FlashAttnWithKvcache, Device::Type::kHygon, 16>::operator()(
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
  using Delegate = linked::torch::TorchFlashAttnWithKvcache<
      linked::torch::hygon::FlashAttnKvcache>;
  if (!delegate_) {
    delegate_ = std::make_unique<Delegate>(
        q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
        cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
        softmax_scale, causal, window_size, softcap, rotary_interleaved,
        num_splits, return_softmax_lse, out, softmax_lse);
  }
  delegate_->set_stream(stream_);
  (*delegate_)(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               softmax_scale, causal, window_size, softcap, rotary_interleaved,
               num_splits, return_softmax_lse, out, softmax_lse);
}

void Operator<FlashAttnWithKvcache, Device::Type::kHygon, 16>::operator()(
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
  using Delegate = linked::torch::TorchFlashAttnWithKvcache<
      linked::torch::hygon::FlashAttnKvcache>;
  if (!delegate_) {
    delegate_ = std::make_unique<Delegate>(
        q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
        cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
        softmax_scale, causal, window_size, softcap, rotary_interleaved,
        num_splits, return_softmax_lse, out, softmax_lse);
  }
  delegate_->set_stream(stream_);
  (*delegate_)(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               softmax_scale, causal, window_size, softcap, rotary_interleaved,
               num_splits, return_softmax_lse, out, softmax_lse);
}

}  // namespace infini::ops
