#ifndef INFINI_OPS_ASCEND_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
#define INFINI_OPS_ASCEND_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_copy.h"
#include "aclnnop/aclnn_incre_flash_attention_v4.h"
#include "aclnnop/aclnn_prompt_flash_attention_v3.h"
#ifdef WITH_NINETOOTHED
#include "infini_ops_ninetoothed_ascend.h"
#endif
#include "base/flash_attn_with_kvcache.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

#ifdef INFINILM_ENABLE_CUSTOM_PAGED_ATTENTION
#include "aclrtlaunch_infinilm_paged_attention_bf16_i32.h"
#include "aclrtlaunch_infinilm_paged_attention_f16_i32.h"
#include "aclrtlaunch_infinilm_paged_attention_fai_bf16_i32.h"
#endif

namespace infini::ops {
namespace {
struct InfinilmFaiTiling {
  uint64_t mm1OutSize = 0;
  uint64_t smOnlineOutSize = 0;
  uint64_t mm2OutSize = 0;
  uint32_t batch = 0;
  uint32_t numHeads = 0;
  uint32_t kvHeads = 0;
  uint32_t embeddingSize = 0;
  uint32_t embeddingSizeV = 0;
  uint32_t blockSize = 0;
  uint32_t maxNumBlocksPerBatch = 0;
  uint32_t firstBatchTaskNum = 0;
  uint32_t totalTaskNum = 0;
  uint32_t mainLoopTaskNum = 0;
  uint32_t tailLoopTaskNum = 0;
  uint32_t tailStartBatch = 0;
  uint32_t tailStartN2 = 0;
  uint32_t tailKvNBlockTile = 0;
  uint32_t maskType = 0;
  float scaleValue = 0.0F;
  uint32_t sparseMode = 0;
  int64_t preToken = 0;
  int64_t nextToken = 0;
  uint64_t qStride = 0;
  uint64_t oStride = 0;
};
}  // namespace

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kAscend>
    : public FlashAttnWithKvcache {
 public:
  Operator(const Tensor q, Tensor k_cache, Tensor v_cache, Tensor out)
      : Operator(q, k_cache, v_cache, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, std::optional<Tensor>{}, std::nullopt,
                 std::nullopt, std::nullopt, std::nullopt, std::nullopt, false,
                 {-1, -1}, 0.0, true, 0, false, out, std::nullopt) {}

  Operator(const Tensor q, Tensor k_cache, Tensor v_cache,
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
           std::optional<Tensor> softmax_lse)
      : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse) {
    Initialize(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               window_size, softcap, num_splits, return_softmax_lse, out,
               softmax_lse);
  }

  Operator(const Tensor q, Tensor k_cache, Tensor v_cache,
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
           std::optional<Tensor> softmax_lse)
      : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse) {
    Initialize(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               window_size, softcap, num_splits, return_softmax_lse, out,
               softmax_lse);
  }

  using FlashAttnWithKvcache::operator();

  using FlashAttnWithKvcache::supports;

  template <typename Lengths>
  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const Lengths cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    if (!FlashAttnWithKvcache::supports(
            q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
            cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
            softmax_scale, causal, window_size, softcap, rotary_interleaved,
            num_splits, return_softmax_lse, out, softmax_lse)) {
      return false;
    }
    if (!block_table && q.size(1) > 1) {
      const bool has_seqlens = [&] {
        if constexpr (std::is_convertible_v<Lengths, int64_t>) {
          return true;
        } else {
          return cache_seqlens.has_value();
        }
      }();
      if (has_seqlens) return false;
      return IsVisionPromptMha(
          q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_batch_idx,
          cache_leftpad, alibi_slopes, causal, window_size, softcap, num_splits,
          return_softmax_lse, out, softmax_lse);
    }
    if (!block_table || !UsesAclPagedAttention()) return true;
    // A static cache row is exposed as one page. Its capacity often exceeds
    // the ACLNN limit, so decline it before the LM selects fused decode.
    return k_cache.size(1) <= 512 && q.size(1) == 1 && IsRowPackedDecode(q) &&
           IsPackedDecode(out) && k_cache.size(3) == v_cache.size(3) &&
           (k_cache.IsContiguous() || BnsdView(k_cache).IsContiguous()) &&
           (v_cache.IsContiguous() || BnsdView(v_cache).IsContiguous());
  }

  bool capture_safe() const override { return !use_acl_paged_attention_; }

  ~Operator() override {
    if (!ascend::IsAclRuntimeAlive()) return;
    if (fai_tiling_ != nullptr) {
      (void)aclrtFree(fai_tiling_);
      fai_tiling_ = nullptr;
    }
    pfa_q_cache_.release();
    pfa_k_cache_.release();
    pfa_v_cache_.release();
    pfa_o_cache_.release();
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const int64_t cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    ValidateRuntimeArguments(k, v, rotary_cos, rotary_sin, cache_batch_idx,
                             cache_leftpad, alibi_slopes, window_size, softcap,
                             num_splits, return_softmax_lse, softmax_lse);
    Run(q, k_cache, v_cache, std::nullopt, cache_seqlens, block_table,
        softmax_scale, out);
    (void)causal;
    (void)rotary_interleaved;
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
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
                  std::optional<Tensor> softmax_lse) const override {
    ValidateRuntimeArguments(k, v, rotary_cos, rotary_sin, cache_batch_idx,
                             cache_leftpad, alibi_slopes, window_size, softcap,
                             num_splits, return_softmax_lse, softmax_lse);
    Run(q, k_cache, v_cache, cache_seqlens, std::nullopt, block_table,
        softmax_scale, out);
    (void)causal;
    (void)rotary_interleaved;
  }

 private:
  static bool IsVisionPromptMha(
      const Tensor q, const Tensor k_cache, const Tensor v_cache,
      const std::optional<Tensor>& k, const std::optional<Tensor>& v,
      const std::optional<Tensor>& rotary_cos,
      const std::optional<Tensor>& rotary_sin,
      const std::optional<Tensor>& cache_batch_idx,
      const std::optional<Tensor>& cache_leftpad,
      const std::optional<Tensor>& alibi_slopes, const bool causal,
      const std::vector<int64_t>& window_size, const double softcap,
      const int64_t num_splits, const bool return_softmax_lse, const Tensor out,
      const std::optional<Tensor>& softmax_lse) {
    return !causal && !k.has_value() && !v.has_value() &&
           !rotary_cos.has_value() && !rotary_sin.has_value() &&
           !cache_batch_idx.has_value() && !cache_leftpad.has_value() &&
           !alibi_slopes.has_value() &&
           window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
           num_splits == 0 && !return_softmax_lse && !softmax_lse.has_value() &&
           q.ndim() == 4 && k_cache.ndim() == 4 && v_cache.ndim() == 4 &&
           out.ndim() == 4 && q.size(0) == k_cache.size(0) &&
           q.size(0) == v_cache.size(0) && q.size(0) == out.size(0) &&
           q.size(1) == k_cache.size(1) && q.size(1) == v_cache.size(1) &&
           q.size(1) == out.size(1) && q.size(2) == out.size(2) &&
           k_cache.size(2) == v_cache.size(2) && q.size(3) == k_cache.size(3) &&
           q.size(3) == v_cache.size(3) && q.size(3) == out.size(3) &&
           (q.dtype() == DataType::kBFloat16 ||
            q.dtype() == DataType::kFloat16) &&
           k_cache.dtype() == q.dtype() && v_cache.dtype() == q.dtype() &&
           out.dtype() == q.dtype() && out.IsContiguous() && q.stride(3) == 1 &&
           k_cache.stride(3) == 1 && v_cache.stride(3) == 1;
  }

  static bool IsRowPacked4D(const Tensor t) {
    const int64_t cols = static_cast<int64_t>(t.size(2) * t.size(3));
    return t.stride(3) == 1 && t.stride(2) == static_cast<int64_t>(t.size(3)) &&
           t.stride(0) == static_cast<int64_t>(t.size(1)) * t.stride(1) &&
           t.stride(1) >= cols;
  }

  static bool UsesAclPagedAttention() {
    const auto* soc = aclrtGetSocName();
    return soc != nullptr && std::strncmp(soc, "Ascend910B", 10) == 0;
  }

  static void CheckAttentionStatus(int64_t status, const char* operation) {
    if (status != ACL_SUCCESS) {
      throw std::runtime_error(std::string(operation) +
                               " failed with ACL status " +
                               std::to_string(status));
    }
  }

  static bool IsPackedDecode(const Tensor tensor) {
    return tensor.stride(3) == 1 &&
           (tensor.size(2) == 1 || tensor.stride(2) == tensor.size(3)) &&
           (tensor.size(0) == 1 ||
            tensor.stride(0) == tensor.size(2) * tensor.size(3));
  }

  static bool IsRowPackedDecode(const Tensor tensor) {
    return tensor.stride(3) == 1 &&
           (tensor.size(2) == 1 || tensor.stride(2) == tensor.size(3)) &&
           (tensor.size(0) == 1 || static_cast<size_t>(tensor.stride(0)) >=
                                       tensor.size(2) * tensor.size(3));
  }

  static Tensor AclPagedQueryView(const Tensor tensor) {
    // InfiniLM uses `unsqueeze` to give the singleton sequence dimension stride
    // zero. A packed one-token query can use canonical BNSD strides.
    return Tensor{const_cast<void*>(tensor.data()),
                  {tensor.size(0), tensor.size(2), 1, tensor.size(3)},
                  tensor.dtype(),
                  tensor.device()};
  }

  static Tensor PagedCacheView(const Tensor tensor) {
    if (!tensor.IsContiguous()) return BnsdView(tensor);
    // ACLNN represents a contiguous NHD page pool as `[blocks, page, H]`.
    return Tensor{
        const_cast<void*>(tensor.data()),
        {tensor.size(0), tensor.size(1), tensor.size(2) * tensor.size(3)},
        tensor.dtype(),
        tensor.device()};
  }

  static Tensor BnsdView(const Tensor tensor) {
    auto shape = Tensor::Shape{tensor.shape()};
    auto strides = Tensor::Strides{tensor.strides()};
    std::swap(shape[1], shape[2]);
    std::swap(strides[1], strides[2]);
    return Tensor{const_cast<void*>(tensor.data()), shape, tensor.dtype(),
                  tensor.device(), strides};
  }

  static Tensor SqueezeSequenceView(const Tensor tensor) {
    auto shape = Tensor::Shape{tensor.shape()};
    auto strides = Tensor::Strides{tensor.strides()};
    Tensor::Shape squeezed_shape{shape[0], shape[2], shape[3]};
    Tensor::Strides squeezed_strides{strides[0], strides[2], strides[3]};
    return Tensor{const_cast<void*>(tensor.data()), squeezed_shape,
                  tensor.dtype(), tensor.device(), squeezed_strides};
  }

  void Initialize(const Tensor q, const Tensor k_cache, const Tensor v_cache,
                  const std::optional<Tensor>& k,
                  const std::optional<Tensor>& v,
                  const std::optional<Tensor>& rotary_cos,
                  const std::optional<Tensor>& rotary_sin,
                  const std::optional<Tensor>& cache_batch_idx,
                  const std::optional<Tensor>& cache_leftpad,
                  const std::optional<Tensor>& block_table,
                  const std::optional<Tensor>& alibi_slopes,
                  const std::vector<int64_t>& window_size, double softcap,
                  int64_t num_splits, bool return_softmax_lse, const Tensor out,
                  const std::optional<Tensor>& softmax_lse) {
    if (!block_table.has_value() && q.size(1) > 1) {
      vision_prompt_mha_ = true;
      pfa_b_ = static_cast<int64_t>(q.size(0));
      pfa_s_ = static_cast<int64_t>(q.size(1));
      pfa_n_ = static_cast<int64_t>(q.size(2));
      pfa_kvn_ = static_cast<int64_t>(k_cache.size(2));
      pfa_d_ = static_cast<int64_t>(q.size(3));
      std::vector<int64_t> q_sh{pfa_b_, pfa_s_, pfa_n_, pfa_d_};
      std::vector<int64_t> kv_sh{pfa_b_, pfa_s_, pfa_kvn_, pfa_d_};
      const aclDataType pfa_dt =
          (q.dtype() == DataType::kFloat16) ? ACL_FLOAT16 : ACL_BF16;
      pfa_q_cache_ = ascend::AclTensorCache(q_sh, pfa_dt, nullptr);
      pfa_k_cache_ = ascend::AclTensorCache(kv_sh, pfa_dt, nullptr);
      pfa_v_cache_ = ascend::AclTensorCache(kv_sh, pfa_dt, nullptr);
      pfa_o_cache_ = ascend::AclTensorCache(q_sh, pfa_dt, nullptr);
      return;
    }
    assert(q.size(1) == 1 &&
           "Ascend `FlashAttnWithKvcache` supports single-token decode");
    const bool acl_paged = block_table && UsesAclPagedAttention();
    assert((acl_paged ? IsRowPackedDecode(q) && IsPackedDecode(out)
                      : q.IsContiguous() && out.IsContiguous()) &&
           (k_cache.IsContiguous() ||
            (block_table && BnsdView(k_cache).IsContiguous())) &&
           (v_cache.IsContiguous() ||
            (block_table && BnsdView(v_cache).IsContiguous())) &&
           "Ascend `FlashAttnWithKvcache` requires contiguous tensors");
    assert(!k.has_value() && !v.has_value() && !rotary_cos.has_value() &&
           !rotary_sin.has_value() && !cache_batch_idx.has_value() &&
           !cache_leftpad.has_value() && !alibi_slopes.has_value() &&
           "Ascend `FlashAttnWithKvcache` does not support optional cache "
           "updates, rotary inputs, cache remapping, left padding, or ALiBi");
    assert(window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
           num_splits == 0 && !return_softmax_lse && !softmax_lse.has_value() &&
           "Ascend `FlashAttnWithKvcache` does not support windowing, "
           "softcap, split execution, or softmax LSE output");

    paged_ = block_table.has_value();
    use_acl_paged_attention_ = acl_paged;
    auto q_view = QueryView(q);
    auto out_view = QueryView(out);
    query_cache_ = ascend::AclTensorCache(q_view);
    out_cache_ = ascend::AclTensorCache(out_view);
    if (paged_) block_table_cache_ = ascend::AclTensorCache(*block_table);
    seq_i32_host_.resize(batch_size_);
    seq_i64_host_.resize(batch_size_);
    if (paged_ && !use_acl_paged_attention_ &&
        q.dtype() == DataType::kBFloat16 && q.size(2) == k_cache.size(2) &&
        q.size(3) == k_cache.size(3) && block_table->IsContiguous() &&
        k_cache.IsContiguous() && v_cache.IsContiguous()) {
      CheckAttentionStatus(aclrtMalloc(&fai_tiling_, sizeof(InfinilmFaiTiling),
                                       ACL_MEM_MALLOC_HUGE_FIRST),
                           "FAI paged attention tiling allocation");
    }
  }

  Tensor QueryView(const Tensor tensor) const {
    if (use_acl_paged_attention_) return AclPagedQueryView(tensor);
    return paged_ ? BnsdView(tensor) : tensor;
  }

  void Run(const Tensor q, const Tensor k_cache, const Tensor v_cache,
           const std::optional<Tensor> cache_seqlens,
           const std::optional<int64_t> scalar_cache_seqlens,
           const std::optional<Tensor> block_table,
           const std::optional<double> softmax_scale, Tensor out) const {
    auto stream = static_cast<aclrtStream>(stream_);
    if (vision_prompt_mha_) {
      RunVisionPromptMha(q, k_cache, v_cache, softmax_scale, out, stream);
      return;
    }
    assert(block_table.has_value() == paged_ &&
           "Ascend `FlashAttnWithKvcache` cache mode changed between calls");
#ifdef INFINILM_ENABLE_CUSTOM_PAGED_ATTENTION
    const Tensor custom_q =
        paged_ && q.ndim() == 4 && q.size(1) == 1 ? SqueezeSequenceView(q) : q;
    const Tensor custom_out = paged_ && out.ndim() == 4 && out.size(1) == 1
                                  ? SqueezeSequenceView(out)
                                  : out;
    if (fai_tiling_ != nullptr &&
        CanRunFai(custom_q, k_cache, v_cache, cache_seqlens,
                  scalar_cache_seqlens, block_table, custom_out)) {
      RunFai(custom_q, k_cache, v_cache, *cache_seqlens, *block_table,
             softmax_scale, custom_out, stream);
      return;
    }
    if (!use_acl_paged_attention_ &&
        CanRunPagedCustom(custom_q, k_cache, v_cache, cache_seqlens,
                          scalar_cache_seqlens, block_table, custom_out)) {
      RunPagedCustom(custom_q, k_cache, v_cache, *cache_seqlens, *block_table,
                     softmax_scale, custom_out, stream);
      return;
    }
#endif
    std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>
        actual_seq_lengths(
            MakeSeqLengths(cache_seqlens, scalar_cache_seqlens, stream),
            aclDestroyIntArray);
    if (paged_ && !actual_seq_lengths) {
      throw std::invalid_argument(
          "Ascend paged attention requires sequence lengths");
    }

    auto max_cache_length = static_cast<int64_t>(
        paged_ ? block_table->size(1) * k_cache.size(1) : k_cache.size(1));
    if (std::any_of(seq_i64_host_.begin(), seq_i64_host_.end(),
                    [&](int64_t length) {
                      return length < 0 || length > max_cache_length;
                    })) {
      throw std::invalid_argument(
          "Ascend attention sequence exceeds its cache");
    }

    auto query_view = QueryView(q);
    auto key_view = paged_ && use_acl_paged_attention_
                        ? PagedCacheView(k_cache)
                        : (paged_ ? BnsdView(k_cache) : k_cache);
    auto value_view = paged_ && use_acl_paged_attention_
                          ? PagedCacheView(v_cache)
                          : (paged_ ? BnsdView(v_cache) : v_cache);
    auto out_view = QueryView(out);
    void* q_exec_ptr = const_cast<void*>(query_view.data());
    if (use_acl_paged_attention_ && q.size(0) > 1 &&
        static_cast<size_t>(q.stride(0)) != q.size(2) * q.size(3)) {
      const int64_t rows = static_cast<int64_t>(q.size(0));
      const int64_t cols = static_cast<int64_t>(q.size(2) * q.size(3));
      const size_t elem_bytes = (q.dtype() == DataType::kFloat32) ? 4u : 2u;
      const auto need_bytes = static_cast<size_t>(rows * cols) * elem_bytes;
      void* packed_query = ascend::GetWorkspacePool()
                               .Ensure(stream, need_bytes, "paged_decode_query")
                               .buf;
#ifdef WITH_NINETOOTHED
      if (detail::PreferNineToothedAscend() &&
          (q.dtype() == DataType::kBFloat16 ||
           q.dtype() == DataType::kFloat16)) {
        const int64_t row_stride = static_cast<int64_t>(q.stride(0));
        const auto launch = q.dtype() == DataType::kFloat16
                                ? launch_nt_ascend_copy_strided_2d_fp16
                                : launch_nt_ascend_copy_strided_2d_bf16;
        CheckAttentionStatus(
            launch(reinterpret_cast<int64_t>(q.data()),
                   reinterpret_cast<int64_t>(packed_query), rows, cols,
                   row_stride, 1, rows, cols, cols, 1, stream),
            "NineToothed Ascend packed decode query copy");
      } else
#endif
      {
        const size_t row_bytes = static_cast<size_t>(cols) * elem_bytes;
        const size_t src_pitch = static_cast<size_t>(q.stride(0)) * elem_bytes;
        CheckAttentionStatus(
            aclrtMemcpy2dAsync(packed_query, row_bytes, q.data(), src_pitch,
                               row_bytes, static_cast<size_t>(rows),
                               ACL_MEMCPY_DEVICE_TO_DEVICE, stream),
            "Ascend FlashAttnWithKvcache packed query copy");
      }
      q_exec_ptr = packed_query;
    }
    auto t_query = query_cache_.get(q_exec_ptr);
    auto t_out = out_cache_.get(out_view.data());
    aclTensor* t_block_table = nullptr;
    if (block_table.has_value()) {
      t_block_table =
          block_table_cache_.get(const_cast<void*>(block_table->data()));
    }

    auto key_list = MakeTensorList(key_view);
    auto value_list = MakeTensorList(value_view);

    auto scale = softmax_scale.value_or(
        1.0 / std::sqrt(static_cast<double>(head_size_)));
    auto num_heads = static_cast<int64_t>(q.size(2));
    auto num_kv_heads = static_cast<int64_t>(k_cache.size(2));
    auto block_size = paged_ ? static_cast<int64_t>(k_cache.size(1)) : 0;
    auto* layout = paged_ ? bnsd_layout_.data() : bsnd_layout_.data();

    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    auto ret = aclnnIncreFlashAttentionV4GetWorkspaceSize(
        t_query, key_list.get(), value_list.get(), nullptr, nullptr,
        actual_seq_lengths.get(), nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, t_block_table, nullptr, num_heads, scale, layout,
        num_kv_heads, block_size, 0, t_out, &workspace_size, &executor);
    CheckAttentionStatus(ret, "Ascend FlashAttnWithKvcache workspace query");

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    ret =
        aclnnIncreFlashAttentionV4(arena.buf, workspace_size, executor, stream);
    CheckAttentionStatus(ret, "Ascend FlashAttnWithKvcache execution");
  }

#ifdef INFINILM_ENABLE_CUSTOM_PAGED_ATTENTION
  bool CanRunFai(const Tensor q, const Tensor k_cache, const Tensor v_cache,
                 const std::optional<Tensor>& cache_seqlens,
                 const std::optional<int64_t>& scalar_cache_seqlens,
                 const std::optional<Tensor>& block_table,
                 const Tensor out) const {
    return !scalar_cache_seqlens.has_value() && cache_seqlens.has_value() &&
           block_table.has_value() && q.dtype() == DataType::kBFloat16 &&
           q.size(1) == k_cache.size(2) &&
           cache_seqlens->dtype() == DataType::kInt32 &&
           cache_seqlens->IsContiguous() && block_table->IsContiguous() &&
           q.stride(1) == q.size(2) && q.stride(2) == 1 &&
           out.stride(1) == out.size(2) && out.stride(2) == 1 &&
           k_cache.IsContiguous() && v_cache.IsContiguous() &&
           q.dtype() == k_cache.dtype() && q.dtype() == v_cache.dtype();
  }

  void RunFai(const Tensor q, const Tensor k_cache, const Tensor v_cache,
              const Tensor cache_seqlens, const Tensor block_table,
              const std::optional<double> softmax_scale, Tensor out,
              aclrtStream stream) const {
    constexpr uint64_t kSegmentBytes = uint64_t{64} << 20;
    constexpr uint32_t kAtlasA2BlockCount = 20;
    InfinilmFaiTiling tiling{};
    tiling.mm1OutSize = kSegmentBytes;
    tiling.smOnlineOutSize = kSegmentBytes;
    tiling.mm2OutSize = kSegmentBytes;
    tiling.batch = static_cast<uint32_t>(q.size(0));
    tiling.numHeads = static_cast<uint32_t>(q.size(1));
    tiling.kvHeads = static_cast<uint32_t>(k_cache.size(2));
    tiling.embeddingSize = static_cast<uint32_t>(q.size(2));
    tiling.embeddingSizeV = static_cast<uint32_t>(out.size(2));
    tiling.blockSize = static_cast<uint32_t>(k_cache.size(1));
    tiling.maxNumBlocksPerBatch = static_cast<uint32_t>(block_table.size(1));
    tiling.firstBatchTaskNum = tiling.batch <= 4 ? tiling.kvHeads : 1;
    tiling.totalTaskNum = tiling.batch * tiling.firstBatchTaskNum;
    tiling.scaleValue = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(double(q.size(2)))));
    tiling.preToken = std::numeric_limits<int64_t>::max();
    tiling.nextToken = std::numeric_limits<int64_t>::max();
    tiling.qStride = static_cast<uint64_t>(q.stride(0));
    tiling.oStride = static_cast<uint64_t>(out.stride(0));
    CheckAttentionStatus(aclrtMemcpy(fai_tiling_, sizeof(tiling), &tiling,
                                     sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE),
                         "FAI paged attention tiling upload");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, kSegmentBytes * 4,
                                                    "fai_paged_decode");
    const auto ret = aclrtlaunch_infinilm_paged_attention_fai_bf16_i32(
        kAtlasA2BlockCount, stream, out.data(), const_cast<void*>(q.data()),
        const_cast<void*>(k_cache.data()), const_cast<void*>(v_cache.data()),
        const_cast<void*>(block_table.data()),
        const_cast<void*>(cache_seqlens.data()), tiling.scaleValue,
        size_t(q.size(1)), size_t(q.size(0)), size_t(k_cache.size(2)),
        size_t(q.size(2)), size_t(block_table.size(1)), size_t(k_cache.size(1)),
        q.stride(0), out.stride(0), arena.buf, fai_tiling_);
    CheckAttentionStatus(ret, "FAI paged attention execution");
  }

  bool CanRunPagedCustom(const Tensor q, const Tensor k_cache,
                         const Tensor v_cache,
                         const std::optional<Tensor>& cache_seqlens,
                         const std::optional<int64_t>& scalar_cache_seqlens,
                         const std::optional<Tensor>& block_table,
                         const Tensor out) const {
    return !scalar_cache_seqlens.has_value() && cache_seqlens.has_value() &&
           block_table.has_value() && !has_alibi_slopes_ &&
           cache_seqlens->dtype() == DataType::kInt32 &&
           cache_seqlens->IsContiguous() && q.ndim() == 3 && out.ndim() == 3 &&
           q.stride(1) == q.size(2) && q.stride(2) == 1 &&
           out.stride(1) == out.size(2) && out.stride(2) == 1 &&
           k_cache.IsContiguous() && v_cache.IsContiguous() &&
           (q.dtype() == DataType::kFloat16 ||
            q.dtype() == DataType::kBFloat16) &&
           q.dtype() == k_cache.dtype() && q.dtype() == v_cache.dtype();
  }

  static void RunPagedCustom(const Tensor q, const Tensor k_cache,
                             const Tensor v_cache, const Tensor cache_seqlens,
                             const Tensor block_table,
                             const std::optional<double> softmax_scale,
                             Tensor out, aclrtStream stream) {
    const int64_t num_seqs = static_cast<int64_t>(q.size(0));
    const int64_t num_heads = static_cast<int64_t>(q.size(1));
    const int64_t num_kv_heads = static_cast<int64_t>(k_cache.size(2));
    const int64_t head_size = static_cast<int64_t>(q.size(2));
    const int64_t max_blocks = static_cast<int64_t>(block_table.size(1));
    const int64_t page_size = static_cast<int64_t>(k_cache.size(1));
    const double default_scale =
        1.0 / std::sqrt(static_cast<double>(head_size));
    const auto scale =
        static_cast<float>(softmax_scale.value_or(default_scale));
    const int64_t block_num = num_seqs * num_heads;
    const auto ret =
        q.dtype() == DataType::kBFloat16
            ? aclrtlaunch_infinilm_paged_attention_bf16_i32(
                  static_cast<uint32_t>(block_num), stream, out.data(),
                  const_cast<void*>(q.data()),
                  const_cast<void*>(k_cache.data()),
                  const_cast<void*>(v_cache.data()),
                  const_cast<void*>(block_table.data()),
                  const_cast<void*>(cache_seqlens.data()), nullptr, false,
                  static_cast<size_t>(num_heads), static_cast<size_t>(num_seqs),
                  static_cast<size_t>(num_kv_heads),
                  static_cast<size_t>(head_size), scale,
                  static_cast<size_t>(max_blocks),
                  static_cast<size_t>(page_size),
                  static_cast<int64_t>(q.stride(0)),
                  static_cast<int64_t>(k_cache.stride(0)),
                  static_cast<int64_t>(k_cache.stride(1)),
                  static_cast<int64_t>(k_cache.stride(2)),
                  static_cast<int64_t>(v_cache.stride(0)),
                  static_cast<int64_t>(v_cache.stride(1)),
                  static_cast<int64_t>(v_cache.stride(2)),
                  static_cast<int64_t>(out.stride(0)),
                  static_cast<int64_t>(block_table.stride(0)),
                  static_cast<int64_t>(cache_seqlens.stride(0)))
            : aclrtlaunch_infinilm_paged_attention_f16_i32(
                  static_cast<uint32_t>(block_num), stream, out.data(),
                  const_cast<void*>(q.data()),
                  const_cast<void*>(k_cache.data()),
                  const_cast<void*>(v_cache.data()),
                  const_cast<void*>(block_table.data()),
                  const_cast<void*>(cache_seqlens.data()), nullptr, false,
                  static_cast<size_t>(num_heads), static_cast<size_t>(num_seqs),
                  static_cast<size_t>(num_kv_heads),
                  static_cast<size_t>(head_size), scale,
                  static_cast<size_t>(max_blocks),
                  static_cast<size_t>(page_size),
                  static_cast<int64_t>(q.stride(0)),
                  static_cast<int64_t>(k_cache.stride(0)),
                  static_cast<int64_t>(k_cache.stride(1)),
                  static_cast<int64_t>(k_cache.stride(2)),
                  static_cast<int64_t>(v_cache.stride(0)),
                  static_cast<int64_t>(v_cache.stride(1)),
                  static_cast<int64_t>(v_cache.stride(2)),
                  static_cast<int64_t>(out.stride(0)),
                  static_cast<int64_t>(block_table.stride(0)),
                  static_cast<int64_t>(cache_seqlens.stride(0)));
    CheckAttentionStatus(ret, "Ascend custom paged attention execution");
  }
#endif

  static std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>
  MakeTensorList(const Tensor tensor) {
    std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> descriptor(
        ascend::BuildAclTensor(tensor), aclDestroyTensor);
    if (!descriptor) {
      throw std::runtime_error(
          "Ascend FlashAttnWithKvcache cannot create cache descriptor");
    }
    const aclTensor* descriptors[] = {descriptor.get()};
    auto* list = aclCreateTensorList(descriptors, 1);
    if (!list) {
      throw std::runtime_error(
          "Ascend FlashAttnWithKvcache cannot create tensor list");
    }
    descriptor.release();
    return {list, aclDestroyTensorList};
  }

  aclIntArray* MakeSeqLengths(
      const std::optional<Tensor>& cache_seqlens,
      const std::optional<int64_t>& scalar_cache_seqlens,
      aclrtStream stream) const {
    if (scalar_cache_seqlens.has_value()) {
      std::fill(seq_i64_host_.begin(), seq_i64_host_.end(),
                *scalar_cache_seqlens);
    } else if (cache_seqlens.has_value()) {
      auto bytes = seq_i32_host_.size() * sizeof(seq_i32_host_[0]);
      auto ret =
          aclrtMemcpyAsync(seq_i32_host_.data(), bytes, cache_seqlens->data(),
                           bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
      CheckAttentionStatus(ret,
                           "Ascend FlashAttnWithKvcache sequence length copy");
      ret = aclrtSynchronizeStream(stream);
      CheckAttentionStatus(ret,
                           "Ascend FlashAttnWithKvcache sequence length sync");
      std::transform(
          seq_i32_host_.begin(), seq_i32_host_.end(), seq_i64_host_.begin(),
          [](int32_t length) { return static_cast<int64_t>(length); });
    } else {
      return nullptr;
    }

    return aclCreateIntArray(seq_i64_host_.data(), seq_i64_host_.size());
  }

  static void ValidateRuntimeArguments(
      const std::optional<Tensor>& k, const std::optional<Tensor>& v,
      const std::optional<Tensor>& rotary_cos,
      const std::optional<Tensor>& rotary_sin,
      const std::optional<Tensor>& cache_batch_idx,
      const std::optional<Tensor>& cache_leftpad,
      const std::optional<Tensor>& alibi_slopes,
      const std::vector<int64_t>& window_size, double softcap,
      int64_t num_splits, bool return_softmax_lse,
      const std::optional<Tensor>& softmax_lse) {
    assert(!k.has_value() && !v.has_value() && !rotary_cos.has_value() &&
           !rotary_sin.has_value() && !cache_batch_idx.has_value() &&
           !cache_leftpad.has_value() && !alibi_slopes.has_value() &&
           "Ascend `FlashAttnWithKvcache` received an unsupported optional "
           "tensor");
    assert(window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
           num_splits == 0 && !return_softmax_lse && !softmax_lse.has_value() &&
           "Ascend `FlashAttnWithKvcache` received unsupported options");
  }

  static void PackToContiguous(const Tensor src, void* dst,
                               aclrtStream stream) {
    const int64_t m = static_cast<int64_t>(src.size(0) * src.size(1));
    const int64_t k = static_cast<int64_t>(src.size(2) * src.size(3));
#ifdef WITH_NINETOOTHED
    if (detail::PreferNineToothedAscend() && IsRowPacked4D(src) &&
        (src.dtype() == DataType::kBFloat16 ||
         src.dtype() == DataType::kFloat16)) {
      const int64_t s0 = static_cast<int64_t>(src.stride(1));
      const auto launch = src.dtype() == DataType::kFloat16
                              ? launch_nt_ascend_copy_strided_2d_fp16
                              : launch_nt_ascend_copy_strided_2d_bf16;
      CheckAttentionStatus(launch(reinterpret_cast<int64_t>(src.data()),
                                  reinterpret_cast<int64_t>(dst), m, k, s0, 1,
                                  m, k, k, 1, stream),
                           "NineToothed Ascend vision QKV copy");
      return;
    }
#endif
    ascend::AclTensorCache src_c(src);
    std::vector<int64_t> sh{
        static_cast<int64_t>(src.size(0)), static_cast<int64_t>(src.size(1)),
        static_cast<int64_t>(src.size(2)), static_cast<int64_t>(src.size(3))};
    const aclDataType dst_dt =
        (src.dtype() == DataType::kFloat16) ? ACL_FLOAT16 : ACL_BF16;
    ascend::AclTensorCache dst_c(sh, dst_dt, dst);
    aclOpExecutor* ex = nullptr;
    uint64_t ws = 0;
    CheckAttentionStatus(
        aclnnInplaceCopyGetWorkspaceSize(
            dst_c.get(dst), src_c.get(const_cast<void*>(src.data())), &ws, &ex),
        "Vision QKV copy ws");
    auto& a = ascend::GetWorkspacePool().Ensure(stream, ws, "vision_qkv_copy");
    CheckAttentionStatus(aclnnInplaceCopy(a.buf, ws, ex, stream),
                         "Vision QKV copy");
  }

  void RunVisionPromptMha(const Tensor q, const Tensor k_cache,
                          const Tensor v_cache,
                          const std::optional<double> softmax_scale, Tensor out,
                          aclrtStream stream) const {
    const size_t q_bytes =
        static_cast<size_t>(pfa_b_ * pfa_s_ * pfa_n_ * pfa_d_) * 2;
    const size_t kv_bytes =
        static_cast<size_t>(pfa_b_ * pfa_s_ * pfa_kvn_ * pfa_d_) * 2;
    const auto align256 = [](size_t x) { return (x + 255) & ~size_t{255}; };

    void* q_ptr = const_cast<void*>(q.data());
    void* k_ptr = const_cast<void*>(k_cache.data());
    void* v_ptr = const_cast<void*>(v_cache.data());

    const bool need_q = !q.IsContiguous();
    const bool need_k = !k_cache.IsContiguous();
    const bool need_v = !v_cache.IsContiguous();
    if (need_q || need_k || need_v) {
      size_t total_pack = (need_q ? align256(q_bytes) : 0) +
                          (need_k ? align256(kv_bytes) : 0) +
                          (need_v ? align256(kv_bytes) : 0);
      auto& pack_arena = ascend::GetWorkspacePool().Ensure(stream, total_pack,
                                                           "vision_pfa_pack");
      auto* base = static_cast<uint8_t*>(pack_arena.buf);
      size_t off = 0;
      if (need_q) {
        q_ptr = base + off;
        PackToContiguous(q, q_ptr, stream);
        off += align256(q_bytes);
      }
      if (need_k) {
        k_ptr = base + off;
        PackToContiguous(k_cache, k_ptr, stream);
        off += align256(kv_bytes);
      }
      if (need_v) {
        v_ptr = base + off;
        PackToContiguous(v_cache, v_ptr, stream);
      }
    }

    auto tq = pfa_q_cache_.get(q_ptr);
    auto tk = pfa_k_cache_.get(k_ptr);
    auto tv = pfa_v_cache_.get(v_ptr);
    auto to = pfa_o_cache_.get(out.data());
    double scale =
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(pfa_d_)));

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnPromptFlashAttentionV3GetWorkspaceSize(
        tq, tk, tv, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, pfa_n_, scale,
        std::numeric_limits<int32_t>::max(),
        std::numeric_limits<int32_t>::max(), bsnd_layout_.data(), pfa_kvn_, 0,
        0, to, &ws_size, &executor);
    CheckAttentionStatus(ret, "Vision PromptFlashAttentionV3 ws");
    auto& ws_arena =
        ascend::GetWorkspacePool().Ensure(stream, ws_size, "vision_pfa_ws");
    CheckAttentionStatus(
        aclnnPromptFlashAttentionV3(ws_arena.buf, ws_size, executor, stream),
        "Vision PromptFlashAttentionV3 exec");
  }

  bool vision_prompt_mha_{false};

  int64_t pfa_b_{0}, pfa_s_{0}, pfa_n_{0}, pfa_kvn_{0}, pfa_d_{0};

  mutable ascend::AclTensorCache pfa_q_cache_;

  mutable ascend::AclTensorCache pfa_k_cache_;

  mutable ascend::AclTensorCache pfa_v_cache_;

  mutable ascend::AclTensorCache pfa_o_cache_;

  bool paged_{false};

  bool use_acl_paged_attention_{false};

  mutable ascend::AclTensorCache query_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable ascend::AclTensorCache block_table_cache_;
  void* fai_tiling_ = nullptr;
  mutable std::vector<int32_t> seq_i32_host_;
  mutable std::vector<int64_t> seq_i64_host_;
  mutable std::array<char, 5> bsnd_layout_{'B', 'S', 'N', 'D', '\0'};
  mutable std::array<char, 5> bnsd_layout_{'B', 'N', 'S', 'D', '\0'};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
