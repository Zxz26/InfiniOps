#ifndef INFINI_OPS_ASCEND_GDN_COMMON__H_
#define INFINI_OPS_ASCEND_GDN_COMMON__H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_recurrent_gated_delta_rule.h"
#include "data_type.h"
#include "native/ascend/aclnn_helpers_.h"
#include "native/ascend/common.h"

namespace infini::ops::ascend {

inline void RunL2NormToBf16(const Tensor& src, void* dst_bf16,
                            int64_t total_tokens, int64_t H, int64_t D,
                            aclrtStream stream) {
  const int64_t rows = total_tokens * H;
  const size_t x_f32_bytes = static_cast<size_t>(rows * D) * sizeof(float);
  const size_t r_f32_bytes = static_cast<size_t>(rows) * sizeof(float);
  BumpArena temp(stream, AlignUp(x_f32_bytes) * 3 + AlignUp(r_f32_bytes) * 3,
                 "gdn_l2norm_temp");
  void* x_buf = temp.Alloc(x_f32_bytes);
  void* sq_buf = temp.Alloc(x_f32_bytes);
  void* norm_buf = temp.Alloc(x_f32_bytes);
  void* sum_buf = temp.Alloc(r_f32_bytes);
  void* sum_eps_buf = temp.Alloc(r_f32_bytes);
  void* rsqrt_buf = temp.Alloc(r_f32_bytes);

  auto t_src = OwnAclTensor(BuildAclTensor(src));
  std::vector<int64_t> src_shape(src.shape().begin(), src.shape().end());
  auto t_x_nd = MakeContigAclTensor(x_buf, src_shape, ACL_FLOAT);
  RunCast(t_src.get(), ACL_FLOAT, t_x_nd.get(), stream);

  auto t_x = MakeContigAclTensor(x_buf, {rows, D}, ACL_FLOAT);
  auto t_sq = MakeContigAclTensor(sq_buf, {rows, D}, ACL_FLOAT);
  auto t_norm = MakeContigAclTensor(norm_buf, {rows, D}, ACL_FLOAT);
  auto t_sum = MakeContigAclTensor(sum_buf, {rows, 1}, ACL_FLOAT);
  auto t_sum_eps = MakeContigAclTensor(sum_eps_buf, {rows, 1}, ACL_FLOAT);
  auto t_rsqrt = MakeContigAclTensor(rsqrt_buf, {rows, 1}, ACL_FLOAT);
  auto t_dst = MakeContigAclTensor(dst_bf16, {rows, D}, ACL_BF16);

  RunMul(t_x.get(), t_x.get(), t_sq.get(), stream);
  RunReduceSum(t_sq.get(), 1, true, ACL_FLOAT, t_sum.get(), stream);
  RunAdds(t_sum.get(), 1e-6f, t_sum_eps.get(), stream);
  RunRsqrt(t_sum_eps.get(), t_rsqrt.get(), stream);
  RunMul(t_x.get(), t_rsqrt.get(), t_norm.get(), stream);
  RunCast(t_norm.get(), ACL_BF16, t_dst.get(), stream);
}

inline void LaunchAclnnRecurrentGdr(
    void* q_bf16, void* k_bf16, void* v_bf16, void* beta_bf16, void* state_bf16,
    void* seq_lens_i32, void* ssm_idx_i32, void* g_f32, void* num_acc_i32,
    void* out_bf16, int64_t T_step, int64_t B_step, int64_t Hk, int64_t Hv,
    int64_t Dk, int64_t Dv, int64_t pool, float scale, aclrtStream stream) {
  auto t_q = MakeContigAclTensor(q_bf16, {T_step, Hk, Dk}, ACL_BF16);
  auto t_k = MakeContigAclTensor(k_bf16, {T_step, Hk, Dk}, ACL_BF16);
  auto t_v = MakeContigAclTensor(v_bf16, {T_step, Hv, Dv}, ACL_BF16);
  auto t_beta = MakeContigAclTensor(beta_bf16, {T_step, Hv}, ACL_BF16);
  auto t_state = MakeContigAclTensor(state_bf16, {pool, Hv, Dv, Dk}, ACL_BF16);
  auto t_seq = MakeContigAclTensor(seq_lens_i32, {B_step}, ACL_INT32);
  auto t_idx = MakeContigAclTensor(ssm_idx_i32, {T_step}, ACL_INT32);
  auto t_g = MakeContigAclTensor(g_f32, {T_step, Hv}, ACL_FLOAT);
  auto t_out = MakeContigAclTensor(out_bf16, {T_step, Hv, Dv}, ACL_BF16);
  AclTensorOwner t_acc(nullptr, &aclDestroyTensor);
  if (num_acc_i32 != nullptr) {
    t_acc = MakeContigAclTensor(num_acc_i32, {B_step}, ACL_INT32);
  }
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(aclnnRecurrentGatedDeltaRuleGetWorkspaceSize(
                 t_q.get(), t_k.get(), t_v.get(), t_beta.get(), t_state.get(),
                 t_seq.get(), t_idx.get(), t_g.get(), nullptr, t_acc.get(),
                 scale, t_out.get(), &ws, &ex),
             "aclnnRecurrentGatedDeltaRuleGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnRecurrentGatedDeltaRule(arena.buf, ws, ex, stream),
             "aclnnRecurrentGatedDeltaRule");
}

inline void RunGatedDeltaRuleAclnn(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
    const Tensor& beta, Tensor& initial_state,
    const std::optional<Tensor>& cu_seqlens,
    const std::optional<Tensor>& initial_state_indices,
    const std::optional<Tensor>& final_state_indices, Tensor& out,
    std::optional<Tensor>& final_state, bool use_qk_l2norm,
    aclrtStream stream) {
  const int64_t B_phys = static_cast<int64_t>(q.size(0));
  const int64_t T_phys = static_cast<int64_t>(q.size(1));
  const int64_t Hk = static_cast<int64_t>(q.size(2));
  const int64_t Dk = static_cast<int64_t>(q.size(3));
  const int64_t Hv = static_cast<int64_t>(v.size(2));
  const int64_t Dv = static_cast<int64_t>(v.size(3));
  const int64_t B = cu_seqlens.has_value()
                        ? static_cast<int64_t>(cu_seqlens->numel() - 1)
                        : B_phys;
  const int64_t total_tokens = B_phys * T_phys;
  if (B == 0 || total_tokens == 0) return;

  constexpr int64_t kMaxStep = 8;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dk));

  std::vector<int64_t> cu_host;
  bool uniform_len = true;
  int64_t uniform_L = T_phys;
  if (cu_seqlens.has_value()) {
    CopyIntVectorToHost(*cu_seqlens, cu_host, stream);
    uniform_L = cu_host[1] - cu_host[0];
    for (int64_t b = 1; b < B; ++b) {
      if (cu_host[static_cast<size_t>(b + 1)] -
              cu_host[static_cast<size_t>(b)] !=
          uniform_L) {
        uniform_len = false;
        break;
      }
    }
  } else {
    cu_host.resize(static_cast<size_t>(B + 1));
    for (int64_t b = 0; b <= B; ++b)
      cu_host[static_cast<size_t>(b)] = b * T_phys;
  }

  std::vector<int64_t> init_slots(static_cast<size_t>(B));
  std::vector<int64_t> final_slots(static_cast<size_t>(B));
  if (initial_state_indices.has_value()) {
    CopyIntVectorToHost(*initial_state_indices, init_slots, stream);
  } else {
    for (int64_t b = 0; b < B; ++b) init_slots[static_cast<size_t>(b)] = b;
  }
  if (final_state_indices.has_value()) {
    CopyIntVectorToHost(*final_state_indices, final_slots, stream);
  } else {
    for (int64_t b = 0; b < B; ++b) final_slots[static_cast<size_t>(b)] = b;
  }

  const size_t qk_bytes = static_cast<size_t>(total_tokens * Hk * Dk) * 2;
  const size_t v_bytes = static_cast<size_t>(total_tokens * Hv * Dv) * 2;
  const size_t g_bytes = static_cast<size_t>(total_tokens * Hv) * sizeof(float);
  const size_t beta_bytes = static_cast<size_t>(total_tokens * Hv) * 2;
  const bool out_direct =
      (out.dtype() == DataType::kBFloat16 && out.IsContiguous());
  const size_t out_bytes = out_direct ? 0 : v_bytes;

  const bool need_batch_stage = (uniform_len && B > 1 && uniform_L > 1);
  const size_t step_qk_bytes =
      need_batch_stage ? static_cast<size_t>(B * kMaxStep * Hk * Dk) * 2 : 0;
  const size_t step_v_bytes =
      need_batch_stage ? static_cast<size_t>(B * kMaxStep * Hv * Dv) * 2 : 0;
  const size_t step_g_bytes =
      need_batch_stage ? static_cast<size_t>(B * kMaxStep * Hv) * sizeof(float)
                       : 0;
  const size_t step_beta_bytes =
      need_batch_stage ? static_cast<size_t>(B * kMaxStep * Hv) * 2 : 0;

  const bool state_in_place = (!final_state.has_value() &&
                               initial_state.dtype() == DataType::kBFloat16 &&
                               initial_state.IsContiguous());
  bool same_slots = true;
  if (state_in_place) {
    for (int64_t b = 0; b < B; ++b) {
      if (init_slots[static_cast<size_t>(b)] !=
          final_slots[static_cast<size_t>(b)]) {
        same_slots = false;
        break;
      }
    }
  }
  const size_t one_state_bytes = static_cast<size_t>(Hv * Dv * Dk) * 2;
  const size_t state_stage_bytes =
      (state_in_place && same_slots) ? 0
                                     : static_cast<size_t>(B) * one_state_bytes;

  const size_t meta_ints =
      uniform_len ? static_cast<size_t>(2 * (B + B * kMaxStep + B))
                  : static_cast<size_t>(2 * B * (1 + kMaxStep + 1));
  const size_t meta_bytes = meta_ints * sizeof(int32_t);

  const size_t total_temp = AlignUp(qk_bytes) * 2 + AlignUp(v_bytes) +
                            AlignUp(g_bytes) + AlignUp(beta_bytes) +
                            AlignUp(out_bytes) + AlignUp(step_qk_bytes) * 2 +
                            AlignUp(step_v_bytes) * 2 + AlignUp(step_g_bytes) +
                            AlignUp(step_beta_bytes) +
                            AlignUp(state_stage_bytes) + AlignUp(meta_bytes);
  BumpArena temp(stream, total_temp, "gdn_main_temp");

  void* q_bf16 = temp.Alloc(qk_bytes);
  void* k_bf16 = temp.Alloc(qk_bytes);
  void* v_bf16 = temp.Alloc(v_bytes);
  void* g_f32 = temp.Alloc(g_bytes);
  void* beta_bf16 = temp.Alloc(beta_bytes);
  void* out_bf16 = out_direct ? out.data() : temp.Alloc(out_bytes);
  void* step_q_buf = need_batch_stage ? temp.Alloc(step_qk_bytes) : nullptr;
  void* step_k_buf = need_batch_stage ? temp.Alloc(step_qk_bytes) : nullptr;
  void* step_v_buf = need_batch_stage ? temp.Alloc(step_v_bytes) : nullptr;
  void* step_o_buf = need_batch_stage ? temp.Alloc(step_v_bytes) : nullptr;
  void* step_g_buf = need_batch_stage ? temp.Alloc(step_g_bytes) : nullptr;
  void* step_b_buf = need_batch_stage ? temp.Alloc(step_beta_bytes) : nullptr;
  void* state_stage_buf =
      state_stage_bytes > 0 ? temp.Alloc(state_stage_bytes) : nullptr;
  uint8_t* meta_dev = static_cast<uint8_t*>(temp.Alloc(meta_bytes));

  if (use_qk_l2norm) {
    RunL2NormToBf16(q, q_bf16, total_tokens, Hk, Dk, stream);
    RunL2NormToBf16(k, k_bf16, total_tokens, Hk, Dk, stream);
  } else {
    auto t_q = OwnAclTensor(BuildAclTensor(q));
    auto t_k = OwnAclTensor(BuildAclTensor(k));
    std::vector<int64_t> qsh(q.shape().begin(), q.shape().end());
    auto t_q_dst = MakeContigAclTensor(q_bf16, qsh, ACL_BF16);
    auto t_k_dst = MakeContigAclTensor(k_bf16, qsh, ACL_BF16);
    if (q.dtype() == DataType::kBFloat16) {
      RunInplaceCopy(t_q_dst.get(), t_q.get(), stream);
      RunInplaceCopy(t_k_dst.get(), t_k.get(), stream);
    } else {
      RunCast(t_q.get(), ACL_BF16, t_q_dst.get(), stream);
      RunCast(t_k.get(), ACL_BF16, t_k_dst.get(), stream);
    }
  }
  {
    auto t_v = OwnAclTensor(BuildAclTensor(v));
    std::vector<int64_t> vsh(v.shape().begin(), v.shape().end());
    auto t_v_dst = MakeContigAclTensor(v_bf16, vsh, ACL_BF16);
    if (v.dtype() == DataType::kBFloat16) {
      RunInplaceCopy(t_v_dst.get(), t_v.get(), stream);
    } else {
      RunCast(t_v.get(), ACL_BF16, t_v_dst.get(), stream);
    }
  }
  {
    auto t_g = OwnAclTensor(BuildAclTensor(g));
    std::vector<int64_t> gsh(g.shape().begin(), g.shape().end());
    auto t_g_dst = MakeContigAclTensor(g_f32, gsh, ACL_FLOAT);
    if (g.dtype() == DataType::kFloat32) {
      RunInplaceCopy(t_g_dst.get(), t_g.get(), stream);
    } else {
      RunCast(t_g.get(), ACL_FLOAT, t_g_dst.get(), stream);
    }
  }
  {
    auto t_beta = OwnAclTensor(BuildAclTensor(beta));
    std::vector<int64_t> bsh(beta.shape().begin(), beta.shape().end());
    auto t_b_dst = MakeContigAclTensor(beta_bf16, bsh, ACL_BF16);
    if (beta.dtype() == DataType::kBFloat16) {
      RunInplaceCopy(t_b_dst.get(), t_beta.get(), stream);
    } else {
      RunCast(t_beta.get(), ACL_BF16, t_b_dst.get(), stream);
    }
  }

  void* eff_state_ptr = nullptr;
  int64_t eff_pool = 0;
  std::vector<int32_t> eff_slots(static_cast<size_t>(B));
  const size_t st_dt_sz = kDataTypeToSize.at(initial_state.dtype());
  const aclDataType st_acl_dt = ToAclDtype(initial_state.dtype());
  const int64_t st_s0 = initial_state.stride(0);
  const std::vector<int64_t> st_inner_sh{Hv, Dv, Dk};
  const std::vector<int64_t> st_inner_st{initial_state.stride(1),
                                         initial_state.stride(2),
                                         initial_state.stride(3)};

  if (state_in_place && same_slots) {
    eff_state_ptr = initial_state.data();
    eff_pool = static_cast<int64_t>(initial_state.size(0));
    for (int64_t b = 0; b < B; ++b) {
      eff_slots[static_cast<size_t>(b)] =
          static_cast<int32_t>(final_slots[static_cast<size_t>(b)]);
    }
  } else {
    for (int64_t b = 0; b < B; ++b) {
      auto* src_b =
          static_cast<uint8_t*>(initial_state.data()) +
          static_cast<size_t>(init_slots[static_cast<size_t>(b)] * st_s0) *
              st_dt_sz;
      auto* dst_b = static_cast<uint8_t*>(state_stage_buf) +
                    static_cast<size_t>(b) * one_state_bytes;
      auto t_src_b =
          MakeStridedAclTensor(src_b, st_inner_sh, st_inner_st, st_acl_dt);
      auto t_dst_b = MakeContigAclTensor(dst_b, st_inner_sh, ACL_BF16);
      if (initial_state.dtype() == DataType::kBFloat16) {
        RunInplaceCopy(t_dst_b.get(), t_src_b.get(), stream);
      } else {
        RunCast(t_src_b.get(), ACL_BF16, t_dst_b.get(), stream);
      }
      eff_slots[static_cast<size_t>(b)] = static_cast<int32_t>(b);
    }
    eff_state_ptr = state_stage_buf;
    eff_pool = B;
  }

  size_t meta_off = 0;
  auto upload_i32 = [&](const std::vector<int32_t>& host_v) -> void* {
    const size_t bytes = host_v.size() * sizeof(int32_t);
    void* dev_p = meta_dev + meta_off;
    meta_off += bytes;
    RequireAcl(aclrtMemcpyAsync(dev_p, bytes, host_v.data(), bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream),
               "GDN upload i32 meta");
    return dev_p;
  };

  if (uniform_len) {
    if (uniform_L == 1) {
      std::vector<int32_t> seq_v(static_cast<size_t>(B), 1);
      void* seq_dev = upload_i32(seq_v);
      void* idx_dev = upload_i32(eff_slots);
      LaunchAclnnRecurrentGdr(q_bf16, k_bf16, v_bf16, beta_bf16, eff_state_ptr,
                              seq_dev, idx_dev, g_f32, nullptr, out_bf16, B, B,
                              Hk, Hv, Dk, Dv, eff_pool, scale, stream);
    } else if (uniform_L > 1) {
      const int64_t full_step = std::min(kMaxStep, uniform_L);
      const int64_t tail_step = uniform_L % full_step;

      auto make_step_meta = [&](int64_t step, void*& seq_d, void*& idx_d) {
        std::vector<int32_t> seq_v(static_cast<size_t>(B),
                                   static_cast<int32_t>(step));
        std::vector<int32_t> idx_v(static_cast<size_t>(B * step));
        for (int64_t b = 0; b < B; ++b) {
          for (int64_t s = 0; s < step; ++s) {
            idx_v[static_cast<size_t>(b * step + s)] =
                eff_slots[static_cast<size_t>(b)];
          }
        }
        seq_d = upload_i32(seq_v);
        idx_d = upload_i32(idx_v);
      };

      void* full_seq_d = nullptr;
      void* full_idx_d = nullptr;
      void* tail_seq_d = nullptr;
      void* tail_idx_d = nullptr;
      make_step_meta(full_step, full_seq_d, full_idx_d);
      if (tail_step > 0) {
        make_step_meta(tail_step, tail_seq_d, tail_idx_d);
      }

      for (int64_t pos = 0; pos < uniform_L; pos += full_step) {
        const int64_t step = std::min(full_step, uniform_L - pos);
        void* seq_d = (step == full_step) ? full_seq_d : tail_seq_d;
        void* idx_d = (step == full_step) ? full_idx_d : tail_idx_d;
        void* acc_d = (step > 1) ? seq_d : nullptr;

        if (B == 1) {
          auto* q_p = static_cast<uint8_t*>(q_bf16) +
                      static_cast<size_t>(pos * Hk * Dk) * 2;
          auto* k_p = static_cast<uint8_t*>(k_bf16) +
                      static_cast<size_t>(pos * Hk * Dk) * 2;
          auto* v_p = static_cast<uint8_t*>(v_bf16) +
                      static_cast<size_t>(pos * Hv * Dv) * 2;
          auto* b_p = static_cast<uint8_t*>(beta_bf16) +
                      static_cast<size_t>(pos * Hv) * 2;
          auto* g_p = static_cast<uint8_t*>(g_f32) +
                      static_cast<size_t>(pos * Hv) * sizeof(float);
          auto* o_p = static_cast<uint8_t*>(out_bf16) +
                      static_cast<size_t>(pos * Hv * Dv) * 2;
          LaunchAclnnRecurrentGdr(q_p, k_p, v_p, b_p, eff_state_ptr, seq_d,
                                  idx_d, g_p, acc_d, o_p, step, 1, Hk, Hv, Dk,
                                  Dv, eff_pool, scale, stream);
        } else {
          const std::vector<int64_t> qk_sh{B, step, Hk, Dk};
          const std::vector<int64_t> qk_st{uniform_L * Hk * Dk, Hk * Dk, Dk, 1};
          const std::vector<int64_t> v_sh{B, step, Hv, Dv};
          const std::vector<int64_t> v_st{uniform_L * Hv * Dv, Hv * Dv, Dv, 1};
          const std::vector<int64_t> g_sh{B, step, Hv};
          const std::vector<int64_t> g_st{uniform_L * Hv, Hv, 1};

          auto t_q_src =
              MakeStridedAclTensor(static_cast<uint8_t*>(q_bf16) +
                                       static_cast<size_t>(pos * Hk * Dk) * 2,
                                   qk_sh, qk_st, ACL_BF16);
          auto t_q_dst = MakeContigAclTensor(step_q_buf, qk_sh, ACL_BF16);
          RunInplaceCopy(t_q_dst.get(), t_q_src.get(), stream);

          auto t_k_src =
              MakeStridedAclTensor(static_cast<uint8_t*>(k_bf16) +
                                       static_cast<size_t>(pos * Hk * Dk) * 2,
                                   qk_sh, qk_st, ACL_BF16);
          auto t_k_dst = MakeContigAclTensor(step_k_buf, qk_sh, ACL_BF16);
          RunInplaceCopy(t_k_dst.get(), t_k_src.get(), stream);

          auto t_v_src =
              MakeStridedAclTensor(static_cast<uint8_t*>(v_bf16) +
                                       static_cast<size_t>(pos * Hv * Dv) * 2,
                                   v_sh, v_st, ACL_BF16);
          auto t_v_dst = MakeContigAclTensor(step_v_buf, v_sh, ACL_BF16);
          RunInplaceCopy(t_v_dst.get(), t_v_src.get(), stream);

          auto t_b_src =
              MakeStridedAclTensor(static_cast<uint8_t*>(beta_bf16) +
                                       static_cast<size_t>(pos * Hv) * 2,
                                   g_sh, g_st, ACL_BF16);
          auto t_b_dst = MakeContigAclTensor(step_b_buf, g_sh, ACL_BF16);
          RunInplaceCopy(t_b_dst.get(), t_b_src.get(), stream);

          auto t_g_src = MakeStridedAclTensor(
              static_cast<uint8_t*>(g_f32) +
                  static_cast<size_t>(pos * Hv) * sizeof(float),
              g_sh, g_st, ACL_FLOAT);
          auto t_g_dst = MakeContigAclTensor(step_g_buf, g_sh, ACL_FLOAT);
          RunInplaceCopy(t_g_dst.get(), t_g_src.get(), stream);

          LaunchAclnnRecurrentGdr(step_q_buf, step_k_buf, step_v_buf,
                                  step_b_buf, eff_state_ptr, seq_d, idx_d,
                                  step_g_buf, acc_d, step_o_buf, B * step, B,
                                  Hk, Hv, Dk, Dv, eff_pool, scale, stream);

          auto t_o_src = MakeContigAclTensor(step_o_buf, v_sh, ACL_BF16);
          auto t_o_dst =
              MakeStridedAclTensor(static_cast<uint8_t*>(out_bf16) +
                                       static_cast<size_t>(pos * Hv * Dv) * 2,
                                   v_sh, v_st, ACL_BF16);
          RunInplaceCopy(t_o_dst.get(), t_o_src.get(), stream);
        }
      }
    }
  } else {
    for (int64_t b = 0; b < B; ++b) {
      const int64_t t0 = cu_host[static_cast<size_t>(b)];
      const int64_t L = cu_host[static_cast<size_t>(b + 1)] - t0;
      if (L <= 0) continue;
      const int64_t full_step = std::min(kMaxStep, L);
      const int64_t tail_step = L % full_step;
      void* full_seq_d = upload_i32({static_cast<int32_t>(full_step)});
      void* full_idx_d = upload_i32(std::vector<int32_t>(
          static_cast<size_t>(full_step), eff_slots[static_cast<size_t>(b)]));
      void* tail_seq_d = nullptr;
      void* tail_idx_d = nullptr;
      if (tail_step > 0) {
        tail_seq_d = upload_i32({static_cast<int32_t>(tail_step)});
        tail_idx_d = upload_i32(std::vector<int32_t>(
            static_cast<size_t>(tail_step), eff_slots[static_cast<size_t>(b)]));
      }
      for (int64_t pos = 0; pos < L; pos += full_step) {
        const int64_t step = std::min(full_step, L - pos);
        void* seq_d = (step == full_step) ? full_seq_d : tail_seq_d;
        void* idx_d = (step == full_step) ? full_idx_d : tail_idx_d;
        void* acc_d = (step > 1) ? seq_d : nullptr;
        const int64_t t_off = t0 + pos;
        auto* q_p = static_cast<uint8_t*>(q_bf16) +
                    static_cast<size_t>(t_off * Hk * Dk) * 2;
        auto* k_p = static_cast<uint8_t*>(k_bf16) +
                    static_cast<size_t>(t_off * Hk * Dk) * 2;
        auto* v_p = static_cast<uint8_t*>(v_bf16) +
                    static_cast<size_t>(t_off * Hv * Dv) * 2;
        auto* b_p = static_cast<uint8_t*>(beta_bf16) +
                    static_cast<size_t>(t_off * Hv) * 2;
        auto* g_p = static_cast<uint8_t*>(g_f32) +
                    static_cast<size_t>(t_off * Hv) * sizeof(float);
        auto* o_p = static_cast<uint8_t*>(out_bf16) +
                    static_cast<size_t>(t_off * Hv * Dv) * 2;
        LaunchAclnnRecurrentGdr(q_p, k_p, v_p, b_p, eff_state_ptr, seq_d, idx_d,
                                g_p, acc_d, o_p, step, 1, Hk, Hv, Dk, Dv,
                                eff_pool, scale, stream);
      }
    }
  }

  if (state_stage_bytes > 0) {
    if (final_state.has_value()) {
      auto t_src =
          MakeContigAclTensor(state_stage_buf, {B, Hv, Dv, Dk}, ACL_BF16);
      auto t_dst = OwnAclTensor(BuildAclTensor(*final_state));
      if (final_state->dtype() == DataType::kBFloat16) {
        RunInplaceCopy(t_dst.get(), t_src.get(), stream);
      } else {
        RunCast(t_src.get(), ToAclDtype(final_state->dtype()), t_dst.get(),
                stream);
      }
    } else {
      for (int64_t b = 0; b < B; ++b) {
        auto* src_b = static_cast<uint8_t*>(state_stage_buf) +
                      static_cast<size_t>(b) * one_state_bytes;
        auto* dst_b =
            static_cast<uint8_t*>(initial_state.data()) +
            static_cast<size_t>(final_slots[static_cast<size_t>(b)] * st_s0) *
                st_dt_sz;
        auto t_src_b = MakeContigAclTensor(src_b, st_inner_sh, ACL_BF16);
        auto t_dst_b =
            MakeStridedAclTensor(dst_b, st_inner_sh, st_inner_st, st_acl_dt);
        if (initial_state.dtype() == DataType::kBFloat16) {
          RunInplaceCopy(t_dst_b.get(), t_src_b.get(), stream);
        } else {
          RunCast(t_src_b.get(), st_acl_dt, t_dst_b.get(), stream);
        }
      }
    }
  }

  if (!out_direct) {
    std::vector<int64_t> osh(out.shape().begin(), out.shape().end());
    auto t_src = MakeContigAclTensor(out_bf16, osh, ACL_BF16);
    auto t_dst = OwnAclTensor(BuildAclTensor(out));
    if (out.dtype() == DataType::kBFloat16) {
      RunInplaceCopy(t_dst.get(), t_src.get(), stream);
    } else {
      RunCast(t_src.get(), ToAclDtype(out.dtype()), t_dst.get(), stream);
    }
  }
}

}  // namespace infini::ops::ascend

#endif  // INFINI_OPS_ASCEND_GDN_COMMON__H_
