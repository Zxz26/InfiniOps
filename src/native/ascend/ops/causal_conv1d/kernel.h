#ifndef INFINI_OPS_ASCEND_CAUSAL_CONV1D_KERNEL_H_
#define INFINI_OPS_ASCEND_CAUSAL_CONV1D_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "base/causal_conv1d.h"
#include "data_type.h"
#include "native/ascend/aclnn_helpers_.h"
#include "native/ascend/common.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<CausalConv1d, Device::Type::kAscend> : public CausalConv1d {
 public:
  Operator(const Tensor qkv, const Tensor weight, Tensor conv_state,
           const std::optional<Tensor> bias,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_conv_state)
      : CausalConv1d(qkv, weight, conv_state, bias, cu_seqlens,
                     initial_state_indices, final_state_indices, out,
                     final_conv_state) {}

  bool capture_safe() const override { return false; }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_conv_state) const override {
    const int64_t B_phys = static_cast<int64_t>(qkv.size(0));
    const int64_t T = static_cast<int64_t>(qkv.size(1));
    const int64_t C = static_cast<int64_t>(qkv.size(2));
    const int64_t K = static_cast<int64_t>(weight.size(2));
    const int64_t Km1 = K - 1;
    const int64_t R = static_cast<int64_t>(
        cu_seqlens.has_value() ? cu_seqlens->numel() - 1 : qkv.size(0));
    if (R == 0 || C == 0) return;

    auto stream = static_cast<aclrtStream>(stream_);
    const aclDataType dt = ascend::ToAclDtype(qkv.dtype());
    const size_t dt_sz = kDataTypeToSize.at(qkv.dtype());

    std::vector<int64_t> cu_host;
    bool is_decode_1 = false;
    if (cu_seqlens.has_value()) {
      ascend::CopyIntVectorToHost(*cu_seqlens, cu_host, stream);
      if (T == R) {
        is_decode_1 = true;
        for (int64_t r = 0; r < R; ++r) {
          if (cu_host[static_cast<size_t>(r + 1)] -
                  cu_host[static_cast<size_t>(r)] !=
              1) {
            is_decode_1 = false;
            break;
          }
        }
      }
    } else {
      is_decode_1 = (T == 1);
    }

    if (is_decode_1 && Km1 > 0 && conv_state.IsContiguous()) {
      const size_t idx_bytes = static_cast<size_t>(R) * sizeof(int64_t);
      const size_t qkv_bytes = static_cast<size_t>(R * C) * dt_sz;
      const size_t hist_bytes = static_cast<size_t>(R * C * Km1) * dt_sz;
      const size_t win_bytes = static_cast<size_t>(R * C * K) * dt_sz;
      const size_t win_f32_bytes =
          static_cast<size_t>(R * C * K) * sizeof(float);
      const size_t w_f32_bytes = static_cast<size_t>(C * K) * sizeof(float);
      const size_t sum_f32_bytes = static_cast<size_t>(R * C) * sizeof(float);
      const size_t bias_f32_bytes = static_cast<size_t>(C) * sizeof(float);

      const size_t total_temp =
          ascend::AlignUp(idx_bytes) * 2 + ascend::AlignUp(qkv_bytes) * 2 +
          ascend::AlignUp(hist_bytes) * 2 + ascend::AlignUp(win_bytes) +
          ascend::AlignUp(win_f32_bytes) * 2 + ascend::AlignUp(w_f32_bytes) +
          ascend::AlignUp(sum_f32_bytes) * 2 + ascend::AlignUp(bias_f32_bytes);
      ascend::BumpArena temp(stream, total_temp, "causal_conv1d_dec");

      void* init_i64_buf = temp.Alloc(idx_bytes);
      void* final_i64_buf = temp.Alloc(idx_bytes);
      void* qkv_c_buf = temp.Alloc(qkv_bytes);
      void* out_c_buf = temp.Alloc(qkv_bytes);
      void* hist_buf = temp.Alloc(hist_bytes);
      void* new_st_buf = temp.Alloc(hist_bytes);
      void* win_buf = temp.Alloc(win_bytes);
      void* win_f32_buf = temp.Alloc(win_f32_bytes);
      void* prod_f32_buf = temp.Alloc(win_f32_bytes);
      void* w_f32_buf = temp.Alloc(w_f32_bytes);
      void* sum_f32_buf = temp.Alloc(sum_f32_bytes);
      void* sum2_f32_buf = temp.Alloc(sum_f32_bytes);
      void* bias_f32_buf = temp.Alloc(bias_f32_bytes);

      auto t_qkv_in = ascend::OwnAclTensor(ascend::BuildAclTensor(qkv));
      auto t_qkv_c = ascend::MakeContigAclTensor(qkv_c_buf, {B_phys, T, C}, dt);
      ascend::RunInplaceCopy(t_qkv_c.get(), t_qkv_in.get(), stream);

      auto t_state_pool =
          ascend::OwnAclTensor(ascend::BuildAclTensor(conv_state));
      auto t_hist = ascend::MakeContigAclTensor(hist_buf, {R, C, Km1}, dt);
      if (initial_state_indices.has_value()) {
        auto t_idx_in = ascend::OwnAclTensor(
            ascend::BuildAclTensor(*initial_state_indices));
        auto t_idx_i64 =
            ascend::MakeContigAclTensor(init_i64_buf, {R}, ACL_INT64);
        ascend::RunCast(t_idx_in.get(), ACL_INT64, t_idx_i64.get(), stream);
        ascend::RunIndexSelect(t_state_pool.get(), 0, t_idx_i64.get(),
                               t_hist.get(), stream);
      } else {
        auto t_pool_head =
            ascend::MakeContigAclTensor(conv_state.data(), {R, C, Km1}, dt);
        ascend::RunInplaceCopy(t_hist.get(), t_pool_head.get(), stream);
      }

      auto t_win = ascend::MakeContigAclTensor(win_buf, {R, C, K}, dt);
      aclTensor* raw_hist =
          ascend::MakeRawContigAclTensor(hist_buf, {R, C, Km1}, dt);
      aclTensor* raw_qkv =
          ascend::MakeRawContigAclTensor(qkv_c_buf, {R, C, 1}, dt);
      ascend::RunCat2(raw_hist, raw_qkv, 2, t_win.get(), stream);

      auto t_win_f32 =
          ascend::MakeContigAclTensor(win_f32_buf, {R, C, K}, ACL_FLOAT);
      auto t_prod_f32 =
          ascend::MakeContigAclTensor(prod_f32_buf, {R, C, K}, ACL_FLOAT);
      auto t_w_in = ascend::OwnAclTensor(ascend::BuildAclTensor(weight));
      auto t_w_f32_3d =
          ascend::MakeContigAclTensor(w_f32_buf, {C, 1, K}, ACL_FLOAT);
      auto t_w_f32_bcast =
          ascend::MakeContigAclTensor(w_f32_buf, {1, C, K}, ACL_FLOAT);
      auto t_sum_f32 =
          ascend::MakeContigAclTensor(sum_f32_buf, {R, C}, ACL_FLOAT);
      ascend::RunCast(t_win.get(), ACL_FLOAT, t_win_f32.get(), stream);
      ascend::RunCast(t_w_in.get(), ACL_FLOAT, t_w_f32_3d.get(), stream);
      ascend::RunMul(t_win_f32.get(), t_w_f32_bcast.get(), t_prod_f32.get(),
                     stream);
      ascend::RunReduceSum(t_prod_f32.get(), 2, false, ACL_FLOAT,
                           t_sum_f32.get(), stream);

      aclTensor* final_sum_ptr = t_sum_f32.get();
      auto t_sum2_f32 =
          ascend::MakeContigAclTensor(sum2_f32_buf, {R, C}, ACL_FLOAT);
      if (bias.has_value()) {
        auto t_b_in = ascend::OwnAclTensor(ascend::BuildAclTensor(*bias));
        auto t_b_f32 =
            ascend::MakeContigAclTensor(bias_f32_buf, {C}, ACL_FLOAT);
        auto t_b_bcast =
            ascend::MakeContigAclTensor(bias_f32_buf, {1, C}, ACL_FLOAT);
        ascend::RunCast(t_b_in.get(), ACL_FLOAT, t_b_f32.get(), stream);
        ascend::RunAdd(t_sum_f32.get(), t_b_bcast.get(), t_sum2_f32.get(),
                       stream);
        final_sum_ptr = t_sum2_f32.get();
      }

      if (out.IsContiguous()) {
        auto t_out_rc = ascend::MakeContigAclTensor(out.data(), {R, C}, dt);
        ascend::RunCast(final_sum_ptr, dt, t_out_rc.get(), stream);
      } else {
        auto t_out_rc = ascend::MakeContigAclTensor(out_c_buf, {R, C}, dt);
        ascend::RunCast(final_sum_ptr, dt, t_out_rc.get(), stream);
        auto t_out_c3 =
            ascend::MakeContigAclTensor(out_c_buf, {B_phys, T, C}, dt);
        auto t_out_dst = ascend::OwnAclTensor(ascend::BuildAclTensor(out));
        ascend::RunInplaceCopy(t_out_dst.get(), t_out_c3.get(), stream);
      }

      auto t_win_tail =
          ascend::MakeStridedAclTensor(static_cast<uint8_t*>(win_buf) + dt_sz,
                                       {R, C, Km1}, {C * K, K, 1}, dt);
      auto t_new_st = ascend::MakeContigAclTensor(new_st_buf, {R, C, Km1}, dt);
      ascend::RunInplaceCopy(t_new_st.get(), t_win_tail.get(), stream);
      if (final_conv_state.has_value()) {
        auto t_fcs =
            ascend::OwnAclTensor(ascend::BuildAclTensor(*final_conv_state));
        ascend::RunInplaceCopy(t_fcs.get(), t_new_st.get(), stream);
      } else {
        auto t_fidx_in =
            ascend::OwnAclTensor(ascend::BuildAclTensor(*final_state_indices));
        auto t_fidx_i64 =
            ascend::MakeContigAclTensor(final_i64_buf, {R}, ACL_INT64);
        ascend::RunCast(t_fidx_in.get(), ACL_INT64, t_fidx_i64.get(), stream);
        ascend::RunInplaceIndexCopy(t_state_pool.get(), 0, t_fidx_i64.get(),
                                    t_new_st.get(), stream);
      }
      return;
    }

    std::vector<int64_t> init_host(static_cast<size_t>(R));
    std::vector<int64_t> final_host(static_cast<size_t>(R));
    if (initial_state_indices.has_value()) {
      ascend::CopyIntVectorToHost(*initial_state_indices, init_host, stream);
    } else {
      for (int64_t r = 0; r < R; ++r) init_host[static_cast<size_t>(r)] = r;
    }
    if (final_state_indices.has_value()) {
      ascend::CopyIntVectorToHost(*final_state_indices, final_host, stream);
    } else {
      for (int64_t r = 0; r < R; ++r) final_host[static_cast<size_t>(r)] = r;
    }

    int64_t max_L = 0;
    for (int64_t r = 0; r < R; ++r) {
      int64_t L = cu_seqlens.has_value()
                      ? (cu_host[static_cast<size_t>(r + 1)] -
                         cu_host[static_cast<size_t>(r)])
                      : T;
      if (L > max_L) max_L = L;
    }

    const size_t total_qkv_bytes = static_cast<size_t>(B_phys * T * C) * dt_sz;
    const size_t w_f32_bytes = static_cast<size_t>(C * K) * sizeof(float);
    const size_t bias_f32_bytes = static_cast<size_t>(C) * sizeof(float);
    const size_t hist_kc_bytes =
        static_cast<size_t>(std::max<int64_t>(Km1, 1) * C) * dt_sz;
    const size_t ext_dt_bytes =
        static_cast<size_t>(std::max<int64_t>(Km1 + max_L, 1) * C) * dt_sz;
    const size_t ext_f32_bytes =
        static_cast<size_t>(std::max<int64_t>(Km1 + max_L, 1) * C) *
        sizeof(float);
    const size_t acc_f32_bytes =
        static_cast<size_t>(std::max<int64_t>(max_L, 1) * C) * sizeof(float);
    const size_t new_st_all_bytes =
        static_cast<size_t>(R * C * std::max<int64_t>(Km1, 1)) * dt_sz;

    const size_t total_temp =
        ascend::AlignUp(total_qkv_bytes) * 2 +
        ascend::AlignUp(w_f32_bytes) * 2 + ascend::AlignUp(bias_f32_bytes) +
        ascend::AlignUp(hist_kc_bytes) + ascend::AlignUp(ext_dt_bytes) +
        ascend::AlignUp(ext_f32_bytes) + ascend::AlignUp(acc_f32_bytes) * 3 +
        ascend::AlignUp(new_st_all_bytes);
    ascend::BumpArena temp(stream, total_temp, "causal_conv1d_prefill");

    void* qkv_c_buf = temp.Alloc(total_qkv_bytes);
    void* out_c_buf = temp.Alloc(total_qkv_bytes);
    void* w_ck_buf = temp.Alloc(w_f32_bytes);
    void* w_kc_buf = temp.Alloc(w_f32_bytes);
    void* bias_f32_buf = temp.Alloc(bias_f32_bytes);
    void* hist_kc_buf = temp.Alloc(hist_kc_bytes);
    void* ext_dt_buf = temp.Alloc(ext_dt_bytes);
    void* ext_f32_buf = temp.Alloc(ext_f32_bytes);
    void* acc_f32_buf = temp.Alloc(acc_f32_bytes);
    void* tmp_f32_buf = temp.Alloc(acc_f32_bytes);
    void* acc2_f32_buf = temp.Alloc(acc_f32_bytes);
    void* new_st_all_buf = temp.Alloc(new_st_all_bytes);

    void* qkv_ptr = const_cast<void*>(qkv.data());
    if (!qkv.IsContiguous()) {
      auto t_src = ascend::OwnAclTensor(ascend::BuildAclTensor(qkv));
      auto t_dst = ascend::MakeContigAclTensor(qkv_c_buf, {B_phys, T, C}, dt);
      ascend::RunInplaceCopy(t_dst.get(), t_src.get(), stream);
      qkv_ptr = qkv_c_buf;
    }
    void* out_ptr = out.IsContiguous() ? out.data() : out_c_buf;

    {
      auto t_w_in = ascend::OwnAclTensor(ascend::BuildAclTensor(weight));
      auto t_w_ck3 =
          ascend::MakeContigAclTensor(w_ck_buf, {C, 1, K}, ACL_FLOAT);
      ascend::RunCast(t_w_in.get(), ACL_FLOAT, t_w_ck3.get(), stream);
      auto t_w_tr =
          ascend::MakeStridedAclTensor(w_ck_buf, {K, C}, {1, K}, ACL_FLOAT);
      auto t_w_kc = ascend::MakeContigAclTensor(w_kc_buf, {K, C}, ACL_FLOAT);
      ascend::RunInplaceCopy(t_w_kc.get(), t_w_tr.get(), stream);
    }
    if (bias.has_value()) {
      auto t_b_in = ascend::OwnAclTensor(ascend::BuildAclTensor(*bias));
      auto t_b_f32 = ascend::MakeContigAclTensor(bias_f32_buf, {C}, ACL_FLOAT);
      ascend::RunCast(t_b_in.get(), ACL_FLOAT, t_b_f32.get(), stream);
    }

    const int64_t st_s0 = conv_state.stride(0);
    const int64_t st_s1 = conv_state.stride(1);
    const int64_t st_s2 = conv_state.stride(2);

    for (int64_t r = 0; r < R; ++r) {
      const int64_t t0 =
          cu_seqlens.has_value() ? cu_host[static_cast<size_t>(r)] : r * T;
      const int64_t L = cu_seqlens.has_value()
                            ? (cu_host[static_cast<size_t>(r + 1)] - t0)
                            : T;
      const int64_t src_slot = init_host[static_cast<size_t>(r)];
      auto* state_in_ptr = static_cast<uint8_t*>(conv_state.data()) +
                           static_cast<size_t>(src_slot * st_s0) * dt_sz;
      auto* new_st_r_ptr = static_cast<uint8_t*>(new_st_all_buf) +
                           static_cast<size_t>(r * C * Km1) * dt_sz;

      if (L == 0) {
        if (Km1 > 0) {
          auto t_src_st = ascend::MakeStridedAclTensor(state_in_ptr, {C, Km1},
                                                       {st_s1, st_s2}, dt);
          auto t_dst_st =
              ascend::MakeContigAclTensor(new_st_r_ptr, {C, Km1}, dt);
          ascend::RunInplaceCopy(t_dst_st.get(), t_src_st.get(), stream);
        }
        continue;
      }

      auto* qkv_r_ptr =
          static_cast<uint8_t*>(qkv_ptr) + static_cast<size_t>(t0 * C) * dt_sz;
      auto* out_r_ptr =
          static_cast<uint8_t*>(out_ptr) + static_cast<size_t>(t0 * C) * dt_sz;

      void* seq_dt_ptr = qkv_r_ptr;
      if (Km1 > 0) {
        auto t_st_tr = ascend::MakeStridedAclTensor(state_in_ptr, {Km1, C},
                                                    {st_s2, st_s1}, dt);
        auto t_hist_kc = ascend::MakeContigAclTensor(hist_kc_buf, {Km1, C}, dt);
        ascend::RunInplaceCopy(t_hist_kc.get(), t_st_tr.get(), stream);

        auto t_ext = ascend::MakeContigAclTensor(ext_dt_buf, {Km1 + L, C}, dt);
        aclTensor* raw_h =
            ascend::MakeRawContigAclTensor(hist_kc_buf, {Km1, C}, dt);
        aclTensor* raw_x =
            ascend::MakeRawContigAclTensor(qkv_r_ptr, {L, C}, dt);
        ascend::RunCat2(raw_h, raw_x, 0, t_ext.get(), stream);
        seq_dt_ptr = ext_dt_buf;

        auto* tail_ptr = static_cast<uint8_t*>(ext_dt_buf) +
                         static_cast<size_t>(L * C) * dt_sz;
        auto t_tail_tr =
            ascend::MakeStridedAclTensor(tail_ptr, {C, Km1}, {1, C}, dt);
        auto t_new_st_r =
            ascend::MakeContigAclTensor(new_st_r_ptr, {C, Km1}, dt);
        ascend::RunInplaceCopy(t_new_st_r.get(), t_tail_tr.get(), stream);
      }

      auto t_seq_dt = ascend::MakeContigAclTensor(seq_dt_ptr, {Km1 + L, C}, dt);
      auto t_seq_f32 =
          ascend::MakeContigAclTensor(ext_f32_buf, {Km1 + L, C}, ACL_FLOAT);
      ascend::RunCast(t_seq_dt.get(), ACL_FLOAT, t_seq_f32.get(), stream);

      auto t_acc = ascend::MakeContigAclTensor(acc_f32_buf, {L, C}, ACL_FLOAT);
      auto t_tmp = ascend::MakeContigAclTensor(tmp_f32_buf, {L, C}, ACL_FLOAT);
      auto t_acc2 =
          ascend::MakeContigAclTensor(acc2_f32_buf, {L, C}, ACL_FLOAT);
      for (int64_t j = 0; j < K; ++j) {
        auto* slice_ptr = static_cast<uint8_t*>(ext_f32_buf) +
                          static_cast<size_t>(j * C) * sizeof(float);
        auto* wj_ptr = static_cast<uint8_t*>(w_kc_buf) +
                       static_cast<size_t>(j * C) * sizeof(float);
        auto t_sl = ascend::MakeContigAclTensor(slice_ptr, {L, C}, ACL_FLOAT);
        auto t_wj = ascend::MakeContigAclTensor(wj_ptr, {1, C}, ACL_FLOAT);
        if (j == 0) {
          ascend::RunMul(t_sl.get(), t_wj.get(), t_acc.get(), stream);
        } else {
          ascend::RunMul(t_sl.get(), t_wj.get(), t_tmp.get(), stream);
          ascend::RunAdd(t_acc.get(), t_tmp.get(), t_acc2.get(), stream);
          ascend::RunInplaceCopy(t_acc.get(), t_acc2.get(), stream);
        }
      }
      if (bias.has_value()) {
        auto t_b_bcast =
            ascend::MakeContigAclTensor(bias_f32_buf, {1, C}, ACL_FLOAT);
        ascend::RunAdd(t_acc.get(), t_b_bcast.get(), t_acc2.get(), stream);
        ascend::RunInplaceCopy(t_acc.get(), t_acc2.get(), stream);
      }
      auto t_out_r = ascend::MakeContigAclTensor(out_r_ptr, {L, C}, dt);
      ascend::RunCast(t_acc.get(), dt, t_out_r.get(), stream);
    }

    if (!out.IsContiguous()) {
      auto t_src = ascend::MakeContigAclTensor(out_c_buf, {B_phys, T, C}, dt);
      auto t_dst = ascend::OwnAclTensor(ascend::BuildAclTensor(out));
      ascend::RunInplaceCopy(t_dst.get(), t_src.get(), stream);
    }

    if (Km1 > 0) {
      if (final_conv_state.has_value()) {
        auto t_src =
            ascend::MakeContigAclTensor(new_st_all_buf, {R, C, Km1}, dt);
        auto t_dst =
            ascend::OwnAclTensor(ascend::BuildAclTensor(*final_conv_state));
        ascend::RunInplaceCopy(t_dst.get(), t_src.get(), stream);
      } else {
        for (int64_t r = 0; r < R; ++r) {
          const int64_t dst_slot = final_host[static_cast<size_t>(r)];
          auto* src_ptr = static_cast<uint8_t*>(new_st_all_buf) +
                          static_cast<size_t>(r * C * Km1) * dt_sz;
          auto* dst_ptr = static_cast<uint8_t*>(conv_state.data()) +
                          static_cast<size_t>(dst_slot * st_s0) * dt_sz;
          auto t_src = ascend::MakeContigAclTensor(src_ptr, {C, Km1}, dt);
          auto t_dst = ascend::MakeStridedAclTensor(dst_ptr, {C, Km1},
                                                    {st_s1, st_s2}, dt);
          ascend::RunInplaceCopy(t_dst.get(), t_src.get(), stream);
        }
      }
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_CAUSAL_CONV1D_KERNEL_H_
