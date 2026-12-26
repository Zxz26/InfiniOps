#ifndef INFINI_OPS_ASCEND_MROPE_KERNEL_H_
#define INFINI_OPS_ASCEND_MROPE_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "base/mrope.h"
#include "data_type.h"
#include "native/ascend/aclnn_helpers_.h"
#include "native/ascend/common.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Mrope, Device::Type::kAscend> : public Mrope {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor cos, const Tensor sin,
           const Tensor p, int head, int rot, int st, int sh, int sw,
           bool interleaved, Tensor qo, Tensor ko)
      : Mrope(q, k, cos, sin, p, head, rot, st, sh, sw, interleaved, qo, ko),
        head_(head),
        rot_(rot),
        st_(st),
        sh_(sh),
        sw_(sw),
        interleaved_(interleaved) {
    if (rot_ > 0 && p.ndim() == 2) {
      const int half = rot_ / 2;
      std::vector<float> masks(3 * static_cast<size_t>(half), 0.0f);
      for (int i = 0; i < half; ++i) {
        int axis = 0;
        if (interleaved_) {
          if (i % 3 == 1 && i < 3 * sh_) {
            axis = 1;
          } else if (i % 3 == 2 && i < 3 * sw_) {
            axis = 2;
          } else {
            axis = 0;
          }
        } else {
          if (i < st_) {
            axis = 0;
          } else if (i < st_ + sh_) {
            axis = 1;
          } else {
            axis = 2;
          }
        }
        masks[static_cast<size_t>(axis * half + i)] = 1.0f;
      }
      const size_t bytes = masks.size() * sizeof(float);
      ascend::RequireAcl(
          aclrtMalloc(&axis_masks_dev_, bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
          "Mrope alloc axis_masks");
      ascend::RequireAcl(aclrtMemcpy(axis_masks_dev_, bytes, masks.data(),
                                     bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                         "Mrope upload axis_masks");
    }
  }

  ~Operator() override {
    if (axis_masks_dev_ && ascend::IsAclRuntimeAlive()) {
      (void)aclrtFree(axis_masks_dev_);
      axis_masks_dev_ = nullptr;
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor k, const Tensor cos,
                  const Tensor sin, const Tensor p, int head, int rot, int st,
                  int sh, int sw, bool interleaved, Tensor qo,
                  Tensor ko) const override {
    (void)st;
    (void)sh;
    (void)sw;
    (void)interleaved;
    const int64_t T = static_cast<int64_t>(q.size(0));
    if (T == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);

    // Copy full tensors first so unrotated tail [rot, head) is preserved.
    if (q.data() != qo.data()) {
      auto t_q = ascend::OwnAclTensor(ascend::BuildAclTensor(q));
      auto t_qo = ascend::OwnAclTensor(ascend::BuildAclTensor(qo));
      ascend::RunInplaceCopy(t_qo.get(), t_q.get(), stream);
    }
    if (k.data() != ko.data()) {
      auto t_k = ascend::OwnAclTensor(ascend::BuildAclTensor(k));
      auto t_ko = ascend::OwnAclTensor(ascend::BuildAclTensor(ko));
      ascend::RunInplaceCopy(t_ko.get(), t_k.get(), stream);
    }
    if (rot == 0) return;

    const int64_t half = rot / 2;
    const int64_t Hq = static_cast<int64_t>(q.size(1)) / head;
    const int64_t Hk = static_cast<int64_t>(k.size(1)) / head;
    const int64_t Hmax = std::max(Hq, Hk);
    const aclDataType dt = ascend::ToAclDtype(q.dtype());
    const size_t dt_sz = kDataTypeToSize.at(q.dtype());

    const size_t pos_bytes = static_cast<size_t>(T) * sizeof(int64_t);
    const size_t cs_dt_bytes = static_cast<size_t>(T * half) * dt_sz;
    const size_t cs_f32_bytes = static_cast<size_t>(T * half) * sizeof(float);
    const size_t rot_f32_bytes =
        static_cast<size_t>(T * Hmax * half) * sizeof(float);
    const size_t rot_dt_bytes = static_cast<size_t>(T * Hmax * half) * dt_sz;

    const size_t total_temp =
        ascend::AlignUp(pos_bytes) + ascend::AlignUp(cs_dt_bytes) * 2 +
        ascend::AlignUp(cs_f32_bytes) * 5 + ascend::AlignUp(rot_f32_bytes) * 6 +
        ascend::AlignUp(rot_dt_bytes) * 2;
    ascend::BumpArena temp(stream, total_temp, "mrope_temp");

    void* pos_i64_buf = temp.Alloc(pos_bytes);
    void* cos_dt_buf = temp.Alloc(cs_dt_bytes);
    void* sin_dt_buf = temp.Alloc(cs_dt_bytes);
    void* cos_sel_f32_buf = temp.Alloc(cs_f32_bytes);
    void* sin_sel_f32_buf = temp.Alloc(cs_f32_bytes);
    void* cs_ax_f32_buf = temp.Alloc(cs_f32_bytes);
    void* cs_masked_buf = temp.Alloc(cs_f32_bytes);
    void* cs_acc_buf = temp.Alloc(cs_f32_bytes);

    void* x1_f32_buf = temp.Alloc(rot_f32_bytes);
    void* x2_f32_buf = temp.Alloc(rot_f32_bytes);
    void* t1_f32_buf = temp.Alloc(rot_f32_bytes);
    void* t2_f32_buf = temp.Alloc(rot_f32_bytes);
    void* o1_f32_buf = temp.Alloc(rot_f32_bytes);
    void* o2_f32_buf = temp.Alloc(rot_f32_bytes);
    void* o1_dt_buf = temp.Alloc(rot_dt_bytes);
    void* o2_dt_buf = temp.Alloc(rot_dt_bytes);

    auto t_cos_tbl = ascend::OwnAclTensor(ascend::BuildAclTensor(cos));
    auto t_sin_tbl = ascend::OwnAclTensor(ascend::BuildAclTensor(sin));
    auto t_pos_i64 = ascend::MakeContigAclTensor(pos_i64_buf, {T}, ACL_INT64);
    auto t_cos_dt = ascend::MakeContigAclTensor(cos_dt_buf, {T, half}, dt);
    auto t_sin_dt = ascend::MakeContigAclTensor(sin_dt_buf, {T, half}, dt);
    auto t_cos_sel =
        ascend::MakeContigAclTensor(cos_sel_f32_buf, {T, half}, ACL_FLOAT);
    auto t_sin_sel =
        ascend::MakeContigAclTensor(sin_sel_f32_buf, {T, half}, ACL_FLOAT);

    if (p.ndim() == 1) {
      auto t_p = ascend::OwnAclTensor(ascend::BuildAclTensor(p));
      ascend::RunCast(t_p.get(), ACL_INT64, t_pos_i64.get(), stream);
      ascend::RunIndexSelect(t_cos_tbl.get(), 0, t_pos_i64.get(),
                             t_cos_dt.get(), stream);
      ascend::RunIndexSelect(t_sin_tbl.get(), 0, t_pos_i64.get(),
                             t_sin_dt.get(), stream);
      ascend::RunCast(t_cos_dt.get(), ACL_FLOAT, t_cos_sel.get(), stream);
      ascend::RunCast(t_sin_dt.get(), ACL_FLOAT, t_sin_sel.get(), stream);
    } else {
      const size_t p_elem_sz = kDataTypeToSize.at(p.dtype());
      const aclDataType p_dt = ascend::ToAclDtype(p.dtype());
      auto t_ax_f32 =
          ascend::MakeContigAclTensor(cs_ax_f32_buf, {T, half}, ACL_FLOAT);
      auto t_masked =
          ascend::MakeContigAclTensor(cs_masked_buf, {T, half}, ACL_FLOAT);
      auto t_acc =
          ascend::MakeContigAclTensor(cs_acc_buf, {T, half}, ACL_FLOAT);
      for (int ax = 0; ax < 3; ++ax) {
        auto* row_ptr = static_cast<uint8_t*>(const_cast<void*>(p.data())) +
                        static_cast<size_t>(ax) *
                            static_cast<size_t>(p.stride(0)) * p_elem_sz;
        auto t_row =
            ascend::MakeStridedAclTensor(row_ptr, {T}, {p.stride(1)}, p_dt);
        ascend::RunCast(t_row.get(), ACL_INT64, t_pos_i64.get(), stream);
        auto* mask_ptr = static_cast<uint8_t*>(axis_masks_dev_) +
                         static_cast<size_t>(ax * half) * sizeof(float);
        auto t_mask =
            ascend::MakeContigAclTensor(mask_ptr, {1, half}, ACL_FLOAT);

        ascend::RunIndexSelect(t_cos_tbl.get(), 0, t_pos_i64.get(),
                               t_cos_dt.get(), stream);
        ascend::RunCast(t_cos_dt.get(), ACL_FLOAT, t_ax_f32.get(), stream);
        if (ax == 0) {
          ascend::RunMul(t_ax_f32.get(), t_mask.get(), t_cos_sel.get(), stream);
        } else {
          ascend::RunMul(t_ax_f32.get(), t_mask.get(), t_masked.get(), stream);
          ascend::RunAdd(t_cos_sel.get(), t_masked.get(), t_acc.get(), stream);
          ascend::RunInplaceCopy(t_cos_sel.get(), t_acc.get(), stream);
        }

        ascend::RunIndexSelect(t_sin_tbl.get(), 0, t_pos_i64.get(),
                               t_sin_dt.get(), stream);
        ascend::RunCast(t_sin_dt.get(), ACL_FLOAT, t_ax_f32.get(), stream);
        if (ax == 0) {
          ascend::RunMul(t_ax_f32.get(), t_mask.get(), t_sin_sel.get(), stream);
        } else {
          ascend::RunMul(t_ax_f32.get(), t_mask.get(), t_masked.get(), stream);
          ascend::RunAdd(t_sin_sel.get(), t_masked.get(), t_acc.get(), stream);
          ascend::RunInplaceCopy(t_sin_sel.get(), t_acc.get(), stream);
        }
      }
    }

    auto t_cos_bcast =
        ascend::MakeContigAclTensor(cos_sel_f32_buf, {T, 1, half}, ACL_FLOAT);
    auto t_sin_bcast =
        ascend::MakeContigAclTensor(sin_sel_f32_buf, {T, 1, half}, ACL_FLOAT);

    auto rotate_one = [&](const Tensor& in_t, Tensor& out_t, int64_t H) {
      if (H == 0) return;
      const std::vector<int64_t> sh3{T, H, half};
      const std::vector<int64_t> in_st{in_t.stride(0), head, 1};
      const std::vector<int64_t> out_st{out_t.stride(0), head, 1};
      auto* in_base = static_cast<uint8_t*>(const_cast<void*>(in_t.data()));
      auto* out_base = static_cast<uint8_t*>(out_t.data());
      auto t_in1 = ascend::MakeStridedAclTensor(in_base, sh3, in_st, dt);
      auto t_in2 = ascend::MakeStridedAclTensor(
          in_base + static_cast<size_t>(half) * dt_sz, sh3, in_st, dt);
      auto t_out1 = ascend::MakeStridedAclTensor(out_base, sh3, out_st, dt);
      auto t_out2 = ascend::MakeStridedAclTensor(
          out_base + static_cast<size_t>(half) * dt_sz, sh3, out_st, dt);

      auto t_x1 = ascend::MakeContigAclTensor(x1_f32_buf, sh3, ACL_FLOAT);
      auto t_x2 = ascend::MakeContigAclTensor(x2_f32_buf, sh3, ACL_FLOAT);
      auto t_t1 = ascend::MakeContigAclTensor(t1_f32_buf, sh3, ACL_FLOAT);
      auto t_t2 = ascend::MakeContigAclTensor(t2_f32_buf, sh3, ACL_FLOAT);
      auto t_o1 = ascend::MakeContigAclTensor(o1_f32_buf, sh3, ACL_FLOAT);
      auto t_o2 = ascend::MakeContigAclTensor(o2_f32_buf, sh3, ACL_FLOAT);
      auto t_o1_dt = ascend::MakeContigAclTensor(o1_dt_buf, sh3, dt);
      auto t_o2_dt = ascend::MakeContigAclTensor(o2_dt_buf, sh3, dt);

      ascend::RunCast(t_in1.get(), ACL_FLOAT, t_x1.get(), stream);
      ascend::RunCast(t_in2.get(), ACL_FLOAT, t_x2.get(), stream);

      ascend::RunMul(t_x1.get(), t_cos_bcast.get(), t_t1.get(), stream);
      ascend::RunMul(t_x2.get(), t_sin_bcast.get(), t_t2.get(), stream);
      ascend::RunSub(t_t1.get(), t_t2.get(), t_o1.get(), stream);

      ascend::RunMul(t_x2.get(), t_cos_bcast.get(), t_t1.get(), stream);
      ascend::RunMul(t_x1.get(), t_sin_bcast.get(), t_t2.get(), stream);
      ascend::RunAdd(t_t1.get(), t_t2.get(), t_o2.get(), stream);

      ascend::RunCast(t_o1.get(), dt, t_o1_dt.get(), stream);
      ascend::RunCast(t_o2.get(), dt, t_o2_dt.get(), stream);
      ascend::RunInplaceCopy(t_out1.get(), t_o1_dt.get(), stream);
      ascend::RunInplaceCopy(t_out2.get(), t_o2_dt.get(), stream);
    };

    rotate_one(q, qo, Hq);
    rotate_one(k, ko, Hk);
  }

 private:
  int head_{0};
  int rot_{0};
  int st_{0};
  int sh_{0};
  int sw_{0};
  bool interleaved_{false};
  void* axis_masks_dev_{nullptr};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_MROPE_KERNEL_H_
