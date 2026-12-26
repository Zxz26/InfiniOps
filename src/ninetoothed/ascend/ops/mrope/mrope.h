#ifndef INFINI_OPS_NINETOOTHED_ASCEND_MROPE_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_MROPE_H_

#include <cstdint>
#include <stdexcept>

#include "acl/acl.h"
#include "base/mrope.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Mrope, Device::Type::kAscend, 9> : public Mrope {
 public:
  using Mrope::Mrope;

  static bool supports(const Tensor q, const Tensor k, const Tensor cos,
                       const Tensor sin, const Tensor p, int head, int rot,
                       int st, int sh, int sw, bool /*interleaved*/,
                       const Tensor qo, const Tensor ko) {
    if (q.device().type() != Device::Type::kAscend) return false;
    const auto dt = q.dtype();
    if (dt != DataType::kBFloat16 && dt != DataType::kFloat16) return false;
    if (k.dtype() != dt || cos.dtype() != dt || sin.dtype() != dt ||
        qo.dtype() != dt || ko.dtype() != dt) {
      return false;
    }
    if (p.dtype() != DataType::kInt32 && p.dtype() != DataType::kInt64) {
      return false;
    }
    if (head <= 0 || head > 512 || rot < 0 || rot > head || rot > 128 ||
        (rot % 32) != 0) {
      return false;
    }
    if (st < 0 || sh < 0 || sw < 0 || st + sh + sw != rot / 2) {
      return false;
    }
    if (q.ndim() != 2 || k.ndim() != 2 || qo.ndim() != 2 || ko.ndim() != 2 ||
        cos.ndim() != 2 || sin.ndim() != 2) {
      return false;
    }
    if (q.stride(1) != 1 || k.stride(1) != 1 || qo.stride(1) != 1 ||
        ko.stride(1) != 1 || cos.stride(1) != 1 || sin.stride(1) != 1) {
      return false;
    }
    if (q.size(0) > 4096 && (q.data() != qo.data() || k.data() != ko.data())) {
      return false;
    }
    return (p.ndim() == 1 || (p.ndim() == 2 && p.size(0) == 3));
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor k, const Tensor cos,
                  const Tensor sin, const Tensor p, int head, int rot, int st,
                  int sh, int sw, bool interleaved, Tensor qo,
                  Tensor ko) const override {
    const int64_t num_tokens = static_cast<int64_t>(q.size(0));
    if (num_tokens == 0) return;
    const int64_t hq = static_cast<int64_t>(q.size(1)) / head;
    const int64_t hk = static_cast<int64_t>(k.size(1)) / head;
    const int64_t p_stride0 = static_cast<int64_t>(p.stride(0));
    const int64_t p_stride1 =
        p.ndim() == 2 ? static_cast<int64_t>(p.stride(1)) : 0;
    const int32_t p_is_i32 = p.dtype() == DataType::kInt32 ? 1 : 0;

    const auto launch = q.dtype() == DataType::kFloat16
                            ? launch_nt_ascend_mrope_fp16
                            : launch_nt_ascend_mrope_bf16;
    const int status = launch(
        reinterpret_cast<int64_t>(q.data()),
        reinterpret_cast<int64_t>(k.data()),
        reinterpret_cast<int64_t>(cos.data()),
        reinterpret_cast<int64_t>(sin.data()),
        reinterpret_cast<int64_t>(p.data()),
        reinterpret_cast<int64_t>(qo.data()),
        reinterpret_cast<int64_t>(ko.data()), num_tokens, hq, hk, head, rot,
        static_cast<int64_t>(cos.size(0)), static_cast<int64_t>(q.stride(0)),
        static_cast<int64_t>(k.stride(0)), static_cast<int64_t>(qo.stride(0)),
        static_cast<int64_t>(ko.stride(0)), static_cast<int64_t>(cos.stride(0)),
        static_cast<int64_t>(sin.stride(0)), p_stride0, p_stride1,
        static_cast<int32_t>(p.ndim()), p_is_i32, st, sh, sw,
        interleaved ? 1 : 0, static_cast<aclrtStream>(stream_));
    if (status != 0) {
      throw std::runtime_error("NineToothed Ascend Mrope launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_MROPE_H_
