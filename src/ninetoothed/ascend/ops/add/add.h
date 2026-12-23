#ifndef INFINI_OPS_NINETOOTHED_ASCEND_ADD_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_ADD_H_

#include <cstdint>
#include <stdexcept>

#include "acl/acl.h"
#include "base/add.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Add, Device::Type::kAscend, 9> : public Add {
 public:
  using Add::Add;

  using Add::operator();

  static bool supports(const Tensor input, const Tensor other,
                       const double /*alpha*/, const Tensor out) {
    const auto dt = input.dtype();
    if ((dt != DataType::kBFloat16 && dt != DataType::kFloat16) ||
        other.dtype() != dt || out.dtype() != dt) {
      return false;
    }
    if (!input.IsContiguous() || !other.IsContiguous() || !out.IsContiguous()) {
      return false;
    }
    if (out.numel() == 0) return false;
    if (input.shape() == other.shape() && input.shape() == out.shape()) {
      return true;
    }
    // Native ACLNN overtakes 1D-broadcast add above 2048 rows on 910B2.
    if (other.ndim() == 1 && input.ndim() >= 2 &&
        input.shape() == out.shape() && input.size(-1) == other.size(0) &&
        out.numel() / out.size(-1) <= 2048) {
      return true;
    }
    return false;
  }

  static bool supports(const Tensor input, const Tensor other,
                       const Tensor out) {
    return supports(input, other, 1.0, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor other, const double alpha,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const float alpha_f = static_cast<float>(alpha);
    const bool is_fp16 = (input.dtype() == DataType::kFloat16);
    int rc = 0;
    if (input.shape() == other.shape()) {
      const int64_t n = static_cast<int64_t>(out.numel());
      if (alpha == 1.0) {
        const auto launch = is_fp16 ? launch_nt_ascend_add_1d_unit_fp16
                                    : launch_nt_ascend_add_1d_unit_bf16;
        rc = launch(reinterpret_cast<int64_t>(input.data()),
                    reinterpret_cast<int64_t>(other.data()),
                    reinterpret_cast<int64_t>(out.data()), n, 1, n, 1, n, 1,
                    stream);
      } else {
        const auto launch = is_fp16 ? launch_nt_ascend_add_1d_fp16
                                    : launch_nt_ascend_add_1d_bf16;
        rc = launch(reinterpret_cast<int64_t>(input.data()),
                    reinterpret_cast<int64_t>(other.data()), alpha_f,
                    reinterpret_cast<int64_t>(out.data()), n, 1, n, 1, n, 1,
                    stream);
      }
    } else {
      const int64_t k = static_cast<int64_t>(out.size(-1));
      const int64_t m = static_cast<int64_t>(out.numel()) / k;
      if (alpha == 1.0) {
        const auto launch = is_fp16 ? launch_nt_ascend_bias_add_2d_unit_fp16
                                    : launch_nt_ascend_bias_add_2d_unit_bf16;
        rc = launch(reinterpret_cast<int64_t>(input.data()),
                    reinterpret_cast<int64_t>(other.data()),
                    reinterpret_cast<int64_t>(out.data()), m, k, k, 1, k, 1, m,
                    k, k, 1, stream);
      } else {
        const auto launch = is_fp16 ? launch_nt_ascend_bias_add_2d_fp16
                                    : launch_nt_ascend_bias_add_2d_bf16;
        rc = launch(reinterpret_cast<int64_t>(input.data()),
                    reinterpret_cast<int64_t>(other.data()), alpha_f,
                    reinterpret_cast<int64_t>(out.data()), m, k, k, 1, k, 1, m,
                    k, k, 1, stream);
      }
    }
    if (rc != 0) {
      throw std::runtime_error("NineToothed Ascend `Add` launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_ADD_H_
