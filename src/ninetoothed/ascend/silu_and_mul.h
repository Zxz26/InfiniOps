#ifndef INFINI_OPS_NINETOOTHED_ASCEND_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_SILU_AND_MUL_H_

#include <cstdint>
#include <stdexcept>

#include "acl/acl.h"
#include "base/silu_and_mul.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kAscend, 9> : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;

  using SiluAndMul::operator();

  static bool supports(const Tensor input, const Tensor out) {
    const auto dt = input.dtype();
    if ((dt != DataType::kBFloat16 && dt != DataType::kFloat16) ||
        out.dtype() != dt || input.ndim() < 2 || out.ndim() != input.ndim() ||
        !input.IsContiguous() || !out.IsContiguous() ||
        input.size(-1) != 2 * out.size(-1) || out.numel() == 0) {
      return false;
    }
    for (size_t i = 0; i + 1 < input.ndim(); ++i) {
      if (input.size(i) != out.size(i)) return false;
    }
    // Native ACLNN overtakes the AscendC kernel above 256 rows on 910B2.
    return out.numel() / out.size(-1) <= 256;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t d = static_cast<int64_t>(out.size(-1));
    const int64_t m = static_cast<int64_t>(out.numel()) / d;
    const int64_t gate_ptr = reinterpret_cast<int64_t>(input.data());
    const int64_t up_ptr = gate_ptr + d * 2;
    const auto launch = (input.dtype() == DataType::kFloat16)
                            ? launch_nt_ascend_silu_and_mul_fp16
                            : launch_nt_ascend_silu_and_mul_bf16;
    const int rc =
        launch(gate_ptr, up_ptr, reinterpret_cast<int64_t>(out.data()), m, d,
               2 * d, 1, m, d, 2 * d, 1, m, d, d, 1, stream);
    if (rc != 0) {
      throw std::runtime_error("NineToothed Ascend `SiluAndMul` launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_SILU_AND_MUL_H_
