#ifndef INFINI_OPS_NINETOOTHED_OPS_SILU_AND_MUL_DISPATCH_H_
#define INFINI_OPS_NINETOOTHED_OPS_SILU_AND_MUL_DISPATCH_H_

#include <cstddef>
#include <cstdint>

#include "base/silu_and_mul.h"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops::ninetoothed {

enum class SiluAndMulMode {
  kPtr2D,
  kTile2D,
};

template <typename Traits>
class SiluAndMulDispatch : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;

  using SiluAndMul::operator();

  static bool supports(const Tensor input, Tensor out) {
    if (input.ndim() < 2 || input.ndim() != out.ndim() ||
        !all_on_device(Traits::kDevice, input, out) ||
        !all_same_dtype(input, out) || !all_contiguous(input, out) ||
        !all_aligned_16(input, out)) {
      return false;
    }
    for (std::size_t axis = 0; axis + 1 < input.ndim(); ++axis) {
      if (input.size(axis) != out.size(axis)) {
        return false;
      }
    }

    const int64_t half_width = dim(out, -1);
    if (half_width < Traits::kMinHalfWidth || half_width % 16 != 0 ||
        dim(input, -1) != 2 * half_width) {
      return false;
    }
    const int64_t rows = count(out) / half_width;
    const bool rows_ok =
        rows >= Traits::kMinRows ||
        (Traits::kAllowRow16Wide && rows == 16 && half_width >= 16384);
    if (!rows_ok) {
      return false;
    }
    if constexpr (Traits::kMaxInputElems > 0) {
      if (count(input) > Traits::kMaxInputElems) {
        return false;
      }
    }
    return true;
  }

  void operator()(const Tensor input, Tensor out) const override {
    using Arg = TritonArg<typename Traits::View>;

    const int64_t half_width = dim(out, -1);
    const int64_t rows = count(out) / half_width;
    const uint64_t grid =
        static_cast<uint64_t>(rows) * div_up(half_width, Traits::kBlock);

    if constexpr (Traits::kMode == SiluAndMulMode::kPtr2D) {
      launch_by_dtype<typename Traits::View>(
          Traits::bf16(), Traits::fp16(), input, grid, stream_,
          {Arg{input.data(), {rows, half_width}, {0, 0}}, Arg{&half_width},
           Arg{out.data(), {rows, half_width}, {half_width, 1}}});
    } else {
      const auto* base = static_cast<const uint8_t*>(input.data());
      const Arg gate{base, {rows, half_width}, {2 * half_width, 1}};
      const Arg up{
          base + half_width * 2, {rows, half_width}, {2 * half_width, 1}};
      const Arg dst{out.data(), {rows, half_width}, {half_width, 1}};
      launch_by_dtype<typename Traits::View>(Traits::bf16(), Traits::fp16(),
                                             input, grid, stream_,
                                             {gate, up, dst});
    }
  }
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_OPS_SILU_AND_MUL_DISPATCH_H_
