#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

namespace py = pybind11;
using namespace infini::ops;

static DataType parse_dtype(const std::string& name) {
  if (name == "torch.bfloat16") return DataType::kBFloat16;
  if (name == "torch.float16") return DataType::kFloat16;
  if (name == "torch.int32") return DataType::kInt32;
  if (name == "torch.int64") return DataType::kInt64;
  throw std::invalid_argument("unsupported dtype: " + name);
}

static py::object bind_op(std::string op, py::list owners, int slot,
                          uintptr_t stream, bool bias, std::string mode,
                          bool inspect) {
  std::vector<Tensor> t;
  t.reserve(owners.size());
  for (auto obj : owners) {
    t.emplace_back(
        reinterpret_cast<void*>(obj.attr("data_ptr")().cast<uintptr_t>()),
        obj.attr("shape").cast<std::vector<size_t>>(),
        parse_dtype(py::str(obj.attr("dtype")).cast<std::string>()),
        Device{Device::Type::kIluvatar, 0},
        obj.attr("stride")().cast<std::vector<ptrdiff_t>>());
  }

  Handle handle;
  handle.set_stream(reinterpret_cast<void*>(stream));
  Config cfg = Config::Automatic();
  if (slot >= 0) {
    cfg.set_implementation_index(slot);
  }

  return py::cpp_function([=]() -> std::string {
    (void)owners;  // Keep Python tensor storage alive while callable exists.
    auto invoke = [&](auto* tag, const auto&... args) -> std::string {
      using Op = std::remove_pointer_t<decltype(tag)>;
      FlashAttnWithKvcacheConfig attn_cfg(
          op == "decode" ? std::stoll(mode) : 0);
      attn_cfg.set_implementation_index(cfg.implementation_index());
      const Config& active =
          (op == "decode") ? static_cast<const Config&>(attn_cfg) : cfg;
      if (inspect) {
        return typeid(*Op::Make(active, args...)).name();
      }
      Op::Call(handle, active, args...);
      return {};
    };

    const std::optional<Tensor> none;
    if (op == "add") {
      return invoke(static_cast<Add*>(nullptr), t[0], t[1], 1.0, t[2]);
    }
    if (op == "gelu") {
      return invoke(static_cast<Gelu*>(nullptr), t[0], mode, t[1]);
    }
    if (op == "layer") {
      return invoke(static_cast<LayerNorm*>(nullptr), t[0], t[1],
                    std::optional<Tensor>{t[2]}, 1e-5f, t[3]);
    }
    if (op == "conv") {
      const std::vector<int64_t> step{static_cast<int64_t>(t[1].size(2)),
                                      static_cast<int64_t>(t[1].size(3))};
      const std::vector<int64_t> zero{0, 0};
      const std::vector<int64_t> one{1, 1};
      return invoke(static_cast<Convolution*>(nullptr), t[0], t[1],
                    bias ? std::optional<Tensor>{t[2]} : std::nullopt, step,
                    zero, one, false, zero, int64_t{1}, t.back());
    }
    if (op == "rope") {
      const bool single_q = (t.size() == 3);
      return invoke(static_cast<RotaryEmbedding*>(nullptr), t[0], t[1],
                    single_q ? none : std::optional<Tensor>{t[2]},
                    single_q ? t[2] : t[3], int64_t{128}, true, int64_t{0},
                    false);
    }
    if (op == "prefill") {
      return invoke(static_cast<FlashAttnVarlenFunc*>(nullptr), t[0], t[1],
                    t[2], t[3], t[3], none, std::optional<Tensor>{t[4]},
                    static_cast<int64_t>(t[0].size(0)),
                    static_cast<int64_t>(t[4].size(1) * 256), 0.0,
                    std::optional<double>{1.0 / std::sqrt(128.0)}, true,
                    std::vector<int64_t>{-1, -1}, 0.0, false, false, t[5], none,
                    none);
    }
    if (op == "decode") {
      return invoke(static_cast<FlashAttnWithKvcache*>(nullptr), t[0], t[1],
                    t[2], none, none, none, none, std::optional<Tensor>{t[3]},
                    none, none, std::optional<Tensor>{t[4]}, none,
                    std::optional<double>{1.0 / std::sqrt(128.0)}, true,
                    std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false,
                    t[5], none);
    }
    if (op == "vision") {
      return invoke(static_cast<FlashAttnWithKvcache*>(nullptr), t[0], t[1],
                    t[2], none, none, none, none, none, none, none, none, none,
                    std::optional<double>{1.0 / std::sqrt(72.0)}, false,
                    std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false,
                    t[3], none);
    }
    throw std::invalid_argument("unknown operator: " + op);
  });
}

PYBIND11_MODULE(iluvatar_ops_harness, m) {
  m.def("bind", &bind_op);
}
