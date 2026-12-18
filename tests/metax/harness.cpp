#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

namespace py = pybind11;
using namespace infini::ops;

namespace {

Tensor ToTensor(py::handle obj) {
  const auto dtype_name = py::str(obj.attr("dtype")).cast<std::string>();
  DataType dtype;
  if (dtype_name == "torch.bfloat16") {
    dtype = DataType::kBFloat16;
  } else if (dtype_name == "torch.float16") {
    dtype = DataType::kFloat16;
  } else if (dtype_name == "torch.int32") {
    dtype = DataType::kInt32;
  } else if (dtype_name == "torch.int64") {
    dtype = DataType::kInt64;
  } else if (dtype_name == "torch.float32") {
    dtype = DataType::kFloat32;
  } else {
    throw std::invalid_argument("unsupported dtype: " + dtype_name);
  }
  return Tensor(
      reinterpret_cast<void*>(obj.attr("data_ptr")().cast<uintptr_t>()),
      obj.attr("shape").cast<std::vector<size_t>>(), dtype,
      Device{Device::Type::kMetax, 0},
      obj.attr("stride")().cast<std::vector<ptrdiff_t>>());
}

std::optional<Tensor> ToOptTensor(py::handle obj) {
  if (obj.is_none()) {
    return std::nullopt;
  }
  return ToTensor(obj);
}

Config MakeConfig(int slot) {
  Config cfg = Config::Automatic();
  if (slot >= 0) {
    cfg.set_implementation_index(slot);
  }
  return cfg;
}

FlashAttnWithKvcacheConfig MakeFlashKvConfig(int slot, int64_t kv_bound) {
  FlashAttnWithKvcacheConfig cfg(
      kv_bound > 0 ? static_cast<std::size_t>(kv_bound) : 0U);
  if (slot >= 0) {
    cfg.set_implementation_index(slot);
  } else {
    cfg.set_implementation_index(Config::kAutomaticImplementation);
  }
  return cfg;
}

template <typename Op, typename... Args>
std::string RunOrInspect(Handle& handle, const Config& cfg, bool inspect,
                         int iters, const Args&... args) {
  if (inspect) {
    return typeid(*Op::Make(cfg, args...)).name();
  }
  for (int i = 0; i < iters; ++i) {
    Op::Call(handle, cfg, args...);
  }
  return {};
}

std::string DispatchOp(const std::string& op, py::list tensors, int slot,
                       uintptr_t stream, const std::string& mode,
                       double scale, int64_t kv_bound, bool inspect,
                       int iters) {
  Handle handle;
  handle.set_stream(reinterpret_cast<void*>(stream));
  const Config cfg = MakeConfig(slot);

  if (op == "add") {
    return RunOrInspect<Add>(handle, cfg, inspect, iters, ToTensor(tensors[0]),
                             ToTensor(tensors[1]), 1.0, ToTensor(tensors[2]));
  }
  if (op == "gelu") {
    return RunOrInspect<Gelu>(handle, cfg, inspect, iters, ToTensor(tensors[0]),
                              mode, ToTensor(tensors[1]));
  }
  if (op == "silu") {
    return RunOrInspect<SiluAndMul>(handle, cfg, inspect, iters,
                                    ToTensor(tensors[0]), ToTensor(tensors[1]));
  }
  if (op == "rms") {
    return RunOrInspect<FusedAddRmsNorm>(
        handle, cfg, inspect, iters, ToTensor(tensors[0]), ToTensor(tensors[1]),
        ToOptTensor(tensors[2]), 1e-6f);
  }
  if (op == "layer_norm") {
    return RunOrInspect<LayerNorm>(handle, cfg, inspect, iters,
                                   ToTensor(tensors[0]), ToTensor(tensors[1]),
                                   ToOptTensor(tensors[2]), 1e-6f,
                                   ToTensor(tensors[3]));
  }
  if (op == "rope") {
    return RunOrInspect<RotaryEmbedding>(
        handle, cfg, inspect, iters, ToTensor(tensors[0]), ToTensor(tensors[1]),
        ToOptTensor(tensors[2]), ToTensor(tensors[3]), int64_t{128}, true,
        int64_t{0}, false);
  }
  if (op == "conv") {
    const Tensor x = ToTensor(tensors[0]);
    const Tensor w = ToTensor(tensors[1]);
    const std::optional<Tensor> b = ToOptTensor(tensors[2]);
    const Tensor out = ToTensor(tensors[3]);
    const std::vector<int64_t> step{static_cast<int64_t>(w.size(2)),
                                    static_cast<int64_t>(w.size(3))};
    const std::vector<int64_t> zero{0, 0};
    const std::vector<int64_t> one{1, 1};
    return RunOrInspect<Convolution>(handle, cfg, inspect, iters, x, w, b, step,
                                     zero, one, false, zero, int64_t{1}, out);
  }
  if (op == "flash_kv") {
    const Tensor q = ToTensor(tensors[0]);
    const Tensor kc = ToTensor(tensors[1]);
    const Tensor vc = ToTensor(tensors[2]);
    const std::optional<Tensor> seqlens = ToOptTensor(tensors[3]);
    const std::optional<Tensor> block_table = ToOptTensor(tensors[4]);
    const Tensor out = ToTensor(tensors[5]);
    const std::optional<Tensor> none;
    const std::vector<int64_t> window{-1, -1};
    const FlashAttnWithKvcacheConfig kv_cfg = MakeFlashKvConfig(slot, kv_bound);
    return RunOrInspect<FlashAttnWithKvcache>(
        handle, kv_cfg, inspect, iters, q, kc, vc, none, none, none, none,
        seqlens, none, none, block_table, none, std::optional<double>{scale},
        true, window, 0.0, false, int64_t{0}, false, out, none);
  }
  throw std::invalid_argument("unknown op: " + op);
}

}  // namespace

PYBIND11_MODULE(metax_ops_harness, m) {
  m.def("dispatch", &DispatchOp, py::arg("op"), py::arg("tensors"),
        py::arg("slot") = -1, py::arg("stream") = 0, py::arg("mode") = "",
        py::arg("scale") = 0.0, py::arg("kv_bound") = 0,
        py::arg("inspect") = false, py::arg("iters") = 1);
}
