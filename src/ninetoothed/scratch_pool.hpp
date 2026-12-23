#ifndef INFINI_OPS_NINETOOTHED_SCRATCH_POOL_HPP_
#define INFINI_OPS_NINETOOTHED_SCRATCH_POOL_HPP_

#include <cstddef>
#include <map>
#include <mutex>
#include <utility>

namespace infini::ops::ninetoothed {

// Per-(device, stream) grow-only device scratch pool with RAII teardown.
// Backend must supply static methods:
//   int current_device();
//   void sync_stream(void* stream);
//   void* allocate(std::size_t bytes);
//   void deallocate(void* ptr);
//   void deallocate_nothrow(void* ptr) noexcept;
template <typename Backend>
class ScratchPool {
 public:
  ScratchPool() = default;
  ScratchPool(const ScratchPool&) = delete;
  ScratchPool& operator=(const ScratchPool&) = delete;

  ~ScratchPool() {
    std::lock_guard<std::mutex> guard(mutex_);
    for (auto& entry : pool_) {
      if (entry.second.ptr != nullptr) {
        Backend::deallocate_nothrow(entry.second.ptr);
      }
    }
    pool_.clear();
  }

  void* get(void* stream, std::size_t needed_bytes) {
    const int device = Backend::current_device();
    std::lock_guard<std::mutex> guard(mutex_);
    Buffer& buf = pool_[{device, stream}];
    if (buf.capacity < needed_bytes) {
      if (buf.ptr != nullptr) {
        Backend::sync_stream(stream);
        Backend::deallocate(buf.ptr);
        buf.ptr = nullptr;
        buf.capacity = 0;
      }
      buf.ptr = Backend::allocate(needed_bytes);
      buf.capacity = needed_bytes;
    }
    return buf.ptr;
  }

 private:
  struct Buffer {
    void* ptr = nullptr;
    std::size_t capacity = 0;
  };

  std::mutex mutex_;
  std::map<std::pair<int, void*>, Buffer> pool_;
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_SCRATCH_POOL_HPP_
