#ifndef INFINI_OPS_NINETOOTHED_SCRATCH_POOL_HPP_
#define INFINI_OPS_NINETOOTHED_SCRATCH_POOL_HPP_

#include <cstddef>
#include <map>
#include <mutex>
#include <utility>

namespace infini::ops::ninetoothed {

// Per-(context, stream) grow-only device scratch pool with RAII teardown.
// Backend must supply:
//   using ContextKey = ...;
//   static ContextKey current_context();
//   static void sync_stream(void* stream);
//   static void* allocate(std::size_t bytes);
//   static void deallocate(void* ptr);
//   static void deallocate_nothrow(ContextKey ctx, void* ptr) noexcept;
template <typename Backend>
class ScratchPool {
 public:
  using ContextKey = typename Backend::ContextKey;

  ScratchPool() = default;
  ScratchPool(const ScratchPool&) = delete;
  ScratchPool& operator=(const ScratchPool&) = delete;

  ~ScratchPool() {
    std::lock_guard<std::mutex> guard(mutex_);
    for (auto& entry : pool_) {
      if (entry.second.ptr != nullptr) {
        Backend::deallocate_nothrow(entry.first.first, entry.second.ptr);
      }
    }
    pool_.clear();
  }

  void* get(void* stream, std::size_t needed_bytes) {
    const ContextKey ctx = Backend::current_context();
    std::lock_guard<std::mutex> guard(mutex_);
    Buffer& buf = pool_[{ctx, stream}];
    if (buf.capacity < needed_bytes) {
      void* fresh = Backend::allocate(needed_bytes);
      if (buf.ptr != nullptr) {
        Backend::sync_stream(stream);
        Backend::deallocate(buf.ptr);
      }
      buf.ptr = fresh;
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
  std::map<std::pair<ContextKey, void*>, Buffer> pool_;
};

}  // namespace infini::ops::ninetoothed

#endif  // INFINI_OPS_NINETOOTHED_SCRATCH_POOL_HPP_
