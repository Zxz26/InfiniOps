#ifndef INFINI_OPS_ASCEND_ACLNN_HELPERS__H_
#define INFINI_OPS_ASCEND_ACLNN_HELPERS__H_

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_cat.h"
#include "aclnnop/aclnn_copy.h"
#include "aclnnop/aclnn_exp.h"
#include "aclnnop/aclnn_index_copy.h"
#include "aclnnop/aclnn_index_select.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_neg.h"
#include "aclnnop/aclnn_reduce_sum.h"
#include "aclnnop/aclnn_rsqrt.h"
#include "aclnnop/aclnn_sigmoid.h"
#include "aclnnop/aclnn_softplus.h"
#include "aclnnop/aclnn_sub.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops::ascend {

inline void RequireAcl(int64_t status, const char* op_name) {
  if (status != ACL_SUCCESS) {
    throw std::runtime_error(std::string("Ascend ACLNN failure in ") + op_name +
                             ": status=" + std::to_string(status));
  }
}

inline size_t AlignUp(size_t bytes, size_t alignment = 256) {
  return ((bytes + alignment - 1) / alignment) * alignment;
}

class BumpArena {
 public:
  BumpArena(aclrtStream stream, size_t total_bytes, const char* slot)
      : base_(nullptr), offset_(0), capacity_(total_bytes) {
    if (total_bytes > 0) {
      auto& arena = GetWorkspacePool().Ensure(stream, total_bytes, slot);
      base_ = static_cast<uint8_t*>(arena.buf);
    }
  }

  void* Alloc(size_t bytes) {
    const size_t aligned = AlignUp(bytes);
    if (offset_ + aligned > capacity_) {
      throw std::runtime_error("Ascend BumpArena overflow: needed " +
                               std::to_string(offset_ + aligned) +
                               ", capacity " + std::to_string(capacity_));
    }
    void* ptr = base_ + offset_;
    offset_ += aligned;
    return ptr;
  }

 private:
  uint8_t* base_;
  size_t offset_;
  size_t capacity_;
};

inline AclTensorOwner MakeContigAclTensor(void* data,
                                          const std::vector<int64_t>& shape,
                                          aclDataType dtype) {
  std::vector<int64_t> strides(shape.size(), 1);
  int64_t stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= shape[i];
  }
  const std::vector<int64_t> storage{stride};
  aclTensor* t = aclCreateTensor(
      shape.data(), static_cast<int64_t>(shape.size()), dtype, strides.data(),
      0, ACL_FORMAT_ND, storage.data(), 1, data);
  if (!t) throw std::runtime_error("aclCreateTensor returned null");
  return OwnAclTensor(t);
}

inline AclTensorOwner MakeStridedAclTensor(void* data,
                                           const std::vector<int64_t>& shape,
                                           const std::vector<int64_t>& strides,
                                           aclDataType dtype) {
  int64_t storage_elems = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] == 0) {
      storage_elems = 0;
      break;
    }
    if (strides[i] > 0 && shape[i] > 1) {
      storage_elems += (shape[i] - 1) * strides[i];
    }
  }
  const std::vector<int64_t> storage{storage_elems};
  aclTensor* t = aclCreateTensor(
      shape.data(), static_cast<int64_t>(shape.size()), dtype, strides.data(),
      0, ACL_FORMAT_ND, storage.data(), 1, data);
  if (!t) throw std::runtime_error("aclCreateTensor (strided) returned null");
  return OwnAclTensor(t);
}

inline aclTensor* MakeRawContigAclTensor(void* data,
                                         const std::vector<int64_t>& shape,
                                         aclDataType dtype) {
  std::vector<int64_t> strides(shape.size(), 1);
  int64_t stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= shape[i];
  }
  const std::vector<int64_t> storage{stride};
  aclTensor* t = aclCreateTensor(
      shape.data(), static_cast<int64_t>(shape.size()), dtype, strides.data(),
      0, ACL_FORMAT_ND, storage.data(), 1, data);
  if (!t) throw std::runtime_error("aclCreateTensor (raw) returned null");
  return t;
}

inline void RunCast(const aclTensor* src, aclDataType dst_dt, aclTensor* dst,
                    aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(aclnnCastGetWorkspaceSize(src, dst_dt, dst, &ws, &ex),
             "aclnnCastGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnCast(arena.buf, ws, ex, stream), "aclnnCast");
}

inline void RunInplaceCopy(aclTensor* dst, const aclTensor* src,
                           aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(aclnnInplaceCopyGetWorkspaceSize(dst, src, &ws, &ex),
             "aclnnInplaceCopyGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnInplaceCopy(arena.buf, ws, ex, stream), "aclnnInplaceCopy");
}

inline void RunMul(const aclTensor* a, const aclTensor* b, aclTensor* out,
                   aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(aclnnMulGetWorkspaceSize(a, b, out, &ws, &ex),
             "aclnnMulGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnMul(arena.buf, ws, ex, stream), "aclnnMul");
}

inline void RunAdd(const aclTensor* a, const aclTensor* b, aclTensor* out,
                   aclrtStream stream) {
  float one = 1.0f;
  aclScalar* alpha = aclCreateScalar(&one, ACL_FLOAT);
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  auto ret = aclnnAddGetWorkspaceSize(a, b, alpha, out, &ws, &ex);
  aclDestroyScalar(alpha);
  RequireAcl(ret, "aclnnAddGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnAdd(arena.buf, ws, ex, stream), "aclnnAdd");
}

inline void RunAdds(const aclTensor* a, float scalar_val, aclTensor* out,
                    aclrtStream stream) {
  float one = 1.0f;
  aclScalar* s_other = aclCreateScalar(&scalar_val, ACL_FLOAT);
  aclScalar* s_alpha = aclCreateScalar(&one, ACL_FLOAT);
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  auto ret = aclnnAddsGetWorkspaceSize(a, s_other, s_alpha, out, &ws, &ex);
  aclDestroyScalar(s_other);
  aclDestroyScalar(s_alpha);
  RequireAcl(ret, "aclnnAddsGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnAdds(arena.buf, ws, ex, stream), "aclnnAdds");
}

inline void RunSub(const aclTensor* a, const aclTensor* b, aclTensor* out,
                   aclrtStream stream) {
  float one = 1.0f;
  aclScalar* alpha = aclCreateScalar(&one, ACL_FLOAT);
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  auto ret = aclnnSubGetWorkspaceSize(a, b, alpha, out, &ws, &ex);
  aclDestroyScalar(alpha);
  RequireAcl(ret, "aclnnSubGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnSub(arena.buf, ws, ex, stream), "aclnnSub");
}

inline void RunExp(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(aclnnExpGetWorkspaceSize(a, out, &ws, &ex),
             "aclnnExpGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnExp(arena.buf, ws, ex, stream), "aclnnExp");
}

inline void RunNeg(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(aclnnNegGetWorkspaceSize(a, out, &ws, &ex),
             "aclnnNegGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnNeg(arena.buf, ws, ex, stream), "aclnnNeg");
}

inline void RunSigmoid(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(aclnnSigmoidGetWorkspaceSize(a, out, &ws, &ex),
             "aclnnSigmoidGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnSigmoid(arena.buf, ws, ex, stream), "aclnnSigmoid");
}

inline void RunSoftplus(const aclTensor* a, float beta, float threshold,
                        aclTensor* out, aclrtStream stream) {
  aclScalar* s_beta = aclCreateScalar(&beta, ACL_FLOAT);
  aclScalar* s_thresh = aclCreateScalar(&threshold, ACL_FLOAT);
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  auto ret = aclnnSoftplusGetWorkspaceSize(a, s_beta, s_thresh, out, &ws, &ex);
  aclDestroyScalar(s_beta);
  aclDestroyScalar(s_thresh);
  RequireAcl(ret, "aclnnSoftplusGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnSoftplus(arena.buf, ws, ex, stream), "aclnnSoftplus");
}

inline void RunRsqrt(const aclTensor* a, aclTensor* out, aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(aclnnRsqrtGetWorkspaceSize(a, out, &ws, &ex),
             "aclnnRsqrtGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnRsqrt(arena.buf, ws, ex, stream), "aclnnRsqrt");
}

inline void RunReduceSum(const aclTensor* a, int64_t dim, bool keep_dims,
                         aclDataType dtype, aclTensor* out,
                         aclrtStream stream) {
  int64_t dims_arr[] = {dim};
  aclIntArray* dims = aclCreateIntArray(dims_arr, 1);
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  auto ret =
      aclnnReduceSumGetWorkspaceSize(a, dims, keep_dims, dtype, out, &ws, &ex);
  aclDestroyIntArray(dims);
  RequireAcl(ret, "aclnnReduceSumGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnReduceSum(arena.buf, ws, ex, stream), "aclnnReduceSum");
}

inline void RunIndexSelect(const aclTensor* self, int64_t dim,
                           const aclTensor* index, aclTensor* out,
                           aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(aclnnIndexSelectGetWorkspaceSize(self, dim, index, out, &ws, &ex),
             "aclnnIndexSelectGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnIndexSelect(arena.buf, ws, ex, stream), "aclnnIndexSelect");
}

inline void RunInplaceIndexCopy(aclTensor* self, int64_t dim,
                                const aclTensor* index, const aclTensor* src,
                                aclrtStream stream) {
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  RequireAcl(
      aclnnInplaceIndexCopyGetWorkspaceSize(self, dim, index, src, &ws, &ex),
      "aclnnInplaceIndexCopyGetWorkspaceSize");
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  RequireAcl(aclnnInplaceIndexCopy(arena.buf, ws, ex, stream),
             "aclnnInplaceIndexCopy");
}

inline void RunCat2(aclTensor* raw_a, aclTensor* raw_b, int64_t dim,
                    aclTensor* out, aclrtStream stream) {
  const aclTensor* list_arr[] = {raw_a, raw_b};
  aclTensorList* tlist = aclCreateTensorList(list_arr, 2);
  uint64_t ws = 0;
  aclOpExecutor* ex = nullptr;
  auto ret = aclnnCatGetWorkspaceSize(tlist, dim, out, &ws, &ex);
  if (ret != ACL_SUCCESS) {
    aclDestroyTensorList(tlist);
    RequireAcl(ret, "aclnnCatGetWorkspaceSize");
  }
  auto& arena = GetWorkspacePool().Ensure(stream, ws);
  ret = aclnnCat(arena.buf, ws, ex, stream);
  aclDestroyTensorList(tlist);
  RequireAcl(ret, "aclnnCat");
}

inline void CopyIntVectorToHost(const Tensor& t, std::vector<int64_t>& out,
                                aclrtStream stream) {
  const size_t n = t.numel();
  out.resize(n);
  if (n == 0) return;
  if (t.dtype() == DataType::kInt32) {
    std::vector<int32_t> tmp(n);
    RequireAcl(aclrtMemcpyAsync(tmp.data(), n * sizeof(int32_t), t.data(),
                                n * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST,
                                stream),
               "CopyIntVectorToHost(i32)");
    RequireAcl(aclrtSynchronizeStream(stream), "CopyIntVectorToHost sync");
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(tmp[i]);
  } else {
    RequireAcl(aclrtMemcpyAsync(out.data(), n * sizeof(int64_t), t.data(),
                                n * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST,
                                stream),
               "CopyIntVectorToHost(i64)");
    RequireAcl(aclrtSynchronizeStream(stream), "CopyIntVectorToHost sync");
  }
}

}  // namespace infini::ops::ascend

#endif  // INFINI_OPS_ASCEND_ACLNN_HELPERS__H_
