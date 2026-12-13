#pragma once

#include "kv_cache_group.h"
#include "contiguous_kv_cuda.h"
#include "paged_kv_cuda.h"

#include <cuda_runtime_api.h>

namespace leaf {

// Construction-time CUDA compatibility contract for eager execution. Physical
// layout stays in the concrete Group; forward uses its stable KVCache layer
// views. The caller-owned stream and Group must outlive all borrowed views.
class KVCacheGroupCuda : public KVCacheGroup {
public:
    [[nodiscard]] virtual cudaStream_t stream() const noexcept = 0;
    [[nodiscard]] virtual int device() const noexcept = 0;
    [[nodiscard]] virtual std::size_t layers() const noexcept = 0;
    [[nodiscard]] virtual std::size_t kv_heads() const noexcept = 0;
    [[nodiscard]] virtual std::size_t head_dim() const noexcept = 0;
    [[nodiscard]] virtual std::size_t max_tokens() const noexcept = 0;
    [[nodiscard]] virtual DType dtype() const noexcept = 0;
    // Optional setup-time capability. Contiguous KV never allocates a table.
    // The returned provider is borrowed and stable for this Group's lifetime.
    [[nodiscard]] virtual cuda::PagedKVProvider* device_pages() { return nullptr; }
    // Resolve at setup for a read-only contiguous prefix. Paged layouts do
    // not offer this capability; absence must not trigger a silent gather.
    [[nodiscard]] virtual const cuda::ContiguousKVProvider* device_prefix() { return nullptr; }
};

} // namespace leaf
