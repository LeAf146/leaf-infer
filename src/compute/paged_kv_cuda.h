#pragma once

#include "tensor.h"

#include <cuda_runtime_api.h>
#include <type_traits>

namespace leaf::cuda {

// Non-owning, read-only device addresses for one layer and a logical prefix.
// keys/values point to this layer in physical page zero. For token t, start at
//   base + block_ids[t / block_size] * page_stride_bytes
// and index [t % block_size][kv_head][element] in the page's contiguous data.
// Only device code may dereference these addresses. Use the bound stream;
// neither a view nor a copy of it extends the sequence or pool lifetime.
struct PagedKVView {
    const BlockId* block_ids;
    const void* keys;
    const void* values;
    std::size_t page_stride_bytes;
    std::size_t block_size;
    std::size_t block_count; // ceil(kv_len / block_size), not the Group high-water mark
    std::size_t pool_blocks;
    std::size_t kv_heads;
    std::size_t head_dim;
    Pos kv_len;
    DType dtype;
    int device;
    cudaStream_t stream;
    // Host-side alias checks must protect other layers and table rows too.
    // These ranges grant no permission to read beyond this view's prefix.
    const void* pool_base;
    const BlockId* table_base;
    std::size_t table_entries;
};
static_assert(std::is_trivially_copyable_v<PagedKVView>);

// Resolve once at setup. view() requires 0 < kv_len <= the requested layer's
// submitted write cursor and the Group's device current. It may enqueue an
// incremental table upload on the Group stream, without allocation or explicit
// synchronization. One state owner, no concurrent calls or cross-stream reads.
// Its prefix stays valid across appends until the sequence is released. Do not
// cache views across release/reprepare, even for the same ID.
// Eager only: neither obtaining a provider nor view() is allowed during stream
// capture. Graph replay needs a separate table/update/lifetime protocol.
class PagedKVProvider {
public:
    [[nodiscard]] virtual PagedKVView view(std::size_t layer, SeqId id, Pos kv_len) = 0;
protected:
    ~PagedKVProvider() = default; // borrowed from its Group, never caller-owned
};

} // namespace leaf::cuda
