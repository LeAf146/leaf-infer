#pragma once

#include "tensor.h"

#include <cuda_runtime_api.h>
#include <type_traits>

namespace leaf::cuda {

#ifdef LEAF_ENABLE_CUDA_GRAPH
namespace graph_detail {
// Private graph staging. The offset counts BF16 elements in a contiguous
// pool, or BlockId entries from the base of a paged device table.
struct DecodeStep {
    Pos position;
    std::size_t slot_offset;
};
static_assert(std::is_trivially_copyable_v<DecodeStep>);
} // namespace graph_detail
#endif

// Read-only device addresses for a nonempty [kv_len,kv_heads,head_dim] prefix
// of one layer and sequence. No copy, ownership or CUDA work is implied by
// this value. The full allocation range is for output-alias checks only;
// it does not authorize access to other layers, sequences or unwritten tails.
struct ContiguousKVView {
    const void* keys;
    const void* values;
    Pos kv_len;
    std::size_t kv_heads;
    std::size_t head_dim;
    DType dtype;
    int device;
    cudaStream_t stream;
    const void* pool_base;
    std::size_t pool_bytes;
};
static_assert(std::is_trivially_copyable_v<ContiguousKVView>);

// Borrow once at setup, then view() requires 0 < kv_len <= this layer's
// submitted append cursor and the Group's device current. No allocation,
// copies or explicit synchronization. Single owner and same-stream eager only;
// setup and view() reject capture. Do not transfer a view into a graph.
//
// Existing prefixes stay valid across append. Submit all consumers before
// release_sequence(); old views cannot be reused after release/reprepare,
// even for the same ID or address. Already queued readers finish before later
// writes on this same stream; releasing a sequence need not synchronize it.
// Group storage and stream outlive queued work; views do not retain the Group.
class ContiguousKVProvider {
public:
    [[nodiscard]] virtual ContiguousKVView view(std::size_t layer, SeqId id, Pos kv_len) const = 0;
protected:
    ~ContiguousKVProvider() = default; // never delete a borrowed provider
};

} // namespace leaf::cuda
