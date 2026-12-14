#pragma once

#include "tensor.h"

#include <cuda_runtime_api.h>
#include <type_traits>

namespace leaf::cuda::batch_detail {
// The executor preflights every row before staging. Pool offsets and strides are
// measured in BF16 elements, not bytes; rows are independent, never a chunk.
inline constexpr int max_rows = 8;
struct Row {
    Pos position; // -1 marks an inactive graph lane, never a KV address.
    std::size_t slot_offset; // Dense: BF16 elements. Paged: BlockId entries in the device table.
};
struct Inputs {
    Row rows[max_rows];
    const TokenId* tokens[max_rows];
};
struct Staged {
    Row rows[max_rows];
    TokenId tokens[max_rows];
};
static_assert(std::is_trivially_copyable_v<Inputs> && std::is_trivially_copyable_v<Staged>);

// Borrowed from the bound executor, shared by all row buckets on its stream.
struct ReplayBuffers {
    Staged* staged;
    float* scores;
};

// Internal BF16 Qwen3 binding. Only the single owner of the KV pool issues
// these coordinates. Its stream orders the next staging write after all reads.
struct DenseKV {
    std::uint16_t* pool;
    std::size_t plane;
    const Row* rows;
    bool scalar, split;
};
struct PagedRows {
    std::uint16_t* pool;
    std::size_t plane;
    const Row* rows;
    const BlockId* table;
    std::size_t stride, pool_blocks;
    int page;
};
static_assert(std::is_trivially_copyable_v<PagedRows>);
void stage(const Inputs& inputs, Staged* device, int count, cudaStream_t stream);
void rope_append(const DenseKV& kv, std::size_t layer, Tensor& q, const Tensor& k, const Tensor& v,
                 float theta, cudaStream_t stream);
void attention(const DenseKV& kv, std::size_t layer, const Tensor& q, float scale,
               Tensor& output, cudaStream_t stream);
void rope_append(const PagedRows& kv, std::size_t layer, Tensor& q, const Tensor& k, const Tensor& v,
                 float theta, cudaStream_t stream);
void attention(const PagedRows& kv, std::size_t layer, const Tensor& q, float scale,
               Tensor& output, cudaStream_t stream);
} // namespace leaf::cuda::batch_detail
