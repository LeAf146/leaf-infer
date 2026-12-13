#pragma once

#include "attention.h"
#include "contiguous_kv_cuda.h"
#include "paged_kv_cuda.h"

namespace leaf::cuda {
[[nodiscard]] const AttentionRegistry& attention_registry();

// Scratch is needed only for gather. Direct providers are borrowed from the
// same KV owner and queried afresh on the bound stream for each visible prefix.
class Attention final : public AttentionKV {
public:
    struct Resources {
        std::span<std::byte> keys{}, values{};
        PagedKVProvider* pages = nullptr;
        const ContiguousKVProvider* prefix = nullptr;
    };
    Attention(AttentionAlgo algo, const KVCache& layer, std::size_t layer_index,
              int device, cudaStream_t stream, DType dtype, Pos capacity,
              std::int64_t kv_heads, std::int64_t head_dim, Resources resources);
private:
    template<AttentionAlgo Algo> static void run(const AttentionParams&, Tensor&);
    friend const AttentionRegistry& attention_registry();
    std::size_t layer_;
    cudaStream_t stream_;
    PagedKVProvider* pages_;
    const ContiguousKVProvider* prefix_;
};
} // namespace leaf::cuda
