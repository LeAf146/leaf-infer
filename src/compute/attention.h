#pragma once

#include "kv_cache.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace leaf {

enum class AttentionAlgo : std::uint8_t { Naive, Flash, FlashPaged, FlashBorrowed, FlashFast };

struct AttentionParams {
    const Tensor& q;
    const KVCache* kv;
    SeqId seq_id;
    Pos kv_len;
    float scale;
    bool is_causal;
};
using AttentionFn = void (*)(const AttentionParams&, Tensor&);

// Populate before sharing. The built-in registries are immutable; a caller
// can build a separate table without affecting existing layers or tests.
class AttentionRegistry {
public:
    void register_attention(Backend backend, AttentionAlgo algo, AttentionFn fn);
    [[nodiscard]] AttentionFn resolve_attention(Backend backend, AttentionAlgo algo) const;
private:
    std::array<std::array<AttentionFn, 5>, 2> entries_{};
};

// A read-only layer view carries the resources of a resolved function.
// The cache and any gather storage must outlive all submitted work. Direct
// providers use no gather buffers. Callers append to the original KV layer.
class AttentionKV : public KVCache {
public:
    AttentionKV(const AttentionKV&) = delete;
    AttentionKV& operator=(const AttentionKV&) = delete;
    void append(SeqId, Pos, const Tensor&, const Tensor&) final;
    void gather(SeqId id, Pos len, Tensor& k, Tensor& v) const final { source_.gather(id, len, k, v); }
    std::size_t block_size() const noexcept final { return source_.block_size(); }
    std::size_t num_blocks(SeqId id) const final { return source_.num_blocks(id); }

    // No lookup or workspace allocation in the forward path.
    void operator()(const Tensor& q, SeqId id, Pos len, float scale, bool causal, Tensor& out) const {
        fn_({q, this, id, len, scale, causal}, out);
    }
protected:
    AttentionKV(const KVCache& source, AttentionFn fn, Device device, DType dtype,
                Pos capacity, std::int64_t heads, std::int64_t dim, void* keys, void* values);
    void validate(const AttentionParams& p, const Tensor& out) const;
    void gather_into(const AttentionParams& p, Tensor& k, Tensor& v) const;
    const KVCache& source_;
    AttentionFn fn_;
    Device device_;
    DType dtype_;
    Pos capacity_;
    std::int64_t heads_, dim_;
    void *keys_, *values_;
};

namespace cpu {
[[nodiscard]] const AttentionRegistry& attention_registry();

// Caller-owned FP32 gather storage holds capacity * kv_heads * head_dim values per buffer.
class Attention final : public AttentionKV {
public:
    Attention(AttentionAlgo algo, const KVCache& layer, Pos capacity, std::int64_t kv_heads,
              std::int64_t head_dim, std::span<float> keys, std::span<float> values);
private:
    static void naive(const AttentionParams&, Tensor&);
    friend const AttentionRegistry& attention_registry();
};
} // namespace cpu
} // namespace leaf
