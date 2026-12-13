#include "attention_cuda.h"
#include "ops_cuda.h"

#include <stdexcept>

namespace leaf::cuda {
const AttentionRegistry& attention_registry() {
    static const auto table = [] {
        auto registry = cpu::attention_registry();
        using A = AttentionAlgo;
        registry.register_attention(Backend::CUDA, A::Naive, Attention::run<A::Naive>);
        registry.register_attention(Backend::CUDA, A::Flash, Attention::run<A::Flash>);
        registry.register_attention(Backend::CUDA, A::FlashPaged, Attention::run<A::FlashPaged>);
        registry.register_attention(Backend::CUDA, A::FlashBorrowed, Attention::run<A::FlashBorrowed>);
        registry.register_attention(Backend::CUDA, A::FlashFast, Attention::run<A::FlashFast>);
        return registry;
    }();
    return table;
}

Attention::Attention(AttentionAlgo algo, const KVCache& layer, std::size_t layer_index,
                     int device, cudaStream_t stream, DType dtype, Pos capacity,
                     std::int64_t kv_heads, std::int64_t head_dim, Resources resources)
    : AttentionKV(layer, attention_registry().resolve_attention(Backend::CUDA, algo),
                  {Backend::CUDA, device}, dtype, capacity, kv_heads, head_dim,
                  resources.keys.data(), resources.values.data()),
      layer_(layer_index), stream_(stream), pages_(resources.pages), prefix_(resources.prefix) {
    if (device < 0 || capacity > 2048 || (dtype != DType::F32 && dtype != DType::BF16) ||
        (algo != AttentionAlgo::Naive && head_dim > flash_max_head_dim))
        throw std::invalid_argument("unsupported CUDA attention device, shape or dtype");
    const bool paged = algo == AttentionAlgo::FlashPaged;
    const bool borrowed = algo == AttentionAlgo::FlashBorrowed || algo == AttentionAlgo::FlashFast;
    if (paged != (pages_ != nullptr) || borrowed != (prefix_ != nullptr))
        throw std::invalid_argument("CUDA attention requires the matching KV provider");
    if (paged || borrowed) {
        if (!resources.keys.empty() || !resources.values.empty())
            throw std::invalid_argument("direct attention must not receive gather buffers");
    } else {
        const std::int64_t shape[]{capacity, kv_heads, head_dim};
        const auto needed = tensor_byte_size(dtype, shape);
        if (!keys_ || resources.keys.size() < needed || resources.values.size() < needed)
            throw std::invalid_argument("short CUDA attention workspace");
    }
}

template<AttentionAlgo Algo>
void Attention::run(const AttentionParams& p, Tensor& out) {
    const auto* self = dynamic_cast<const Attention*>(p.kv);
    if (!self || self->fn_ != &run<Algo>) throw std::invalid_argument("mismatched CUDA attention binding");
    self->validate(p, out);
    if constexpr (Algo == AttentionAlgo::Naive || Algo == AttentionAlgo::Flash) {
        const std::int64_t shape[]{p.kv_len, self->heads_, self->dim_};
        Tensor k{self->keys_, self->dtype_, shape, self->device_};
        Tensor v{self->values_, self->dtype_, shape, self->device_};
        self->gather_into(p, k, v);
        if constexpr (Algo == AttentionAlgo::Naive)
            attention_naive(p.q, k, v, p.scale, p.is_causal, out, self->stream_);
        else attention_flash(p.q, k, v, p.scale, p.is_causal, out, self->stream_);
    } else {
        const auto check = [&](const auto& view) {
            if (view.stream != self->stream_ || view.device != self->device_.index || view.kv_len != p.kv_len ||
                view.dtype != self->dtype_ || view.kv_heads != static_cast<std::size_t>(self->heads_) ||
                view.head_dim != static_cast<std::size_t>(self->dim_))
                throw std::invalid_argument("CUDA attention provider mismatch");
        };
        if constexpr (Algo == AttentionAlgo::FlashPaged) {
            const auto view = self->pages_->view(self->layer_, p.seq_id, p.kv_len);
            check(view);
            attention_flash_paged(p.q, view, p.scale, p.is_causal, out);
        } else {
            const auto view = self->prefix_->view(self->layer_, p.seq_id, p.kv_len);
            check(view);
            if constexpr (Algo == AttentionAlgo::FlashFast)
                attention_flash_fast(p.q, view, p.scale, p.is_causal, out);
            else attention_flash_borrowed(p.q, view, p.scale, p.is_causal, out);
        }
    }
}
} // namespace leaf::cuda
