#include "kv_cache_group.h"

#include <algorithm>
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace leaf {

void KVCacheGroup::bind_prefix(SeqId, std::span<const BlockId>) {
    throw std::logic_error("this KV Group does not support prefix binding");
}
void KVCacheGroup::publish_prefix(SeqId, std::span<const TokenId>, Pos) {
    throw std::logic_error("this KV Group does not support prefix publication");
}
namespace {
std::size_t product(std::initializer_list<std::size_t> dims) {
    std::size_t result = 1;
    for (const auto dim : dims) result = checked_multiply(result, dim);
    return result;
}

std::size_t tensor_elements(const Tensor& tensor, DType dtype, std::span<const std::int64_t> shape,
                            bool output = false) {
    if (tensor.device != Device{} || tensor.dtype != dtype || tensor.quant ||
        !std::ranges::equal(tensor.shape, shape)) {
        throw std::invalid_argument("KV tensor dtype, device, or shape mismatch");
    }
    const auto count = element_count(shape);
    if (count && (!tensor.data || reinterpret_cast<std::uintptr_t>(tensor.data) % dtype_size(dtype))) {
        throw std::invalid_argument("KV tensor requires nonnull aligned data");
    }
    if (!output && !count) throw std::invalid_argument("cannot append empty KV");
    return count;
}

bool overlaps(const void* a, std::size_t a_size, const void* b, std::size_t b_size) {
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? y - x < a_size : x - y < b_size;
}
}

struct KVCacheContiguous::Impl {
    struct Sequence {
        std::size_t slot;
        std::size_t capacity;
        std::vector<std::size_t> written;
    };
    struct LayerView final : KVCache {
        Impl* owner;
        std::size_t index;
        LayerView(Impl* o, std::size_t i) : owner(o), index(i) {}
        void append(SeqId id, Pos pos, const Tensor& k, const Tensor& v) override {
            owner->append(index, id, pos, k, v);
        }
        void gather(SeqId id, Pos len, Tensor& k, Tensor& v) const override {
            owner->gather(index, id, len, k, v);
        }
        std::size_t block_size() const noexcept override { return owner->block_size; }
        std::size_t num_blocks(SeqId id) const override { return owner->num_blocks(id); }
    };

    std::size_t layers, kv_heads, head_dim, max_sequences, max_tokens, element_bytes, block_size;
    DType dtype;
    std::vector<std::byte> storage;
    std::vector<std::size_t> free_slots;
    std::unordered_map<SeqId, Sequence> sequences;
    std::vector<std::unique_ptr<LayerView>> views;

    Impl(std::size_t layer_count, std::size_t heads, std::size_t dim, std::size_t slots,
         std::size_t tokens, DType type, std::size_t block)
        : layers(layer_count), kv_heads(heads), head_dim(dim), max_sequences(slots),
          max_tokens(tokens), element_bytes(dtype_size(type)), block_size(block), dtype(type) {
        if (!layers || !kv_heads || !head_dim || !max_sequences || !max_tokens || !block_size ||
            (dtype != DType::F32 && dtype != DType::F16 && dtype != DType::BF16)) {
            throw std::invalid_argument("invalid contiguous KV configuration");
        }
        const auto bytes = product({max_sequences, layers, 2, max_tokens, kv_heads, head_dim, element_bytes});
        storage.resize(bytes);
        free_slots.reserve(max_sequences);
        for (std::size_t slot = max_sequences; slot-- > 0;) free_slots.push_back(slot);
        sequences.reserve(max_sequences);
        views.reserve(layers);
        for (std::size_t i = 0; i < layers; ++i) views.push_back(std::make_unique<LayerView>(this, i));
    }

    std::size_t offset(const Sequence& sequence, std::size_t layer, std::size_t kv,
                       std::size_t position) const {
        return (((((sequence.slot * layers + layer) * 2 + kv) * max_tokens + position)
                   * kv_heads) * head_dim) * element_bytes;
    }

    Sequence& sequence(SeqId id) {
        const auto it = sequences.find(id);
        if (it == sequences.end()) throw std::out_of_range("unknown KV sequence");
        return it->second;
    }
    const Sequence& sequence(SeqId id) const {
        const auto it = sequences.find(id);
        if (it == sequences.end()) throw std::out_of_range("unknown KV sequence");
        return it->second;
    }

    void append(std::size_t layer, SeqId id, Pos pos, const Tensor& k, const Tensor& v) {
        auto& seq = sequence(id);
        if (pos < 0 || static_cast<std::uint64_t>(pos) != seq.written[layer]) {
            throw std::invalid_argument("KV append position must equal the layer write cursor");
        }
        if (pos >= static_cast<Pos>(seq.capacity)) throw std::length_error("KV sequence capacity exceeded");
        if (k.shape.size() != 3 || k.shape[0] <= 0 || k.shape[0] > static_cast<Pos>(seq.capacity) - pos ||
            k.shape[1] != static_cast<std::int64_t>(kv_heads) || k.shape[2] != static_cast<std::int64_t>(head_dim) ||
            !std::ranges::equal(k.shape, v.shape)) {
            throw std::invalid_argument("KV append expects matching [tokens,heads,dim] tensors");
        }
        const auto count = tensor_elements(k, dtype, k.shape);
        (void)tensor_elements(v, dtype, k.shape);
        const auto bytes = checked_multiply(count, element_bytes);
        std::memcpy(storage.data() + offset(seq, layer, 0, static_cast<std::size_t>(pos)), k.data, bytes);
        std::memcpy(storage.data() + offset(seq, layer, 1, static_cast<std::size_t>(pos)), v.data, bytes);
        seq.written[layer] += static_cast<std::size_t>(k.shape[0]);
    }

    void gather(std::size_t layer, SeqId id, Pos len, Tensor& k, Tensor& v) const {
        const auto& seq = sequence(id);
        if (len < 0 || static_cast<std::uint64_t>(len) > seq.written[layer]) {
            throw std::invalid_argument("KV gather length exceeds written prefix");
        }
        const std::int64_t shape[]{len, static_cast<std::int64_t>(kv_heads), static_cast<std::int64_t>(head_dim)};
        const auto count_k = tensor_elements(k, dtype, shape, true);
        const auto count_v = tensor_elements(v, dtype, shape, true);
        if (count_k != count_v) throw std::invalid_argument("KV gather output mismatch");
        const auto bytes = checked_multiply(count_k, element_bytes);
        if (bytes && overlaps(k.data, bytes, v.data, bytes)) throw std::invalid_argument("KV gather outputs overlap");
        if (!bytes) return;
        std::memcpy(k.data, storage.data() + offset(seq, layer, 0, 0), bytes);
        std::memcpy(v.data, storage.data() + offset(seq, layer, 1, 0), bytes);
    }

    std::size_t num_blocks(SeqId id) const {
        const auto& seq = sequence(id);
        const auto written = *std::ranges::max_element(seq.written);
        return written / block_size + (written % block_size != 0);
    }
};

KVCacheContiguous::KVCacheContiguous(std::size_t layers, std::size_t kv_heads, std::size_t head_dim,
                                     std::size_t max_sequences, std::size_t max_tokens,
                                     DType dtype, std::size_t block_size)
    : impl_(std::make_unique<Impl>(layers, kv_heads, head_dim, max_sequences, max_tokens, dtype, block_size)) {}
KVCacheContiguous::~KVCacheContiguous() = default;

KVCache& KVCacheContiguous::layer(std::size_t index) {
    if (index >= impl_->layers) throw std::out_of_range("KV layer index");
    return *impl_->views[index];
}
const KVCache& KVCacheContiguous::layer(std::size_t index) const {
    if (index >= impl_->layers) throw std::out_of_range("KV layer index");
    return *impl_->views[index];
}

void KVCacheContiguous::prepare_sequence(SeqId id, Pos capacity) {
    if (impl_->sequences.contains(id)) throw std::invalid_argument("KV sequence already exists");
    if (capacity <= 0 || static_cast<std::uint64_t>(capacity) > impl_->max_tokens) {
        throw std::length_error("invalid KV sequence capacity");
    }
    if (impl_->free_slots.empty()) throw std::length_error("KV sequence slots exhausted");
    auto lengths = std::vector<std::size_t>(impl_->layers, 0);
    const auto slot = impl_->free_slots.back();
    impl_->sequences.emplace(id, Impl::Sequence{slot, static_cast<std::size_t>(capacity), std::move(lengths)});
    impl_->free_slots.pop_back();
}

void KVCacheContiguous::release_sequence(SeqId id) {
    const auto it = impl_->sequences.find(id);
    if (it == impl_->sequences.end()) throw std::out_of_range("unknown KV sequence");
    impl_->free_slots.push_back(it->second.slot);
    impl_->sequences.erase(it);
}

} // namespace leaf
