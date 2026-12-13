#include "attention.h"
#include "ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace leaf {
namespace {
std::size_t index(Backend backend) {
    if (backend != Backend::CPU && backend != Backend::CUDA)
        throw std::invalid_argument("unknown attention backend");
    return static_cast<std::size_t>(backend);
}
std::size_t index(AttentionAlgo algo) {
    if (algo > AttentionAlgo::FlashFast) throw std::invalid_argument("unknown attention algorithm");
    return static_cast<std::size_t>(algo);
}
bool overlaps(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? y - x < an : x - y < bn;
}
} // namespace

void AttentionRegistry::register_attention(Backend backend, AttentionAlgo algo, AttentionFn fn) {
    auto& slot = entries_[index(backend)][index(algo)];
    if (!fn || slot) throw std::invalid_argument("null or duplicate attention registration");
    slot = fn;
}
AttentionFn AttentionRegistry::resolve_attention(Backend backend, AttentionAlgo algo) const {
    const auto fn = entries_[index(backend)][index(algo)];
    if (!fn) throw std::invalid_argument("unsupported attention backend/algorithm pair");
    return fn;
}

AttentionKV::AttentionKV(const KVCache& source, AttentionFn fn, Device device, DType dtype,
                         Pos capacity, std::int64_t heads, std::int64_t dim, void* keys, void* values)
    : source_(source), fn_(fn), device_(device), dtype_(dtype), capacity_(capacity),
      heads_(heads), dim_(dim), keys_(keys), values_(values) {
    if (!fn || capacity <= 0 || heads <= 0 || dim <= 0 || (keys == nullptr) != (values == nullptr))
        throw std::invalid_argument("invalid attention binding");
    if (keys) {
        const std::int64_t shape[]{capacity, heads, dim};
        const auto bytes = tensor_byte_size(dtype, shape);
        for (const auto* ptr : {keys, values}) {
            const auto address = reinterpret_cast<std::uintptr_t>(ptr);
            if (address % dtype_size(dtype) || address > std::numeric_limits<std::uintptr_t>::max() - bytes)
                throw std::invalid_argument("invalid attention workspace address");
        }
        if (overlaps(keys, bytes, values, bytes)) throw std::invalid_argument("overlapping attention workspace");
    }
}
void AttentionKV::append(SeqId, Pos, const Tensor&, const Tensor&) {
    throw std::logic_error("attention view is read-only");
}
void AttentionKV::validate(const AttentionParams& p, const Tensor& out) const {
    const auto& q = p.q;
    if (p.kv_len <= 0 || p.kv_len > capacity_ || q.shape.size() != 3 || q.shape[0] <= 0 ||
        q.shape[0] > p.kv_len || q.shape[1] <= 0 || q.shape[1] % heads_ || q.shape[2] != dim_ ||
        !std::ranges::equal(q.shape, out.shape) || !std::isfinite(p.scale) || p.scale <= 0)
        throw std::invalid_argument("invalid attention shape, prefix or scale");
    for (const Tensor* t : {&q, &out}) {
        if (!t->data || t->dtype != dtype_ || t->device != device_ || t->rank != -1 || t->quant)
            throw std::invalid_argument("invalid attention tensor");
    }
    const auto bytes = tensor_byte_size(dtype_, q.shape);
    if (overlaps(q.data, bytes, out.data, bytes)) throw std::invalid_argument("attention query/output alias");
    if (keys_) {
        const std::int64_t shape[]{p.kv_len, heads_, dim_};
        const auto used = tensor_byte_size(dtype_, shape);
        for (const auto* ptr : {keys_, values_})
            if (overlaps(q.data, bytes, ptr, used) || overlaps(out.data, bytes, ptr, used))
                throw std::invalid_argument("attention gather aliases query/output");
    }
}
void AttentionKV::gather_into(const AttentionParams& p, Tensor& k, Tensor& v) const {
    source_.gather(p.seq_id, p.kv_len, k, v);
}

namespace cpu {
const AttentionRegistry& attention_registry() {
    static const auto table = [] {
        AttentionRegistry registry;
        registry.register_attention(Backend::CPU, AttentionAlgo::Naive, Attention::naive);
        return registry;
    }();
    return table;
}
Attention::Attention(AttentionAlgo algo, const KVCache& layer, Pos capacity, std::int64_t kv_heads,
                     std::int64_t head_dim, std::span<float> keys, std::span<float> values)
    : AttentionKV(layer, attention_registry().resolve_attention(Backend::CPU, algo), {}, DType::F32,
                  capacity, kv_heads, head_dim, keys.data(), values.data()) {
    const std::int64_t shape[]{capacity, kv_heads, head_dim};
    const auto needed = element_count(shape);
    if (!keys_ || keys.size() < needed || values.size() < needed)
        throw std::invalid_argument("short CPU attention workspace");
}
void Attention::naive(const AttentionParams& p, Tensor& out) {
    const auto* self = dynamic_cast<const Attention*>(p.kv);
    if (!self) throw std::invalid_argument("CPU attention requires a bound CPU layer");
    self->validate(p, out);
    const std::int64_t shape[]{p.kv_len, self->heads_, self->dim_};
    Tensor k{self->keys_, DType::F32, shape, {}}, v{self->values_, DType::F32, shape, {}};
    self->gather_into(p, k, v);
    attention_naive(p.q, k, v, p.scale, p.is_causal, out);
}
} // namespace cpu
} // namespace leaf
