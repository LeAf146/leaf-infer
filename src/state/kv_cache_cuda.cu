#include "kv_cache_cuda.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace leaf {
namespace {
void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}
std::size_t bytes_for(std::initializer_list<std::size_t> dims) {
    std::size_t n=1;
    for (auto d:dims) n=checked_multiply(n,d);
    return n;
}
void validate(const Tensor& t, DType dtype, int device, std::span<const std::int64_t> shape) {
    if (t.device != Device{Backend::CUDA,device} || t.dtype != dtype || t.quant ||
        !std::ranges::equal(t.shape,shape)) throw std::invalid_argument("CUDA KV tensor descriptor mismatch");
    const auto elements=element_count(shape);
    if (elements && (!t.data || reinterpret_cast<std::uintptr_t>(t.data)%dtype_size(dtype)))
        throw std::invalid_argument("CUDA KV tensor requires aligned storage");
}
void require_eager(cudaStream_t stream) {
    cudaStreamCaptureStatus status{};
    check(cudaStreamIsCapturing(stream, &status), "query contiguous prefix capture status");
    if (status != cudaStreamCaptureStatusNone)
        throw std::logic_error("CUDA contiguous prefix borrowing requires eager execution");
}
}

struct KVCacheCuda::Impl final : cuda::ContiguousKVProvider {
    struct Sequence { std::size_t slot,capacity; std::vector<std::size_t> written; };
    struct LayerView final : KVCache {
        Impl* owner; std::size_t index;
        LayerView(Impl* o,std::size_t i):owner(o),index(i){}
        void append(SeqId id,Pos pos,const Tensor& k,const Tensor& v) override { owner->append(index,id,pos,k,v); }
        void gather(SeqId id,Pos len,Tensor& k,Tensor& v) const override { owner->gather(index,id,len,k,v); }
        std::size_t block_size() const noexcept override { return owner->block_size; }
        std::size_t num_blocks(SeqId id) const override { return owner->num_blocks(id); }
    };
    std::size_t layers,heads,dim,max_sequences,max_tokens,element_bytes,block_size;
    DType dtype; int device; cudaStream_t stream; void* storage=nullptr;
    std::vector<std::size_t> free_slots;
    std::unordered_map<SeqId,Sequence> sequences;
    std::vector<std::unique_ptr<LayerView>> views;

    Impl(std::size_t l,std::size_t h,std::size_t d,std::size_t slots,std::size_t tokens,
         DType type,int ordinal,cudaStream_t s,std::size_t block)
      :layers(l),heads(h),dim(d),max_sequences(slots),max_tokens(tokens),element_bytes(dtype_size(type)),
       block_size(block),dtype(type),device(ordinal),stream(s) {
        if(!layers||!heads||!dim||!max_sequences||!max_tokens||max_tokens>2048||!block_size||
           (dtype!=DType::F32&&dtype!=DType::F16&&dtype!=DType::BF16)||device<0)
            throw std::invalid_argument("invalid CUDA KV configuration");
        int current=-1; check(cudaGetDevice(&current),"cudaGetDevice");
        if(current!=device) throw std::invalid_argument("CUDA KV device is not current");
        free_slots.reserve(max_sequences);
        for(std::size_t i=max_sequences;i-->0;)free_slots.push_back(i);
        sequences.reserve(max_sequences); views.reserve(layers);
        for(std::size_t i=0;i<layers;++i)views.push_back(std::make_unique<LayerView>(this,i));
        const auto bytes=bytes_for({max_sequences,layers,2,max_tokens,heads,dim,element_bytes});
        check(cudaMalloc(&storage,bytes),"cudaMalloc KV");
    }
    ~Impl(){
        if(storage){
            cudaSetDevice(device);
            cudaStreamSynchronize(stream);
            cudaFree(storage);
        }
    }
    std::size_t offset(const Sequence& s,std::size_t layer,std::size_t kv,std::size_t pos)const{
        return (((((s.slot*layers+layer)*2+kv)*max_tokens+pos)*heads)*dim)*element_bytes;
    }
    Sequence& sequence(SeqId id){auto i=sequences.find(id);if(i==sequences.end())throw std::out_of_range("unknown CUDA KV sequence");return i->second;}
    const Sequence& sequence(SeqId id)const{auto i=sequences.find(id);if(i==sequences.end())throw std::out_of_range("unknown CUDA KV sequence");return i->second;}
    void ensure_current_device()const{int current=-1;check(cudaGetDevice(&current),"cudaGetDevice");if(current!=device)throw std::invalid_argument("CUDA KV device is not current");}
    const Sequence& decode_sequence(SeqId id, Pos position) const {
        ensure_current_device();
        const auto& s = sequence(id);
        if (position < 0 || static_cast<std::uint64_t>(position) >= s.capacity)
            throw std::length_error("decode exceeds prepared CUDA KV capacity");
        if (!std::ranges::all_of(s.written, [position](std::size_t n) {
                return n == static_cast<std::size_t>(position);
            })) throw std::invalid_argument("decode requires matching all-layer cursors");
        return s;
    }
    cuda::ContiguousKVView view(std::size_t layer, SeqId id, Pos len) const override {
        ensure_current_device();
        require_eager(stream);
        if (layer >= layers) throw std::out_of_range("CUDA contiguous prefix layer");
        const auto& s = sequence(id);
        if (len <= 0 || static_cast<std::uint64_t>(len) > s.written[layer])
            throw std::invalid_argument("CUDA contiguous prefix requires a nonempty written layer prefix");
        return prefix(s, layer, len);
    }
    cuda::ContiguousKVView prefix(const Sequence& s, std::size_t layer, Pos len) const {
        const auto* base = static_cast<const std::byte*>(storage);
        return {base + offset(s,layer,0,0), base + offset(s,layer,1,0), len,
                heads, dim, dtype, device, stream, storage,
                bytes_for({max_sequences,layers,2,max_tokens,heads,dim,element_bytes})};
    }
    void append(std::size_t layer,SeqId id,Pos pos,const Tensor& k,const Tensor& v){
        ensure_current_device();
        auto& s=sequence(id);
        if(pos<0||static_cast<std::uint64_t>(pos)!=s.written[layer])throw std::invalid_argument("CUDA KV append position mismatch");
        if(static_cast<std::uint64_t>(pos)>=s.capacity)throw std::length_error("CUDA KV capacity exceeded");
        if(k.shape.size()!=3||k.shape[0]<=0||k.shape[0]>static_cast<Pos>(s.capacity)-pos||
           k.shape[1]!=static_cast<std::int64_t>(heads)||k.shape[2]!=static_cast<std::int64_t>(dim)||!std::ranges::equal(k.shape,v.shape))
            throw std::invalid_argument("CUDA KV append expects [tokens,heads,dim]");
        validate(k,dtype,device,k.shape);validate(v,dtype,device,k.shape);
        const auto count=element_count(k.shape), bytes=checked_multiply(count,element_bytes);
        check(cudaMemcpyAsync(static_cast<std::byte*>(storage)+offset(s,layer,0,pos),k.data,bytes,cudaMemcpyDeviceToDevice,stream),"copy K");
        check(cudaMemcpyAsync(static_cast<std::byte*>(storage)+offset(s,layer,1,pos),v.data,bytes,cudaMemcpyDeviceToDevice,stream),"copy V");
        s.written[layer]+=static_cast<std::size_t>(k.shape[0]);
    }
    void gather(std::size_t layer,SeqId id,Pos len,Tensor& k,Tensor& v)const{
        ensure_current_device();
        const auto& s=sequence(id);
        if(len<0||static_cast<std::uint64_t>(len)>s.written[layer])throw std::invalid_argument("CUDA KV gather beyond written prefix");
        const std::int64_t shape[]{len,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
        validate(k,dtype,device,shape);validate(v,dtype,device,shape);
        const auto count=element_count(shape),bytes=checked_multiply(count,element_bytes);
        if(!bytes)return;
        const auto a=reinterpret_cast<std::uintptr_t>(k.data),b=reinterpret_cast<std::uintptr_t>(v.data);
        if(a<=b?b-a<bytes:a-b<bytes)throw std::invalid_argument("CUDA KV gather outputs overlap");
        check(cudaMemcpyAsync(k.data,static_cast<const std::byte*>(storage)+offset(s,layer,0,0),bytes,cudaMemcpyDeviceToDevice,stream),"gather K");
        check(cudaMemcpyAsync(v.data,static_cast<const std::byte*>(storage)+offset(s,layer,1,0),bytes,cudaMemcpyDeviceToDevice,stream),"gather V");
    }
    std::size_t num_blocks(SeqId id)const{
        const auto& s=sequence(id);const auto written=*std::ranges::max_element(s.written);
        return written/block_size+(written%block_size!=0);
    }
};

KVCacheCuda::KVCacheCuda(std::size_t layers,std::size_t kv_heads,std::size_t head_dim,std::size_t max_sequences,
 std::size_t max_tokens,DType dtype,int device,cudaStream_t stream,std::size_t block_size)
 :impl_(std::make_unique<Impl>(layers,kv_heads,head_dim,max_sequences,max_tokens,dtype,device,stream,block_size)){}
KVCacheCuda::~KVCacheCuda()=default;
KVCache& KVCacheCuda::layer(std::size_t i){if(i>=impl_->layers)throw std::out_of_range("CUDA KV layer");return *impl_->views[i];}
const KVCache& KVCacheCuda::layer(std::size_t i)const{if(i>=impl_->layers)throw std::out_of_range("CUDA KV layer");return *impl_->views[i];}
void KVCacheCuda::prepare_sequence(SeqId id,Pos capacity){
 if(impl_->sequences.contains(id))throw std::invalid_argument("CUDA KV sequence already exists");
 if(capacity<=0||static_cast<std::uint64_t>(capacity)>impl_->max_tokens)throw std::length_error("invalid CUDA KV capacity");
 if(impl_->free_slots.empty())throw std::length_error("CUDA KV slots exhausted");
 auto lengths=std::vector<std::size_t>(impl_->layers,0);const auto slot=impl_->free_slots.back();
 impl_->sequences.emplace(id,Impl::Sequence{slot,static_cast<std::size_t>(capacity),std::move(lengths)});impl_->free_slots.pop_back();
}
void KVCacheCuda::release_sequence(SeqId id){
 auto i=impl_->sequences.find(id);if(i==impl_->sequences.end())throw std::out_of_range("unknown CUDA KV sequence");
 // Reuse on the same stream is ordered after previous writes without a host synchronization.
 impl_->free_slots.push_back(i->second.slot);impl_->sequences.erase(i);
}
const cuda::ContiguousKVProvider* KVCacheCuda::device_prefix() {
    impl_->ensure_current_device();
    require_eager(impl_->stream);
    return impl_.get();
}
void KVCacheCuda::check_decode_row(SeqId id, Pos position, const Tensor& input, const Tensor& output) const {
    require_eager(impl_->stream);
    if (!position) throw std::invalid_argument("batched decode requires a written prefix");
    (void)check_batch_row(id, position, 1, input, &output);
}
std::size_t KVCacheCuda::check_batch_row(SeqId id, Pos position, Pos length,
                                        const Tensor& input, const Tensor* output) const {
    const auto& seq = impl_->decode_sequence(id, position);
    if (length <= 0 || static_cast<std::uint64_t>(length) > seq.capacity - static_cast<std::size_t>(position))
        throw std::length_error("batch exceeds prepared CUDA KV capacity");
    const auto pool = reinterpret_cast<std::uintptr_t>(impl_->storage);
    const auto extent = impl_->prefix(seq, 0, position).pool_bytes;
    for (const auto* t : {&input, output}) {
        if (!t) continue;
        const auto p = reinterpret_cast<std::uintptr_t>(t->data);
        const auto bytes = tensor_byte_size(t->dtype, t->shape);
        if (!p || bytes > std::numeric_limits<std::uintptr_t>::max() - p ||
            (p < pool ? pool - p < bytes : p - pool < extent))
            throw std::invalid_argument("invalid or overlapping contiguous KV I/O range");
    }
    return seq.slot;
}

cuda::batch_detail::DenseKV KVCacheCuda::decode_layout(const cuda::batch_detail::Row* rows) const {
    return {static_cast<std::uint16_t*>(impl_->storage), impl_->max_tokens * impl_->heads * impl_->dim,
            rows, false, false};
}
std::size_t KVCacheCuda::slot_offset(SeqId id) const {
    // Allocation covers all layers and both planes of each slot.
    return impl_->offset(impl_->sequence(id), 0, 0, 0) / sizeof(std::uint16_t);
}
void KVCacheCuda::commit_rows(std::span<const SeqId> ids, std::span<const Pos> positions) {
    // Single owner: every cursor was validated before staging. The submitted
    // writes are visible to a following batch on the same stream.
    for (std::size_t i = 0; i < ids.size(); ++i)
        std::ranges::fill(impl_->sequence(ids[i]).written, static_cast<std::size_t>(positions[i]) + 1);
}
#ifdef LEAF_ENABLE_CUDA_GRAPH
namespace {
__global__ void append_decode(const cuda::graph_detail::DecodeStep* step,
                              const std::uint16_t* k, const std::uint16_t* v,
                              std::uint16_t* keys, std::uint16_t* values, std::size_t width) {
    const auto offset = step->slot_offset + static_cast<std::size_t>(step->position) * width;
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
        keys[offset + i] = k[i];
        values[offset + i] = v[i];
    }
}
} // namespace

void KVCacheCuda::record_dynamic_append(const cuda::graph_detail::DecodeRecording&, std::size_t layer,
                                         Pos representative, const cuda::graph_detail::DecodeStep* step,
                                         const Tensor& k, const Tensor& v) {
    impl_->ensure_current_device();
    cudaStreamCaptureStatus status{};
    check(cudaStreamIsCapturing(impl_->stream, &status), "query dynamic KV capture");
    if (status != cudaStreamCaptureStatusActive || impl_->sequences.size() != 1 || !step ||
        layer >= impl_->layers || impl_->dtype != DType::BF16)
        throw std::logic_error("dynamic KV capture requires isolated BF16 scratch");
    auto& s = impl_->sequence(0);
    if (s.slot != 0 || representative <= 0 || static_cast<std::uint64_t>(representative) >= s.capacity ||
        s.written[layer] != static_cast<std::size_t>(representative))
        throw std::invalid_argument("invalid dynamic KV capture cursor");
    const std::int64_t shape[]{1, static_cast<Pos>(impl_->heads), static_cast<Pos>(impl_->dim)};
    validate(k, impl_->dtype, impl_->device, shape);
    validate(v, impl_->dtype, impl_->device, shape);
    auto* base = static_cast<std::byte*>(impl_->storage);
    append_decode<<<1, 256, 0, impl_->stream>>>(step, static_cast<const std::uint16_t*>(k.data),
        static_cast<const std::uint16_t*>(v.data),
        reinterpret_cast<std::uint16_t*>(base + impl_->offset(s, layer, 0, 0)),
        reinterpret_cast<std::uint16_t*>(base + impl_->offset(s, layer, 1, 0)), impl_->heads * impl_->dim);
    check(cudaGetLastError(), "record dynamic KV append");
    ++s.written[layer]; // disposable capture cursor, never a live request
}

std::size_t KVCacheCuda::decode_slot(SeqId id, Pos position) const {
    return impl_->decode_sequence(id, position).slot;
}

cuda::graph_detail::DecodeStep KVCacheCuda::decode_step(std::size_t slot, Pos position) const {
    if (slot >= impl_->max_sequences || position <= 0 || static_cast<std::uint64_t>(position) >= impl_->max_tokens)
        throw std::invalid_argument("invalid dynamic replay coordinates");
    // The complete pool extent was checked for overflow during allocation.
    return {position, slot * impl_->layers * 2 * impl_->max_tokens * impl_->heads * impl_->dim};
}

cuda::ContiguousKVView KVCacheCuda::recorded_decode_prefix(
    const cuda::graph_detail::DecodeRecording&, std::size_t layer, Pos position) const {
    impl_->ensure_current_device();
    cudaStreamCaptureStatus status{};
    check(cudaStreamIsCapturing(impl_->stream, &status), "query KV decode capture");
    if (status != cudaStreamCaptureStatusActive || impl_->sequences.size() != 1)
        throw std::logic_error("decode capture requires an isolated scratch sequence");
    const auto& scratch = impl_->sequence(0);
    if (layer >= impl_->layers || scratch.slot != 0 || position <= 0 ||
        static_cast<std::uint64_t>(position) >= scratch.capacity ||
        scratch.written[layer] != static_cast<std::size_t>(position) + 1)
        throw std::invalid_argument("invalid recorded decode prefix");
    return impl_->prefix(scratch, layer, position + 1);
}

void KVCacheCuda::commit_replayed_decode(SeqId id, Pos position, std::size_t slot) {
    if (decode_slot(id, position) != slot) throw std::logic_error("replay CUDA KV slot changed");
    std::ranges::fill(impl_->sequence(id).written, static_cast<std::size_t>(position) + 1);
}
#endif
cudaStream_t KVCacheCuda::stream()const noexcept{return impl_->stream;}
int KVCacheCuda::device()const noexcept{return impl_->device;}
std::size_t KVCacheCuda::layers()const noexcept{return impl_->layers;}
std::size_t KVCacheCuda::kv_heads()const noexcept{return impl_->heads;}
std::size_t KVCacheCuda::head_dim()const noexcept{return impl_->dim;}
std::size_t KVCacheCuda::max_tokens()const noexcept{return impl_->max_tokens;}
DType KVCacheCuda::dtype()const noexcept{return impl_->dtype;}
} // namespace leaf
