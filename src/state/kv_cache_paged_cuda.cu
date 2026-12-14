#include "kv_cache_paged_cuda.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace leaf {
namespace {
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
std::size_t ceil_blocks(std::size_t tokens,std::size_t block){return tokens/block+(tokens%block!=0);}
#ifdef LEAF_ENABLE_CUDA_GRAPH
__global__ void append_paged_step(const cuda::graph_detail::DecodeStep* step, const BlockId* table,
                                  const std::uint16_t* k, const std::uint16_t* v,
                                  std::uint16_t* keys, std::uint16_t* values, std::size_t stride,
                                  std::size_t page, std::size_t pool, std::size_t width) {
    const auto pos = static_cast<std::size_t>(step->position);
    const auto physical = table[step->slot_offset + pos / page];
    if (physical >= pool) return; // attention reports a corrupt mapping as NaN
    const auto offset = physical * stride + (pos % page) * width;
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
        keys[offset + i] = k[i];
        values[offset + i] = v[i];
    }
}
#endif
std::size_t validate(const Tensor& tensor,DType dtype,int device,std::span<const std::int64_t> shape){
    if(tensor.device!=Device{Backend::CUDA,device}||tensor.dtype!=dtype||tensor.quant||
       !std::ranges::equal(tensor.shape,shape))
        throw std::invalid_argument("CUDA paged KV tensor descriptor mismatch");
    const auto bytes=tensor_byte_size(dtype,shape);
    if(bytes&&(!tensor.data||reinterpret_cast<std::uintptr_t>(tensor.data)%dtype_size(dtype)))
        throw std::invalid_argument("CUDA paged KV requires aligned nonnull storage");
    return bytes;
}
bool overlaps(const void* a,const void* b,std::size_t bytes){
    const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
    return x<=y?y-x<bytes:x-y<bytes;
}
}

struct KVCachePagedCuda::Impl final : cuda::PagedKVProvider {
    static constexpr std::size_t no_row = std::numeric_limits<std::size_t>::max();

    // Only constructed for explicit device-table users. The Group drains the
    // stream before destroying these allocations or recycling a row.
    struct Tables {
        const std::size_t stride;
        std::vector<std::size_t> available;
        BlockId* host = nullptr;
        BlockId* device = nullptr;

        Tables(std::size_t slots, std::size_t entries) : stride(entries) {
            const auto bytes = checked_multiply(checked_multiply(slots, entries), sizeof(BlockId));
            available.reserve(slots);
            for (std::size_t row = slots; row-- > 0;) available.push_back(row);
            void* ptr = nullptr;
            check(cudaMallocHost(&ptr, bytes), "allocate pinned KV page rows");
            host = static_cast<BlockId*>(ptr);
            const auto status = cudaMalloc(&ptr, bytes);
            if (status != cudaSuccess) {
                cudaFreeHost(host);
                check(status, "allocate device KV page rows");
            }
            device = static_cast<BlockId*>(ptr);
        }
        Tables(const Tables&) = delete;
        Tables& operator=(const Tables&) = delete;
        ~Tables() { cudaFree(device); cudaFreeHost(host); }
    };
    std::unique_ptr<Tables> tables;

    struct Block {
        std::size_t owners=0,external=0,completed_layers=0,logical_index=0;
        std::uint64_t identity=0,parent=0;
    };
    struct Sequence {
        std::size_t capacity;
        std::vector<BlockId> blocks;
        std::vector<std::size_t> written;
        std::size_t table_row = no_row;
        std::size_t uploaded = 0; // immutable ID prefix already queued on this stream
    };
    struct LayerView final : KVCache {
        Impl* owner;
        std::size_t index;
        LayerView(Impl* group,std::size_t layer):owner(group),index(layer){}
        void append(SeqId id,Pos pos,const Tensor& k,const Tensor& v) override {owner->append(index,id,pos,k,v);}
        void gather(SeqId id,Pos len,Tensor& k,Tensor& v) const override {owner->gather(index,id,len,k,v);}
        std::size_t block_size()const noexcept override{return owner->block;}
        std::size_t num_blocks(SeqId id)const override{return owner->sequence(id).blocks.size();}
        void retain_blocks(std::span<const BlockId> ids) override {owner->retain(ids);}
        void release_blocks(std::span<const BlockId> ids) override {owner->release(ids);}
    };
    std::size_t layers,heads,dim,max_sequences,max_tokens,block,token_bytes;
    DType dtype;
    int device;
    cudaStream_t stream;
    void* storage=nullptr;
    mutable bool failed=false;
    std::vector<BlockId> free;
    std::vector<Block> blocks;
    std::uint64_t next_identity=1;
    std::unordered_map<SeqId,Sequence> sequences;
    std::vector<std::unique_ptr<LayerView>> views;

    Impl(std::size_t layer_count,std::size_t kv_heads,std::size_t head_dim,std::size_t slots,
         std::size_t tokens,std::size_t pool,DType type,int ordinal,cudaStream_t work_stream,std::size_t block_size)
        :layers(layer_count),heads(kv_heads),dim(head_dim),max_sequences(slots),max_tokens(tokens),
         block(block_size),token_bytes(0),dtype(type),device(ordinal),stream(work_stream){
        const auto max_dimension=static_cast<std::uint64_t>(std::numeric_limits<Pos>::max());
        if(!layers||!heads||!dim||!slots||!tokens||tokens>2048||!pool||!block||device<0||
           heads>max_dimension||dim>max_dimension||block>max_dimension||
           (dtype!=DType::F32&&dtype!=DType::F16&&dtype!=DType::BF16))
            throw std::invalid_argument("invalid CUDA paged KV configuration");
        token_bytes=checked_multiply(checked_multiply(heads,dim),dtype_size(dtype));
        auto bytes=checked_multiply(pool,layers);
        bytes=checked_multiply(checked_multiply(bytes,2),block);
        bytes=checked_multiply(bytes,token_bytes);
        ensure_ready();
        blocks.resize(pool);
        free.reserve(pool);
        for(std::size_t id=pool;id-->0;)free.push_back(static_cast<BlockId>(id));
        sequences.reserve(slots);views.reserve(layers);
        for(std::size_t layer=0;layer<layers;++layer)views.push_back(std::make_unique<LayerView>(this,layer));
        check(cudaMalloc(&storage,bytes),"cudaMalloc paged KV pool");
    }
    ~Impl(){
        if(storage){cudaSetDevice(device);cudaStreamSynchronize(stream);cudaFree(storage);}
    }
    void ensure_ready()const{
        if(failed)throw std::logic_error("CUDA paged KV Group failed; recreate it");
        int current=-1;check(cudaGetDevice(&current),"cudaGetDevice paged KV");
        if(current!=device)throw std::invalid_argument("CUDA paged KV device is not current");
    }
    void execution_status(cudaError_t status,const char* action)const{
        if(status!=cudaSuccess){failed=true;check(status,action);}
    }
    void synchronize(){
        ensure_ready();
        execution_status(cudaStreamSynchronize(stream),"synchronize paged KV");
    }
    Sequence& sequence(SeqId id){
        const auto found=sequences.find(id);
        if(found==sequences.end())throw std::out_of_range("unknown CUDA paged KV sequence");
        return found->second;
    }
    const Sequence& sequence(SeqId id)const{
        const auto found=sequences.find(id);
        if(found==sequences.end())throw std::out_of_range("unknown CUDA paged KV sequence");
        return found->second;
    }
    std::size_t offset(BlockId id,std::size_t layer,std::size_t kv,std::size_t token)const noexcept{
        return ((((static_cast<std::size_t>(id)*layers+layer)*2+kv)*block+token)*token_bytes);
    }
    void require_eager() const {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        check(cudaStreamIsCapturing(stream, &capture), "query KV table capture status");
        if (capture != cudaStreamCaptureStatusNone)
            throw std::logic_error("CUDA device page tables require eager execution");
    }
    cuda::PagedKVView view(std::size_t layer, SeqId id, Pos len) override {
        ensure_ready();
        require_eager();
        if (layer >= layers) throw std::out_of_range("CUDA page view layer index");
        auto& seq = sequence(id);
        if (len <= 0 || static_cast<std::uint64_t>(len) > seq.written[layer])
            throw std::invalid_argument("CUDA page view requires a nonempty written layer prefix");
        const auto count = ceil_blocks(static_cast<std::size_t>(len), block);
        upload_row(seq, count);
        return layout(layer, len, count, tables->device + seq.table_row * tables->stride);
    }
    void upload_row(Sequence& seq, std::size_t count) {
        if (seq.table_row == no_row) {
            if (tables->available.empty()) throw std::logic_error("missing CUDA page table row");
            seq.table_row = tables->available.back();
            tables->available.pop_back();
        }
        const auto start = seq.table_row * tables->stride;
        auto* row = tables->device + start;
        if (count > seq.uploaded) {
            // A live mapping only grows. Disjoint staging slices let a later
            // append queue another upload without racing a previous DMA read.
            const auto bytes = (count - seq.uploaded) * sizeof(BlockId);
            auto* staging = tables->host + start + seq.uploaded;
            std::memcpy(staging, seq.blocks.data() + seq.uploaded, bytes);
            execution_status(cudaMemcpyAsync(row + seq.uploaded, staging, bytes,
                                            cudaMemcpyHostToDevice, stream), "upload CUDA KV page IDs");
            seq.uploaded = count;
        }
    }
    cuda::PagedKVView layout(std::size_t layer, Pos len, std::size_t count, const BlockId* row) const {
        // The full pool product was checked before cudaMalloc. Offsets are
        // relative to this layer's K and V planes in physical block zero.
        const auto* base = static_cast<const std::byte*>(storage);
        return {row, base + offset(0, layer, 0, 0), base + offset(0, layer, 1, 0),
                layers * 2 * block * token_bytes, block, count, blocks.size(), heads, dim,
                len, dtype, device, stream, storage, tables->device,
                max_sequences * tables->stride};
    }
    void copy(void* dst,const void* src,std::size_t bytes,const char* action)const{
        execution_status(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,stream),action);
    }
    Block& live_block(BlockId id){
        if(id>=blocks.size())throw std::out_of_range("CUDA paged KV block ID outside pool");
        auto& entry=blocks[static_cast<std::size_t>(id)];
        if(entry.owners==0&&entry.external==0)throw std::logic_error("CUDA paged KV block is not live");
        return entry;
    }
    void validate_unique(std::span<const BlockId> ids)const{
        for(auto current=ids.begin();current!=ids.end();++current)
            if(std::find(ids.begin(),current,*current)!=current)
                throw std::invalid_argument("duplicate CUDA paged KV block reference");
    }
    void recycle_if_unused(BlockId id){
        auto& entry=blocks[static_cast<std::size_t>(id)];
        if(entry.owners==0&&entry.external==0){entry={};free.push_back(id);}
    }
    void retain(std::span<const BlockId> ids){
        ensure_ready();validate_unique(ids);
        for(const auto id:ids){
            const auto& entry=live_block(id);
            if(entry.completed_layers!=layers)throw std::logic_error("only complete CUDA Group blocks can be retained");
            if(entry.external==std::numeric_limits<std::size_t>::max())throw std::overflow_error("CUDA paged KV reference overflow");
        }
        if(!ids.empty())synchronize(); // Submitted writes become reusable only on completion.
        for(const auto id:ids)++blocks[static_cast<std::size_t>(id)].external;
    }
    void release(std::span<const BlockId> ids){
        ensure_ready();validate_unique(ids);
        for(const auto id:ids)
            if(live_block(id).external==0)throw std::logic_error("no external CUDA paged KV reference to release");
        if(!ids.empty())synchronize(); // Includes pending readers before the last reference is dropped.
        for(const auto id:ids){--blocks[static_cast<std::size_t>(id)].external;recycle_if_unused(id);}
    }
    void bind(SeqId id,std::span<const BlockId> ids){
        ensure_ready();
        auto& seq=sequence(id);
        if(!seq.blocks.empty()||std::ranges::any_of(seq.written,[](std::size_t value){return value!=0;}))
            throw std::logic_error("CUDA prefix binding requires an empty prepared sequence");
        const auto length=checked_multiply(ids.size(),block);
        if(length>seq.capacity)throw std::length_error("bound CUDA prefix exceeds sequence capacity");
        validate_unique(ids);
        std::uint64_t parent=0;
        for(std::size_t index=0;index<ids.size();++index){
            const auto& entry=live_block(ids[index]);
            if(entry.external==0)throw std::logic_error("CUDA prefix binding requires retained external references");
            if(entry.completed_layers!=layers||entry.logical_index!=index||entry.parent!=parent)
                throw std::invalid_argument("CUDA prefix block history or completion mismatch");
            if(entry.owners==std::numeric_limits<std::size_t>::max())throw std::overflow_error("CUDA paged KV owner overflow");
            parent=entry.identity;
        }
        if(!ids.empty())synchronize();
        seq.blocks.assign(ids.begin(),ids.end()); // Reserved by prepare; no device allocation.
        for(const auto block_id:ids){auto& entry=blocks[static_cast<std::size_t>(block_id)];--entry.external;++entry.owners;}
        std::ranges::fill(seq.written,length);
    }
    void check_budget(std::size_t additional) const {
        if (additional > free.size()) throw std::length_error("CUDA paged KV physical block pool exhausted");
        if (additional > std::numeric_limits<std::uint64_t>::max() - next_identity)
            throw std::overflow_error("CUDA paged KV block identity exhausted");
    }
    void acquire_page(Sequence& seq) {
        const auto physical = free.back();
        const auto parent = seq.blocks.empty() ? 0 : blocks[seq.blocks.back()].identity;
        blocks[physical] = {1, 0, 0, seq.blocks.size(), next_identity++, parent};
        seq.blocks.push_back(physical); // reserved at prepare_sequence
        free.pop_back();
    }
    void append(std::size_t layer,SeqId id,Pos pos,const Tensor& k,const Tensor& v){
        ensure_ready();
        auto& seq=sequence(id);
        if(pos<0||static_cast<std::uint64_t>(pos)!=seq.written[layer])
            throw std::invalid_argument("CUDA paged KV append position must equal layer cursor");
        if(static_cast<std::uint64_t>(pos)>=seq.capacity)throw std::length_error("CUDA paged KV capacity exceeded");
        if(k.shape.size()!=3||k.shape[0]<=0||k.shape[0]>static_cast<Pos>(seq.capacity)-pos||
           k.shape[1]!=static_cast<std::int64_t>(heads)||k.shape[2]!=static_cast<std::int64_t>(dim))
            throw std::invalid_argument("CUDA paged KV append expects [tokens,heads,dim] within capacity");
        (void)validate(k,dtype,device,k.shape);(void)validate(v,dtype,device,k.shape);
        const auto start=static_cast<std::size_t>(pos),length=static_cast<std::size_t>(k.shape[0]);
        const auto required=ceil_blocks(start+length,block);
        const auto additional=required>seq.blocks.size()?required-seq.blocks.size():0;
        check_budget(additional);
        for(std::size_t index=start/block;index<required&&index<seq.blocks.size();++index){
            const auto& entry=blocks[static_cast<std::size_t>(seq.blocks[index])];
            if(entry.owners!=1||entry.external!=0)
                throw std::logic_error("cannot append into a shared CUDA paged KV block");
        }
        // Block table capacity was reserved by prepare; submission errors are fatal.
        for(std::size_t i=0;i<additional;++i) acquire_page(seq);
        for(std::size_t copied=0;copied<length;){
            const auto position=start+copied,within=position%block;
            const auto count=std::min(length-copied,block-within),bytes=count*token_bytes;
            const auto physical=seq.blocks[position/block];
            copy(static_cast<std::byte*>(storage)+offset(physical,layer,0,within),
                 static_cast<const std::byte*>(k.data)+copied*token_bytes,bytes,"append paged K");
            copy(static_cast<std::byte*>(storage)+offset(physical,layer,1,within),
                 static_cast<const std::byte*>(v.data)+copied*token_bytes,bytes,"append paged V");
            copied+=count;
        }
        const auto end=start+length;
        for(std::size_t index=start/block;index<end/block;++index)
            ++blocks[static_cast<std::size_t>(seq.blocks[index])].completed_layers;
        seq.written[layer]=end;
    }
    void gather(std::size_t layer,SeqId id,Pos length,Tensor& k,Tensor& v)const{
        ensure_ready();
        const auto& seq=sequence(id);
        if(length<0||static_cast<std::uint64_t>(length)>seq.written[layer])
            throw std::invalid_argument("CUDA paged KV gather exceeds layer written prefix");
        const std::int64_t shape[]{length,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
        const auto bytes=validate(k,dtype,device,shape);(void)validate(v,dtype,device,shape);
        if(!bytes)return;
        if(overlaps(k.data,v.data,bytes))throw std::invalid_argument("CUDA paged KV gather outputs overlap");
        for(std::size_t copied=0;copied<static_cast<std::size_t>(length);){
            const auto count=std::min(static_cast<std::size_t>(length)-copied,block);
            const auto physical=seq.blocks[copied/block];
            copy(static_cast<std::byte*>(k.data)+copied*token_bytes,
                 static_cast<const std::byte*>(storage)+offset(physical,layer,0,0),count*token_bytes,"gather paged K");
            copy(static_cast<std::byte*>(v.data)+copied*token_bytes,
                 static_cast<const std::byte*>(storage)+offset(physical,layer,1,0),count*token_bytes,"gather paged V");
            copied+=count;
        }
    }
};

KVCachePagedCuda::KVCachePagedCuda(std::size_t layers,std::size_t heads,std::size_t dim,std::size_t slots,
                                   std::size_t tokens,std::size_t pool,DType dtype,int device,cudaStream_t stream,std::size_t block)
    :impl_(std::make_unique<Impl>(layers,heads,dim,slots,tokens,pool,dtype,device,stream,block)){}
KVCachePagedCuda::~KVCachePagedCuda()=default;
KVCache& KVCachePagedCuda::layer(std::size_t index){
    if(index>=impl_->layers)throw std::out_of_range("CUDA paged KV layer index");
    return *impl_->views[index];
}
const KVCache& KVCachePagedCuda::layer(std::size_t index)const{
    if(index>=impl_->layers)throw std::out_of_range("CUDA paged KV layer index");
    return *impl_->views[index];
}
void KVCachePagedCuda::prepare_sequence(SeqId id,Pos capacity){
    impl_->ensure_ready();
    if(impl_->sequences.contains(id))throw std::invalid_argument("CUDA paged KV sequence already exists");
    if(capacity<=0||static_cast<std::uint64_t>(capacity)>impl_->max_tokens)
        throw std::length_error("invalid CUDA paged KV sequence capacity");
    if(impl_->sequences.size()>=impl_->max_sequences)throw std::length_error("CUDA paged KV sequence slots exhausted");
    Impl::Sequence sequence{static_cast<std::size_t>(capacity),{},std::vector<std::size_t>(impl_->layers,0)};
    sequence.blocks.reserve(ceil_blocks(sequence.capacity,impl_->block));
    impl_->sequences.emplace(id,std::move(sequence));
}
void KVCachePagedCuda::release_sequence(SeqId id){
    impl_->ensure_ready();
    const auto found=impl_->sequences.find(id);
    if(found==impl_->sequences.end())throw std::out_of_range("unknown CUDA paged KV sequence");
    // Includes both table uploads and queued consumers of the borrowed view.
    impl_->synchronize();
    if (found->second.table_row != Impl::no_row)
        impl_->tables->available.push_back(found->second.table_row);
    for(const auto block:found->second.blocks){
        --impl_->blocks[static_cast<std::size_t>(block)].owners;
        impl_->recycle_if_unused(block);
    }
    impl_->sequences.erase(found);
}
void KVCachePagedCuda::bind_prefix(SeqId id,std::span<const BlockId> ids){impl_->bind(id,ids);}
cuda::PagedKVProvider* KVCachePagedCuda::device_pages(){
    impl_->ensure_ready();
    impl_->require_eager();
    if (!impl_->tables) {
        const auto entries = ceil_blocks(impl_->max_tokens, impl_->block);
        impl_->tables = std::make_unique<Impl::Tables>(impl_->max_sequences, entries);
    }
    return impl_.get();
}
void KVCachePagedCuda::synchronize(){impl_->synchronize();}
Pos KVCachePagedCuda::completed_length(SeqId id)const{
    impl_->ensure_ready();
    const auto& sequence=impl_->sequence(id);
    impl_->synchronize();
    return static_cast<Pos>(*std::ranges::min_element(sequence.written));
}
void KVCachePagedCuda::check_ready()const{impl_->ensure_ready();}
std::vector<BlockId> KVCachePagedCuda::block_ids(SeqId id)const{return impl_->sequence(id).blocks;}
std::size_t KVCachePagedCuda::free_blocks()const noexcept{return impl_->free.size();}
cudaStream_t KVCachePagedCuda::stream()const noexcept{return impl_->stream;}
int KVCachePagedCuda::device()const noexcept{return impl_->device;}
std::size_t KVCachePagedCuda::layers()const noexcept{return impl_->layers;}
std::size_t KVCachePagedCuda::kv_heads()const noexcept{return impl_->heads;}
std::size_t KVCachePagedCuda::head_dim()const noexcept{return impl_->dim;}
std::size_t KVCachePagedCuda::max_tokens()const noexcept{return impl_->max_tokens;}
DType KVCachePagedCuda::dtype()const noexcept{return impl_->dtype;}


#ifdef LEAF_ENABLE_CUDA_GRAPH
std::size_t KVCachePagedCuda::replay_slots() const {
    impl_->ensure_ready();
    impl_->require_eager();
    if (impl_->dtype != DType::BF16 || impl_->max_tokens < 2 || !impl_->sequences.empty() ||
        impl_->free.size() != impl_->blocks.size())
        throw std::invalid_argument("paged graph setup requires an empty BF16 pool and decode capacity");
    return impl_->max_sequences;
}

cuda::graph_detail::DecodeStep KVCachePagedCuda::stage_decode(SeqId id, Pos pos) {
    return {pos, stage_table_row(id, pos)};
}
#endif

cuda::batch_detail::PagedRows KVCachePagedCuda::decode_layout(const cuda::batch_detail::Row* rows,
                                                             bool recording) const {
    impl_->ensure_ready();
    if (recording) {
        cudaStreamCaptureStatus status{};
        check(cudaStreamIsCapturing(impl_->stream, &status), "query paged batch capture");
        if (status != cudaStreamCaptureStatusActive || !impl_->sequences.empty() ||
            impl_->free.size() != impl_->blocks.size())
            throw std::logic_error("paged batch capture requires an empty pool");
    } else {
        impl_->require_eager();
    }
    if (!impl_->tables || impl_->dtype != DType::BF16)
        throw std::logic_error("batched decode requires initialized BF16 page tables");
    const auto plane = impl_->block * impl_->heads * impl_->dim;
    return {static_cast<std::uint16_t*>(impl_->storage), plane, rows, impl_->tables->device,
            2 * impl_->layers * plane, impl_->blocks.size(),
            static_cast<int>(std::min(impl_->block, impl_->max_tokens))};
}

std::size_t KVCachePagedCuda::check_batch_row(SeqId id, Pos pos, Pos length,
                                              const Tensor& input, const Tensor* output) const {
    const auto& seq = impl_->sequence(id);
    if (pos < 0 || length <= 0 || static_cast<std::uint64_t>(pos) >= seq.capacity ||
        static_cast<std::uint64_t>(length) > seq.capacity - static_cast<std::size_t>(pos))
        throw std::length_error("paged graph batch exceeds prepared capacity");
    const auto written = static_cast<std::size_t>(pos);
    if (seq.blocks.size() != ceil_blocks(written, impl_->block) ||
        !std::ranges::all_of(seq.written, [written](auto n){ return n == written; }))
        throw std::invalid_argument("paged replay requires matching all-layer cursors");
    const auto& table = *impl_->tables;
    for (const auto* t : {&input, output}) {
        if (!t) continue; // no logits for an intermediate prefill chunk
        const auto a = reinterpret_cast<std::uintptr_t>(t->data);
        const auto bytes = tensor_byte_size(t->dtype, t->shape);
        if (bytes > std::numeric_limits<std::uintptr_t>::max() - a)
            throw std::invalid_argument("invalid paged graph I/O range");
        const auto aliases = [&](const void* ptr, std::size_t size) {
            const auto start = reinterpret_cast<std::uintptr_t>(ptr);
            return a < start ? start - a < bytes : a - start < size;
        };
        if (aliases(impl_->storage, impl_->offset(impl_->blocks.size(), 0, 0, 0)) ||
            aliases(table.device, impl_->max_sequences * table.stride * sizeof(BlockId)))
            throw std::invalid_argument("paged replay I/O aliases KV storage");
    }
    if (written % impl_->block) {
        const auto& tail = impl_->blocks[seq.blocks.back()];
        if (tail.owners != 1 || tail.external != 0 || tail.completed_layers != 0)
            throw std::logic_error("paged graph requires an exclusive incomplete tail");
    }
    return ceil_blocks(written + static_cast<std::size_t>(length), impl_->block) - seq.blocks.size();
}
void KVCachePagedCuda::check_batch_budget(std::size_t pages) const { impl_->check_budget(pages); }

std::size_t KVCachePagedCuda::stage_table_row(SeqId id, Pos pos) {
    auto& seq = impl_->sequence(id);
    // The owner preflighted the entire batch; all row IDs are distinct.
    if (static_cast<std::size_t>(pos) % impl_->block == 0) impl_->acquire_page(seq);
    impl_->upload_row(seq, seq.blocks.size());
    return seq.table_row * impl_->tables->stride;
}
void KVCachePagedCuda::commit_decode(SeqId id, Pos pos) {
    auto& seq = impl_->sequence(id);
    const auto end = static_cast<std::size_t>(pos) + 1;
    std::ranges::fill(seq.written, end);
    if (end % impl_->block == 0) impl_->blocks[seq.blocks.back()].completed_layers = impl_->layers;
}
void KVCachePagedCuda::fail_decode() noexcept { impl_->failed = true; }

#ifdef LEAF_ENABLE_CUDA_GRAPH

cuda::PagedKVView KVCachePagedCuda::record_decode_append(const cuda::graph_detail::DecodeRecording&,
        std::size_t layer, const cuda::graph_detail::DecodeStep* step, const Tensor& k, const Tensor& v) {
    impl_->ensure_ready();
    cudaStreamCaptureStatus status{};
    check(cudaStreamIsCapturing(impl_->stream, &status), "query paged decode capture");
    if (status != cudaStreamCaptureStatusActive || !step || !impl_->tables || impl_->dtype != DType::BF16 ||
        layer >= impl_->layers || impl_->sequences.size() != 1 || impl_->sequence(0).written[layer] != 1)
        throw std::logic_error("paged capture requires the isolated one-token scratch prefix");
    const std::int64_t shape[]{1, static_cast<Pos>(impl_->heads), static_cast<Pos>(impl_->dim)};
    validate(k, impl_->dtype, impl_->device, shape);
    validate(v, impl_->dtype, impl_->device, shape);
    // No live sequence address, page number or table row is captured.
    auto* base = static_cast<std::byte*>(impl_->storage);
    const auto view = impl_->layout(layer, 1, 1, impl_->tables->device);
    append_paged_step<<<1, 256, 0, impl_->stream>>>(step, view.table_base,
        static_cast<const std::uint16_t*>(k.data), static_cast<const std::uint16_t*>(v.data),
        reinterpret_cast<std::uint16_t*>(base + impl_->offset(0, layer, 0, 0)),
        reinterpret_cast<std::uint16_t*>(base + impl_->offset(0, layer, 1, 0)),
        view.page_stride_bytes / sizeof(std::uint16_t), view.block_size, view.pool_blocks,
        impl_->heads * impl_->dim);
    check(cudaGetLastError(), "record paged decode append");
    return view;
}
#endif
} // namespace leaf
