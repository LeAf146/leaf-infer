#include "kv_cache_paged.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace leaf {
namespace {
std::size_t ceil_blocks(std::size_t tokens,std::size_t block){
    return tokens/block+(tokens%block!=0);
}
std::size_t validate_tensor(const Tensor& tensor,DType dtype,std::span<const std::int64_t> shape){
    if(tensor.device!=Device{}||tensor.dtype!=dtype||tensor.quant||!std::ranges::equal(tensor.shape,shape))
        throw std::invalid_argument("paged KV tensor dtype, device or shape mismatch");
    const auto bytes=tensor_byte_size(dtype,shape);
    if(bytes&&(!tensor.data||reinterpret_cast<std::uintptr_t>(tensor.data)%dtype_size(dtype)))
        throw std::invalid_argument("paged KV tensor requires aligned nonnull storage");
    return bytes;
}
bool overlaps(const void* a,const void* b,std::size_t bytes){
    const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
    return x<=y?y-x<bytes:x-y<bytes;
}
}

struct KVCachePaged::Impl {
    struct Block {
        std::size_t owners=0,external=0,completed_layers=0,logical_index=0;
        std::uint64_t identity=0,parent=0;
    };
    struct Sequence {
        std::size_t capacity;
        std::vector<BlockId> blocks;
        std::vector<std::size_t> written;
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
    std::vector<std::byte> storage;
    std::vector<BlockId> free;
    std::vector<Block> blocks;
    std::uint64_t next_identity=1;
    std::unordered_map<SeqId,Sequence> sequences;
    std::vector<std::unique_ptr<LayerView>> views;

    Impl(std::size_t layer_count,std::size_t kv_heads,std::size_t head_dim,
         std::size_t slots,std::size_t tokens,std::size_t pool,DType type,std::size_t block_size)
        :layers(layer_count),heads(kv_heads),dim(head_dim),max_sequences(slots),max_tokens(tokens),
         block(block_size),token_bytes(0),dtype(type){
        const auto max_dimension=static_cast<std::uint64_t>(std::numeric_limits<Pos>::max());
        if(!layers||!heads||!dim||!slots||!tokens||!pool||!block||
           heads>max_dimension||dim>max_dimension||tokens>max_dimension||block>max_dimension||
           (dtype!=DType::F32&&dtype!=DType::F16&&dtype!=DType::BF16))
            throw std::invalid_argument("invalid paged KV configuration");
        token_bytes=checked_multiply(checked_multiply(heads,dim),dtype_size(dtype));
        auto bytes=checked_multiply(pool,layers);
        bytes=checked_multiply(checked_multiply(bytes,2),block);
        storage.resize(checked_multiply(bytes,token_bytes));
        blocks.resize(pool);
        free.reserve(pool);
        for(std::size_t id=pool;id-->0;)free.push_back(static_cast<BlockId>(id));
        sequences.reserve(slots);views.reserve(layers);
        for(std::size_t layer=0;layer<layers;++layer)views.push_back(std::make_unique<LayerView>(this,layer));
    }
    Sequence& sequence(SeqId id){
        const auto found=sequences.find(id);
        if(found==sequences.end())throw std::out_of_range("unknown paged KV sequence");
        return found->second;
    }
    const Sequence& sequence(SeqId id)const{
        const auto found=sequences.find(id);
        if(found==sequences.end())throw std::out_of_range("unknown paged KV sequence");
        return found->second;
    }
    std::size_t offset(BlockId id,std::size_t layer,std::size_t kv,std::size_t token)const noexcept{
        // Pool allocation checked the entire layout product at construction.
        return ((((static_cast<std::size_t>(id)*layers+layer)*2+kv)*block+token)*token_bytes);
    }
    Block& live_block(BlockId id){
        if(id>=blocks.size())throw std::out_of_range("paged KV block ID outside pool");
        auto& entry=blocks[static_cast<std::size_t>(id)];
        if(entry.owners==0&&entry.external==0)throw std::logic_error("paged KV block is not live");
        return entry;
    }
    void validate_unique(std::span<const BlockId> ids)const{
        for(auto current=ids.begin();current!=ids.end();++current)
            if(std::find(ids.begin(),current,*current)!=current)
                throw std::invalid_argument("duplicate paged KV block reference");
    }
    void recycle_if_unused(BlockId id){
        auto& entry=blocks[static_cast<std::size_t>(id)];
        if(entry.owners==0&&entry.external==0){entry={};free.push_back(id);}
    }
    void retain(std::span<const BlockId> ids){
        validate_unique(ids);
        for(const auto id:ids){
            const auto& entry=live_block(id);
            if(entry.completed_layers!=layers)throw std::logic_error("only complete Group blocks can be retained");
            if(entry.external==std::numeric_limits<std::size_t>::max())throw std::overflow_error("paged KV reference overflow");
        }
        for(const auto id:ids)++blocks[static_cast<std::size_t>(id)].external;
    }
    void release(std::span<const BlockId> ids){
        validate_unique(ids);
        for(const auto id:ids)
            if(live_block(id).external==0)throw std::logic_error("no external paged KV reference to release");
        for(const auto id:ids){--blocks[static_cast<std::size_t>(id)].external;recycle_if_unused(id);}
    }
    void bind(SeqId id,std::span<const BlockId> ids){
        auto& seq=sequence(id);
        if(!seq.blocks.empty()||std::ranges::any_of(seq.written,[](std::size_t value){return value!=0;}))
            throw std::logic_error("prefix binding requires an empty prepared sequence");
        const auto length=checked_multiply(ids.size(),block);
        if(length>seq.capacity)throw std::length_error("bound prefix exceeds sequence capacity");
        validate_unique(ids);
        std::uint64_t parent=0;
        for(std::size_t index=0;index<ids.size();++index){
            const auto& entry=live_block(ids[index]);
            if(entry.external==0)throw std::logic_error("prefix binding requires retained external references");
            if(entry.completed_layers!=layers||entry.logical_index!=index||entry.parent!=parent)
                throw std::invalid_argument("prefix block history or completion mismatch");
            if(entry.owners==std::numeric_limits<std::size_t>::max())throw std::overflow_error("paged KV owner overflow");
            parent=entry.identity;
        }
        // prepare reserved enough metadata for every admissible prefix.
        seq.blocks.assign(ids.begin(),ids.end());
        for(const auto block_id:ids){auto& entry=blocks[static_cast<std::size_t>(block_id)];--entry.external;++entry.owners;}
        std::ranges::fill(seq.written,length);
    }
    void append(std::size_t layer,SeqId id,Pos pos,const Tensor& k,const Tensor& v){
        auto& seq=sequence(id);
        if(pos<0||static_cast<std::uint64_t>(pos)!=seq.written[layer])
            throw std::invalid_argument("paged KV append position must equal layer cursor");
        if(static_cast<std::uint64_t>(pos)>=seq.capacity)throw std::length_error("paged KV capacity exceeded");
        if(k.shape.size()!=3||k.shape[0]<=0||k.shape[0]>static_cast<Pos>(seq.capacity)-pos||
           k.shape[1]!=static_cast<std::int64_t>(heads)||k.shape[2]!=static_cast<std::int64_t>(dim))
            throw std::invalid_argument("paged KV append expects [tokens,heads,dim] within capacity");
        (void)validate_tensor(k,dtype,k.shape);
        (void)validate_tensor(v,dtype,k.shape);
        const auto start=static_cast<std::size_t>(pos),length=static_cast<std::size_t>(k.shape[0]);
        const auto required=ceil_blocks(start+length,block);
        const auto additional=required>seq.blocks.size()?required-seq.blocks.size():0;
        if(additional>free.size())throw std::length_error("paged KV physical block pool exhausted");
        if(additional>std::numeric_limits<std::uint64_t>::max()-next_identity)
            throw std::overflow_error("paged KV block identity exhausted");
        for(std::size_t index=start/block;index<required&&index<seq.blocks.size();++index){
            const auto& entry=blocks[static_cast<std::size_t>(seq.blocks[index])];
            if(entry.owners!=1||entry.external!=0)
                throw std::logic_error("cannot append into a shared paged KV block");
        }
        // Metadata was reserved by prepare_sequence; no fallible operation remains.
        for(std::size_t i=0;i<additional;++i){
            const auto physical=free.back();
            const auto parent=seq.blocks.empty()?0:blocks[static_cast<std::size_t>(seq.blocks.back())].identity;
            blocks[static_cast<std::size_t>(physical)]={1,0,0,seq.blocks.size(),next_identity++,parent};
            seq.blocks.push_back(physical);free.pop_back();
        }
        for(std::size_t copied=0;copied<length;){
            const auto position=start+copied,within=position%block;
            const auto count=std::min(length-copied,block-within),bytes=count*token_bytes;
            const auto physical=seq.blocks[position/block];
            std::memcpy(storage.data()+offset(physical,layer,0,within),static_cast<const std::byte*>(k.data)+copied*token_bytes,bytes);
            std::memcpy(storage.data()+offset(physical,layer,1,within),static_cast<const std::byte*>(v.data)+copied*token_bytes,bytes);
            copied+=count;
        }
        const auto end=start+length;
        // A layer cursor only advances, so each full block is counted once per layer.
        for(std::size_t index=start/block;index<end/block;++index)
            ++blocks[static_cast<std::size_t>(seq.blocks[index])].completed_layers;
        seq.written[layer]=end;
    }
    void gather(std::size_t layer,SeqId id,Pos length,Tensor& k,Tensor& v)const{
        const auto& seq=sequence(id);
        if(length<0||static_cast<std::uint64_t>(length)>seq.written[layer])
            throw std::invalid_argument("paged KV gather exceeds layer written prefix");
        const std::int64_t shape[]{length,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
        const auto bytes=validate_tensor(k,dtype,shape);
        (void)validate_tensor(v,dtype,shape);
        if(!bytes)return;
        if(overlaps(k.data,v.data,bytes))throw std::invalid_argument("paged KV gather outputs overlap");
        for(std::size_t copied=0;copied<static_cast<std::size_t>(length);){
            const auto count=std::min(static_cast<std::size_t>(length)-copied,block);
            const auto physical=seq.blocks[copied/block];
            std::memcpy(static_cast<std::byte*>(k.data)+copied*token_bytes,storage.data()+offset(physical,layer,0,0),count*token_bytes);
            std::memcpy(static_cast<std::byte*>(v.data)+copied*token_bytes,storage.data()+offset(physical,layer,1,0),count*token_bytes);
            copied+=count;
        }
    }
};

KVCachePaged::KVCachePaged(std::size_t layers,std::size_t heads,std::size_t dim,std::size_t slots,
                           std::size_t tokens,std::size_t pool,DType dtype,std::size_t block)
    :impl_(std::make_unique<Impl>(layers,heads,dim,slots,tokens,pool,dtype,block)){}
KVCachePaged::~KVCachePaged()=default;
KVCache& KVCachePaged::layer(std::size_t index){
    if(index>=impl_->layers)throw std::out_of_range("paged KV layer index");
    return *impl_->views[index];
}
const KVCache& KVCachePaged::layer(std::size_t index)const{
    if(index>=impl_->layers)throw std::out_of_range("paged KV layer index");
    return *impl_->views[index];
}
void KVCachePaged::prepare_sequence(SeqId id,Pos capacity){
    if(impl_->sequences.contains(id))throw std::invalid_argument("paged KV sequence already exists");
    if(capacity<=0||static_cast<std::uint64_t>(capacity)>impl_->max_tokens)
        throw std::length_error("invalid paged KV sequence capacity");
    if(impl_->sequences.size()>=impl_->max_sequences)throw std::length_error("paged KV sequence slots exhausted");
    Impl::Sequence sequence{static_cast<std::size_t>(capacity),{},std::vector<std::size_t>(impl_->layers,0)};
    sequence.blocks.reserve(ceil_blocks(sequence.capacity,impl_->block));
    impl_->sequences.emplace(id,std::move(sequence));
}
void KVCachePaged::release_sequence(SeqId id){
    const auto found=impl_->sequences.find(id);
    if(found==impl_->sequences.end())throw std::out_of_range("unknown paged KV sequence");
    for(const auto block:found->second.blocks){
        --impl_->blocks[static_cast<std::size_t>(block)].owners;
        impl_->recycle_if_unused(block);
    }
    impl_->sequences.erase(found);
}
void KVCachePaged::bind_prefix(SeqId id,std::span<const BlockId> blocks){impl_->bind(id,blocks);}
std::vector<BlockId> KVCachePaged::block_ids(SeqId id)const{return impl_->sequence(id).blocks;}
std::size_t KVCachePaged::free_blocks()const noexcept{return impl_->free.size();}
Pos KVCachePaged::completed_length(SeqId id)const{
    return static_cast<Pos>(*std::ranges::min_element(impl_->sequence(id).written));
}

} // namespace leaf
