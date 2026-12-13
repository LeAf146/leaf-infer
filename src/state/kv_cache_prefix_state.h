#pragma once

#include "kv_cache.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

// Private implementation shared by the actual CPU and CUDA Prefix adapters.
// All matching/reference/LRU rules live here; backend completion policy stays
// with the paged Group. This is never instantiated by the Contiguous path.
namespace leaf::detail {
template<class Cache>
struct PrefixGroupState {
    struct Entry {std::vector<TokenId> tokens;std::vector<BlockId> blocks;};
    struct LayerView final : KVCache {
        PrefixGroupState* owner;
        KVCache& backing;
        LayerView(PrefixGroupState* state,KVCache& view):owner(state),backing(view){}
        void append(SeqId id,Pos pos,const Tensor& k,const Tensor& v) override {backing.append(id,pos,k,v);}
        void gather(SeqId id,Pos len,Tensor& k,Tensor& v)const override {backing.gather(id,len,k,v);}
        std::size_t block_size()const noexcept override{return backing.block_size();}
        std::size_t num_blocks(SeqId id)const override{return backing.num_blocks(id);}
        std::vector<BlockId> find_cached_blocks(std::span<const TokenId> tokens,std::size_t size)const override {
            return owner->find(tokens,size);
        }
        void retain_blocks(std::span<const BlockId> ids) override {owner->retain_caller(ids);}
        void release_blocks(std::span<const BlockId> ids) override {owner->release_caller(ids);}
    };
    std::unique_ptr<Cache> cache;
    const std::size_t max_tokens,block,budget;
    const std::string model_identity;
    std::vector<std::size_t> caller_refs;
    std::unordered_map<SeqId,std::vector<TokenId>> known_tokens;
    std::vector<std::unique_ptr<LayerView>> views;
    mutable std::list<Entry> entries; // Front is most recently used.
    std::size_t indexed_blocks=0;

    template<class... BackendArgs>
    PrefixGroupState(std::size_t layers,std::size_t heads,std::size_t dim,std::size_t slots,
                     std::size_t tokens,std::size_t pool,std::size_t max_cached,std::string identity,
                     std::size_t size,BackendArgs&&... backend_args)
        :max_tokens(tokens),block(size),budget(max_cached),model_identity(std::move(identity)){
        if(model_identity.empty()||budget==0||budget>pool)
            throw std::invalid_argument("prefix index requires model identity and a nonzero block budget within the pool");
        cache=std::make_unique<Cache>(layers,heads,dim,slots,tokens,pool,std::forward<BackendArgs>(backend_args)...,size);
        caller_refs.resize(pool,0);known_tokens.reserve(slots);views.reserve(layers);
        for(std::size_t layer=0;layer<layers;++layer)views.push_back(std::make_unique<LayerView>(this,cache->layer(layer)));
    }
    ~PrefixGroupState(){
        try{evict(0);}catch(...){/* Backing destruction still drains/frees its pool. */}
    }
    void check_ready()const{
        if constexpr(requires(const Cache& backing){backing.check_ready();})cache->check_ready();
    }
    void prepare_sequence(SeqId id,Pos capacity){
        check_ready();
        const auto [entry,inserted]=known_tokens.emplace(id,std::vector<TokenId>{});
        if(!inserted)throw std::invalid_argument("prefix Group sequence already exists");
        try{cache->prepare_sequence(id,capacity);}catch(...){known_tokens.erase(entry);throw;}
    }
    void release_sequence(SeqId id){
        check_ready();cache->release_sequence(id);known_tokens.erase(id);
    }
    void validate_tokens(std::span<const TokenId> tokens)const{
        if(tokens.size()>max_tokens)throw std::length_error("prefix token history exceeds context");
        if(std::ranges::any_of(tokens,[](TokenId id){return id<0;}))throw std::invalid_argument("prefix token IDs must be nonnegative");
    }
    void validate_caller_ids(std::span<const BlockId> ids,bool retain)const{
        for(auto current=ids.begin();current!=ids.end();++current){
            if(*current>=caller_refs.size())throw std::out_of_range("prefix reference ID outside pool");
            if(std::find(ids.begin(),current,*current)!=current)throw std::invalid_argument("duplicate prefix reference ID");
            const auto refs=caller_refs[static_cast<std::size_t>(*current)];
            if(retain&&refs==std::numeric_limits<std::size_t>::max())throw std::overflow_error("caller prefix reference overflow");
            if(!retain&&refs==0)throw std::logic_error("caller owns no retained prefix reference");
        }
    }
    void retain_caller(std::span<const BlockId> ids){
        check_ready();
        validate_caller_ids(ids,true);
        cache->layer(0).retain_blocks(ids);
        for(const auto id:ids)++caller_refs[static_cast<std::size_t>(id)];
    }
    void release_caller(std::span<const BlockId> ids){
        check_ready();
        validate_caller_ids(ids,false);
        cache->layer(0).release_blocks(ids);
        for(const auto id:ids)--caller_refs[static_cast<std::size_t>(id)];
    }
    std::vector<BlockId> find(std::span<const TokenId> tokens,std::size_t size,bool touch=true)const{
        check_ready();
        if(size!=block)throw std::invalid_argument("prefix lookup block size mismatch");
        validate_tokens(tokens);
        if(tokens.size()<=1)return {};
        const auto limit=((tokens.size()-1)/block)*block;
        auto best=entries.end();std::size_t best_blocks=0;
        for(auto it=entries.begin();it!=entries.end();++it){
            const auto length=std::min(limit,it->tokens.size());
            std::size_t matched=0;
            while(matched<length&&tokens[matched]==it->tokens[matched])++matched;
            const auto count=matched/block;
            if(count>best_blocks){best=it;best_blocks=count;}
        }
        if(best==entries.end())return {};
        std::vector<BlockId> result(best->blocks.begin(),best->blocks.begin()+static_cast<std::ptrdiff_t>(best_blocks));
        // Inspecting waiters must not promote an entry that nobody will use.
        if(touch)entries.splice(entries.begin(),entries,best);
        return result;
    }
    void evict_oldest(){
        auto oldest=std::prev(entries.end());
        cache->layer(0).release_blocks(oldest->blocks); // Only the index's own references.
        indexed_blocks-=oldest->blocks.size();
        entries.erase(oldest);
    }
    void evict(std::size_t target){
        check_ready();
        while(indexed_blocks>target)evict_oldest();
    }
    bool reclaim_for(std::size_t required_free_blocks){
        check_ready();
        while(cache->free_blocks()<required_free_blocks&&!entries.empty())evict_oldest();
        return cache->free_blocks()>=required_free_blocks;
    }
    void publish(SeqId id,std::span<const TokenId> tokens,Pos completed){
        check_ready();
        auto& known=known_tokens.at(id);
        validate_tokens(tokens);
        if(completed<0||static_cast<std::uint64_t>(completed)>tokens.size()||completed>cache->completed_length(id))
            throw std::invalid_argument("prefix publication exceeds completed token history");
        const auto overlap=std::min(tokens.size(),known.size());
        if(!std::equal(known.begin(),known.begin()+static_cast<std::ptrdiff_t>(overlap),tokens.begin()))
            throw std::invalid_argument("prefix publication conflicts with bound or previously published history");
        const auto length=static_cast<std::size_t>(completed);
        std::vector<TokenId> learned;
        if(length>known.size())learned.assign(tokens.begin(),tokens.begin()+static_cast<std::ptrdiff_t>(length));
        const auto count=std::min(length/block,budget),cached_length=count*block;
        if(count==0){if(!learned.empty())known.swap(learned);return;}
        const auto cached_tokens=tokens.first(cached_length);
        for(auto it=entries.begin();it!=entries.end();++it){
            if(!std::ranges::equal(cached_tokens,it->tokens))continue;
            if(!learned.empty())known.swap(learned);
            entries.splice(entries.begin(),entries,it); // Same exact key keeps its original coherent chain.
            return;
        }
        auto ids=cache->block_ids(id);ids.resize(count);
        // Allocate every entry/history buffer before acquiring index references.
        std::list<Entry> staged;
        staged.push_back({std::vector<TokenId>(cached_tokens.begin(),cached_tokens.end()),std::move(ids)});
        cache->layer(0).retain_blocks(staged.front().blocks);
        entries.splice(entries.begin(),staged,staged.begin());
        indexed_blocks+=count;
        if(!learned.empty())known.swap(learned);
        evict(budget); // No allocations or caller-reference mutations in eviction.
    }
    void bind(SeqId id,std::span<const BlockId> ids){
        check_ready();
        auto& known=known_tokens.at(id);
        validate_caller_ids(ids,false);
        if(ids.empty()){cache->bind_prefix(id,ids);return;}
        auto entry=std::find_if(entries.begin(),entries.end(),[&](const Entry& candidate){
            return candidate.blocks.size()>=ids.size()&&std::ranges::equal(ids,std::span<const BlockId>(candidate.blocks).first(ids.size()));
        });
        if(entry==entries.end())throw std::invalid_argument("prefix binding requires a currently indexed coherent chain");
        const auto length=checked_multiply(ids.size(),block);
        std::vector<TokenId> bound_tokens(entry->tokens.begin(),entry->tokens.begin()+static_cast<std::ptrdiff_t>(length));
        cache->bind_prefix(id,ids);
        for(const auto block_id:ids)--caller_refs[static_cast<std::size_t>(block_id)];
        known.swap(bound_tokens);
    }
};

} // namespace leaf::detail
