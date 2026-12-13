#include "kv_cache_prefix.h"

#include "kv_cache_paged.h"
#include "kv_cache_prefix_state.h"

namespace leaf {
struct KVCachePagedWithPrefix::Impl : detail::PrefixGroupState<KVCachePaged> {
    using Base=detail::PrefixGroupState<KVCachePaged>;
    Impl(std::size_t layers,std::size_t heads,std::size_t dim,std::size_t slots,
         std::size_t tokens,std::size_t pool,std::size_t max_cached,std::string identity,DType dtype,std::size_t size)
        :Base(layers,heads,dim,slots,tokens,pool,max_cached,std::move(identity),size,dtype){}
};


KVCachePagedWithPrefix::KVCachePagedWithPrefix(std::size_t layers,std::size_t heads,std::size_t dim,
    std::size_t slots,std::size_t tokens,std::size_t pool,std::size_t max_cached,std::string identity,DType dtype,std::size_t block)
    :impl_(std::make_unique<Impl>(layers,heads,dim,slots,tokens,pool,max_cached,std::move(identity),dtype,block)){}
KVCachePagedWithPrefix::~KVCachePagedWithPrefix()=default;
KVCache& KVCachePagedWithPrefix::layer(std::size_t index){
    if(index>=impl_->views.size())throw std::out_of_range("prefix Group layer index");
    return *impl_->views[index];
}
const KVCache& KVCachePagedWithPrefix::layer(std::size_t index)const{
    if(index>=impl_->views.size())throw std::out_of_range("prefix Group layer index");
    return *impl_->views[index];
}
void KVCachePagedWithPrefix::prepare_sequence(SeqId id,Pos capacity){impl_->prepare_sequence(id,capacity);}
void KVCachePagedWithPrefix::release_sequence(SeqId id){
    impl_->release_sequence(id);
}
void KVCachePagedWithPrefix::bind_prefix(SeqId id,std::span<const BlockId> ids){impl_->bind(id,ids);}
void KVCachePagedWithPrefix::publish_prefix(SeqId id,std::span<const TokenId> tokens,Pos completed){impl_->publish(id,tokens,completed);}
void KVCachePagedWithPrefix::evict_prefixes(std::size_t target){impl_->evict(target);}
bool KVCachePagedWithPrefix::reclaim_for(std::size_t required){return impl_->reclaim_for(required);}
std::size_t KVCachePagedWithPrefix::cached_blocks()const noexcept{return impl_->indexed_blocks;}
std::size_t KVCachePagedWithPrefix::free_blocks()const noexcept{return impl_->cache->free_blocks();}
std::vector<BlockId> KVCachePagedWithPrefix::block_ids(SeqId id)const{return impl_->cache->block_ids(id);}
std::vector<BlockId> KVCachePagedWithPrefix::peek_cached_blocks(std::span<const TokenId> tokens)const{
    return impl_->find(tokens,impl_->block,false);
}

} // namespace leaf
