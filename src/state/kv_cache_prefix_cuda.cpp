#include "kv_cache_prefix_cuda.h"

#include "kv_cache_paged_cuda.h"
#include "kv_cache_prefix_state.h"

namespace leaf {
struct KVCachePagedWithPrefixCuda::Impl : detail::PrefixGroupState<KVCachePagedCuda> {
    using Base=detail::PrefixGroupState<KVCachePagedCuda>;
    Impl(std::size_t layers,std::size_t heads,std::size_t dim,std::size_t slots,
         std::size_t tokens,std::size_t pool,std::size_t max_cached,std::string identity,
         DType dtype,int device,cudaStream_t stream,std::size_t size)
        :Base(layers,heads,dim,slots,tokens,pool,max_cached,std::move(identity),size,dtype,device,stream){}
};

KVCachePagedWithPrefixCuda::KVCachePagedWithPrefixCuda(std::size_t layers,std::size_t heads,std::size_t dim,
    std::size_t slots,std::size_t tokens,std::size_t pool,std::size_t max_cached,std::string identity,
    DType dtype,int device,cudaStream_t stream,std::size_t block)
    :impl_(std::make_unique<Impl>(layers,heads,dim,slots,tokens,pool,max_cached,std::move(identity),dtype,device,stream,block)){}
KVCachePagedWithPrefixCuda::~KVCachePagedWithPrefixCuda()=default;
KVCache& KVCachePagedWithPrefixCuda::layer(std::size_t index){
    if(index>=impl_->views.size())throw std::out_of_range("CUDA prefix Group layer index");
    return *impl_->views[index];
}
const KVCache& KVCachePagedWithPrefixCuda::layer(std::size_t index)const{
    if(index>=impl_->views.size())throw std::out_of_range("CUDA prefix Group layer index");
    return *impl_->views[index];
}
void KVCachePagedWithPrefixCuda::prepare_sequence(SeqId id,Pos capacity){impl_->prepare_sequence(id,capacity);}
void KVCachePagedWithPrefixCuda::release_sequence(SeqId id){impl_->release_sequence(id);}
void KVCachePagedWithPrefixCuda::bind_prefix(SeqId id,std::span<const BlockId> ids){impl_->bind(id,ids);}
void KVCachePagedWithPrefixCuda::publish_prefix(SeqId id,std::span<const TokenId> tokens,Pos completed){impl_->publish(id,tokens,completed);}
void KVCachePagedWithPrefixCuda::evict_prefixes(std::size_t target){impl_->evict(target);}
bool KVCachePagedWithPrefixCuda::reclaim_for(std::size_t required){return impl_->reclaim_for(required);}
cuda::PagedKVProvider* KVCachePagedWithPrefixCuda::device_pages(){return impl_->cache->device_pages();}
#ifdef LEAF_ENABLE_CUDA_GRAPH
KVCachePagedCuda& KVCachePagedWithPrefixCuda::graph_pool() { return *impl_->cache; }
#endif
void KVCachePagedWithPrefixCuda::synchronize(){impl_->cache->synchronize();}
std::size_t KVCachePagedWithPrefixCuda::cached_blocks()const noexcept{return impl_->indexed_blocks;}
std::size_t KVCachePagedWithPrefixCuda::free_blocks()const noexcept{return impl_->cache->free_blocks();}
std::vector<BlockId> KVCachePagedWithPrefixCuda::block_ids(SeqId id)const{return impl_->cache->block_ids(id);}
std::vector<BlockId> KVCachePagedWithPrefixCuda::peek_cached_blocks(std::span<const TokenId> tokens)const{
    return impl_->find(tokens,impl_->block,false);
}
cudaStream_t KVCachePagedWithPrefixCuda::stream()const noexcept{return impl_->cache->stream();}
int KVCachePagedWithPrefixCuda::device()const noexcept{return impl_->cache->device();}
std::size_t KVCachePagedWithPrefixCuda::layers()const noexcept{return impl_->cache->layers();}
std::size_t KVCachePagedWithPrefixCuda::kv_heads()const noexcept{return impl_->cache->kv_heads();}
std::size_t KVCachePagedWithPrefixCuda::head_dim()const noexcept{return impl_->cache->head_dim();}
std::size_t KVCachePagedWithPrefixCuda::max_tokens()const noexcept{return impl_->cache->max_tokens();}
DType KVCachePagedWithPrefixCuda::dtype()const noexcept{return impl_->cache->dtype();}

} // namespace leaf
