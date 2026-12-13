#include "kv_cache_prefix.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace leaf;
constexpr std::size_t heads=2,dim=2,width=heads*dim,block=4;
using Cache=KVCachePagedWithPrefix;
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class Error,class F> void expect_error(F&& action,const char* message){
    try{std::forward<F>(action)();}
    catch(const Error&){return;}
    catch(const std::exception& error){throw std::runtime_error(std::string(message)+": wrong exception: "+error.what());}
    throw std::runtime_error(std::string(message)+": accepted invalid operation");
}
float tag(std::size_t history,std::size_t layer,std::size_t kv,std::size_t token,std::size_t element){
    return static_cast<float>(history*100000+layer*2000+kv*1000+token*10+element);
}
void append_layer(Cache& cache,std::size_t layer,SeqId id,std::size_t start,std::size_t count,std::size_t history){
    std::vector<float> k(count*width),v(k.size());
    for(std::size_t t=0;t<count;++t)for(std::size_t e=0;e<width;++e){
        k[t*width+e]=tag(history,layer,0,start+t,e);v[t*width+e]=tag(history,layer,1,start+t,e);
    }
    const std::int64_t shape[]{static_cast<std::int64_t>(count),heads,dim};
    const Tensor kt{k.data(),DType::F32,shape,{}},vt{v.data(),DType::F32,shape,{}};
    cache.layer(layer).append(id,static_cast<Pos>(start),kt,vt);
}
void append_all(Cache& cache,std::size_t layers,SeqId id,std::size_t start,std::size_t count,std::size_t history){
    for(std::size_t layer=0;layer<layers;++layer)append_layer(cache,layer,id,start,count,history);
}
void check_contents(const Cache& cache,std::size_t layers,SeqId id,std::size_t length,
                    std::size_t prefix_length,std::size_t history,std::size_t tail_history){
    // gather always materializes [0,length), including when only a tail differs.
    std::vector<float> k(length*width),v(k.size());
    const std::int64_t shape[]{static_cast<std::int64_t>(length),heads,dim};
    for(std::size_t layer=0;layer<layers;++layer){
        Tensor kt{k.data(),DType::F32,shape,{}},vt{v.data(),DType::F32,shape,{}};
        cache.layer(layer).gather(id,static_cast<Pos>(length),kt,vt);
        for(std::size_t t=0;t<length;++t)for(std::size_t e=0;e<width;++e){
            const auto identity=t<prefix_length?history:tail_history;
            require(k[t*width+e]==tag(identity,layer,0,t,e)&&v[t*width+e]==tag(identity,layer,1,t,e),
                    "cached prefix or exclusive tail KV differs from logical expected values");
        }
    }
}
std::vector<TokenId> tokens(std::size_t count,TokenId first=1){
    std::vector<TokenId> result(count);
    for(std::size_t i=0;i<count;++i)result[i]=first+static_cast<TokenId>(i);
    return result;
}
std::vector<BlockId> find(const Cache& cache,const std::vector<TokenId>& prompt){
    return cache.layer(0).find_cached_blocks(prompt,block);
}

void constructors_and_exact_lookup(){
    expect_error<std::invalid_argument>([]{Cache cache(2,heads,dim,2,16,8,0,"model",DType::F32,block);},"zero cache budget");
    expect_error<std::invalid_argument>([]{Cache cache(2,heads,dim,2,16,8,9,"model",DType::F32,block);},"cache budget above pool");
    expect_error<std::invalid_argument>([]{Cache cache(2,heads,dim,2,16,8,4,"",DType::F32,block);},"empty model identity");
    Cache cache(2,heads,dim,3,16,8,4,"model-A",DType::F32,block);
    Cache other(2,heads,dim,1,16,4,4,"model-B",DType::F32,block);
    const auto a=tokens(12);auto extended=a;extended.push_back(77);
    require(find(cache,extended).empty(),"cold prefix index returned blocks");
    const auto* stable=&cache.layer(0);
    cache.prepare_sequence(1,12);append_all(cache,2,1,0,12,1);
    KVCacheGroup& group=cache;group.publish_prefix(1,a,12);
    const auto ids=cache.block_ids(1);
    require(ids.size()==3&&cache.cached_blocks()==3,"full-block publication count differs");
    for(const auto length:{0U,1U,4U,5U,8U,9U,12U}){
        const std::vector<TokenId> prompt(a.begin(),a.begin()+length);
        const auto hit=find(cache,prompt);const auto count=length==0?0:(length-1)/block;
        require(hit==std::vector<BlockId>(ids.begin(),ids.begin()+count),"lookup did not reserve the last prompt token");
    }
    require(find(cache,extended)==ids,"longer prompt did not match entire cached chain");
    auto changed_last=std::vector<TokenId>(a.begin(),a.begin()+9);changed_last.back()=999;
    require(find(cache,changed_last)==std::vector<BlockId>(ids.begin(),ids.begin()+2),"changing uncached final token changed prefix match");
    auto common=extended;common[9]=999;
    require(find(cache,common)==std::vector<BlockId>(ids.begin(),ids.begin()+2),"longest common whole-block prefix was not selected");
    auto historical=extended;historical[0]=999;
    require(find(cache,historical).empty(),"equal suffix under a different history was reused");
    require(find(other,extended).empty(),"separate model namespace inherited another Group's prefix index");
    const auto before=cache.cached_blocks();
    expect_error<std::invalid_argument>([&]{(void)cache.layer(1).find_cached_blocks(extended,8);},"mismatched lookup block size");
    expect_error<std::invalid_argument>([&]{(void)find(cache,std::vector<TokenId>{-1,1,2,3,4});},"negative lookup token");
    expect_error<std::length_error>([&]{(void)find(cache,tokens(17));},"over-context lookup");
    require(cache.cached_blocks()==before&&stable==&cache.layer(0),"lookup changed ownership or invalidated a layer view");
    expect_error<std::out_of_range>([&]{(void)cache.layer(2);},"prefix layer index");
    cache.release_sequence(1);require(cache.free_blocks()==5,"donor release freed index-owned blocks");
    cache.evict_prefixes(0);require(cache.cached_blocks()==0&&cache.free_blocks()==8,"cold lookup fixture leaked indexed references");
    std::cout<<"Exact full-history lookup, last-token cap, model namespace and stable views passed\n";
}

void shared_binding_and_eviction(){
    constexpr std::size_t layers=28,pool=10;
    Cache cache(layers,heads,dim,5,16,pool,6,"model-shared",DType::F32,block);
    const auto a=tokens(8);auto query=a;query.push_back(42);
    cache.prepare_sequence(1,12);append_all(cache,layers,1,0,8,1);cache.publish_prefix(1,a,8);
    const auto source=cache.block_ids(1);cache.release_sequence(1);
    require(cache.cached_blocks()==2&&cache.free_blocks()==pool-2,"published donor did not survive release");
    const auto hit=find(cache,query);require(hit==source,"cached donor chain changed after release");
    expect_error<std::logic_error>([&]{cache.layer(27).release_blocks(hit);},"caller release stole index references");
    cache.prepare_sequence(4,3);cache.layer(0).retain_blocks(hit);
    const std::array<BlockId,2> invalid_caller_release{hit.front(),999};
    expect_error<std::out_of_range>([&]{cache.layer(3).release_blocks(invalid_caller_release);},"partially invalid caller release accepted");
    expect_error<std::length_error>([&]{cache.bind_prefix(4,hit);},"oversize bind accepted");
    cache.layer(9).release_blocks(hit);cache.release_sequence(4);
    require(cache.free_blocks()==pool-2,"failed bind consumed or leaked caller references");
    cache.prepare_sequence(2,12);cache.layer(5).retain_blocks(hit);cache.bind_prefix(2,hit);
    expect_error<std::logic_error>([&]{cache.layer(0).release_blocks(hit);},"successful bind retained caller ownership");
    check_contents(cache,layers,2,8,8,1,1);
    append_all(cache,layers,2,8,4,2);check_contents(cache,layers,2,12,8,1,2);
    auto full=a;const auto tail=tokens(4,101);full.insert(full.end(),tail.begin(),tail.end());
    auto conflict=full;conflict[3]=999;
    expect_error<std::invalid_argument>([&]{cache.publish_prefix(2,conflict,12);},"bound token conflict accepted");
    require(cache.cached_blocks()==2,"conflicting publication changed index");
    cache.publish_prefix(2,full,12);
    require(cache.cached_blocks()==5,"indexed block count must count whole-entry references");

    // Retention survives eviction; wrapper binding still requires a current indexed chain.
    cache.prepare_sequence(3,12);cache.layer(1).retain_blocks(hit);cache.evict_prefixes(0);
    require(cache.cached_blocks()==0&&find(cache,query).empty()&&cache.free_blocks()==pool-3,
            "eviction freed active/caller-owned blocks or retained an entry");
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(3,hit);},"unindexed retained chain was bound");
    cache.layer(2).release_blocks(hit);check_contents(cache,layers,2,12,8,1,2);
    cache.release_sequence(2);cache.release_sequence(3);
    require(cache.free_blocks()==pool,"evicted active prefix/tail did not fully recover after release");
    std::cout<<"Published donor retention, caller/index reference separation, bind tails and active eviction passed\n";
}

void publish_validation_and_duplicates(){
    Cache cache(2,heads,dim,3,12,8,4,"model-publish",DType::F32,block);
    const auto a=tokens(8);cache.prepare_sequence(1,12);
    std::array<float,8> input{};const std::int64_t wrong_shape[]{2,1,4},good_shape[]{2,heads,dim};
    const Tensor wrong{input.data(),DType::F32,wrong_shape,{}},good{input.data(),DType::F32,good_shape,{}};
    expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,0,wrong,good);},"wrapper append shape mismatch");
    require(cache.block_ids(1).empty()&&cache.free_blocks()==8,"invalid wrapper append changed physical mapping");
    append_layer(cache,0,1,0,8,3);
    append_layer(cache,1,1,0,4,3);const auto free=cache.free_blocks();
    expect_error<std::invalid_argument>([&]{cache.publish_prefix(1,a,8);},"unfinished Group layer published");
    expect_error<std::invalid_argument>([&]{cache.publish_prefix(1,a,-1);},"negative completed length");
    expect_error<std::invalid_argument>([&]{cache.publish_prefix(1,a,9);},"completed above token history");
    expect_error<std::out_of_range>([&]{cache.publish_prefix(99,a,4);},"unknown publication sequence");
    require(cache.cached_blocks()==0&&cache.free_blocks()==free,"invalid publication changed pool/index");
    append_layer(cache,1,1,4,4,3);
    expect_error<std::invalid_argument>([&]{cache.publish_prefix(1,tokens(9),9);},"completed above layer write cursor");
    expect_error<std::length_error>([&]{cache.publish_prefix(1,tokens(13),8);},"publication token context exceeds max");
    auto negative=a;negative[5]=-1;
    expect_error<std::invalid_argument>([&]{cache.publish_prefix(1,negative,8);},"negative publication token");
    cache.publish_prefix(1,{},0);require(cache.cached_blocks()==0,"zero completed length cached a block");
    cache.publish_prefix(1,a,8);const auto original=cache.block_ids(1);
    cache.publish_prefix(1,a,8);require(cache.cached_blocks()==2,"duplicate publication grew indexed references");
    auto conflict=a;conflict[0]=99;
    expect_error<std::invalid_argument>([&]{cache.publish_prefix(1,conflict,8);},"published history conflict accepted");
    cache.release_sequence(1);require(cache.free_blocks()==6,"duplicate publication leaked references");
    cache.prepare_sequence(1,8);append_all(cache,2,1,0,8,3);
    auto query=a;query.push_back(77);cache.publish_prefix(1,a,8);
    require(cache.cached_blocks()==2&&find(cache,query)==original,"independent duplicate replaced original coherent chain");
    cache.release_sequence(1);require(cache.free_blocks()==6,"independent duplicate retained recomputed physical pages");
    cache.evict_prefixes(0);require(cache.free_blocks()==8,"duplicate key references leaked on final eviction");

    Cache clipped(2,heads,dim,1,16,5,1,"model-clipped",DType::F32,block);
    const auto longer=tokens(12);clipped.prepare_sequence(8,12);append_all(clipped,2,8,0,12,8);
    clipped.publish_prefix(8,longer,12);auto long_query=longer;long_query.push_back(55);
    require(clipped.cached_blocks()==1&&find(clipped,long_query).size()==1,"publication was not clipped to cache block budget");
    clipped.release_sequence(8);require(clipped.free_blocks()==4,"clipped publication retained uncached tail pages");
    clipped.evict_prefixes(0);require(clipped.free_blocks()==5,"clipped cache leaked a page");
    std::cout<<"Publication completion/token validation, coherent duplicate refresh and budget clipping passed\n";
}

void overlapping_entries_and_explicit_pressure(){
    Cache cache(2,heads,dim,3,16,12,6,"model-longest",DType::F32,block);
    const auto a=tokens(12);auto b=std::vector<TokenId>(a.begin(),a.begin()+8);b[4]=99;
    cache.prepare_sequence(1,12);append_all(cache,2,1,0,12,1);cache.publish_prefix(1,a,12);
    const auto a_blocks=cache.block_ids(1);cache.release_sequence(1);
    cache.prepare_sequence(2,8);append_all(cache,2,2,0,8,2);cache.publish_prefix(2,b,8);cache.release_sequence(2);
    auto query=a;query.push_back(55);
    require(find(cache,query)==a_blocks,"more recent short overlap shadowed the longest complete token history");
    cache.evict_prefixes(0);require(cache.free_blocks()==12,"overlapping entry references leaked");

    Cache partial(2,heads,dim,1,12,4,2,"model-partial",DType::F32,block);
    const auto six=tokens(6);partial.prepare_sequence(3,8);append_all(partial,2,3,0,6,3);
    partial.publish_prefix(3,six,3);require(partial.cached_blocks()==0,"sub-block completion was indexed");
    partial.publish_prefix(3,six,6);auto longer=six;longer.push_back(7);
    require(partial.cached_blocks()==1&&find(partial,longer).size()==1,"partial tail publication did not round down to a whole block");
    partial.release_sequence(3);require(partial.free_blocks()==3,"unindexed partial tail survived donor release");
    partial.evict_prefixes(0);require(partial.free_blocks()==4,"partial publication leaked a retained block");

    Cache tight(2,heads,dim,2,12,2,2,"model-pressure",DType::F32,block);
    const auto full=tokens(8);tight.prepare_sequence(4,8);append_all(tight,2,4,0,8,4);
    tight.publish_prefix(4,full,8);tight.release_sequence(4);tight.prepare_sequence(5,4);
    expect_error<std::length_error>([&]{append_layer(tight,0,5,0,4,5);},"append silently evicted cached pages");
    auto hit_query=full;hit_query.push_back(77);
    require(tight.cached_blocks()==2&&tight.free_blocks()==0&&tight.block_ids(5).empty()&&find(tight,hit_query).size()==2,
            "pool exhaustion changed the prefix index or recipient mapping");
    tight.evict_prefixes(0);append_all(tight,2,5,0,4,5);check_contents(tight,2,5,4,4,5,5);
    tight.release_sequence(5);require(tight.free_blocks()==2,"explicit eviction and exact-position retry leaked pages");
    std::cout<<"Longest overlapping entry, whole-block publication and explicit pool-pressure eviction passed\n";
}

void whole_entry_lru(){
    Cache cache(2,heads,dim,3,12,8,3,"model-lru",DType::F32,block);
    const auto a=tokens(8,1),b=tokens(4,21),c=tokens(4,41);
    const auto publish=[&](SeqId id,const std::vector<TokenId>& ids){
        cache.prepare_sequence(id,static_cast<Pos>(ids.size()));append_all(cache,2,id,0,ids.size(),static_cast<std::size_t>(id));
        cache.publish_prefix(id,ids,static_cast<Pos>(ids.size()));cache.release_sequence(id);
    };
    auto qa=a;qa.push_back(99);auto qb=b;qb.push_back(99);auto qc=c;qc.push_back(99);
    publish(1,a);publish(2,b);require(cache.cached_blocks()==3,"LRU fixture did not fill reference budget");
    require(find(cache,qa).size()==2,"touching older A did not hit"); // A becomes MRU.
    publish(3,c);
    require(cache.cached_blocks()==3&&find(cache,qb).empty(),"publication did not evict LRU B under cache budget");
    require(find(cache,qa).size()==2&&find(cache,qc).size()==1,"LRU eviction removed a touched or newly published entry");
    cache.evict_prefixes(2); // A is older than C; dropping its whole 2-block entry leaves only C.
    require(cache.cached_blocks()==1&&find(cache,qa).empty()&&find(cache,qc).size()==1,
            "controlled eviction split an entry or ignored LRU order");
    cache.evict_prefixes(100);require(cache.cached_blocks()==1,"larger eviction target added or removed entries");
    cache.evict_prefixes(0);require(cache.cached_blocks()==0&&cache.free_blocks()==8,"LRU fixture failed to reclaim its physical pool");
    std::cout<<"Lookup MRU touch, bounded publication and whole-entry LRU eviction passed\n";
}
}

int main(){
    try{
        constructors_and_exact_lookup();shared_binding_and_eviction();
        publish_validation_and_duplicates();overlapping_entries_and_explicit_pressure();whole_entry_lru();
        std::cout<<"CPU paged prefix index tests passed\n";
    }catch(const std::exception& error){std::cerr<<"CPU paged prefix index test failed: "<<error.what()<<'\n';return 1;}
}
