#include "kv_cache_paged.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace leaf;

void require(bool condition,const std::string& message){
    if(!condition)throw std::runtime_error(message);
}
template<class Error,class F>
void expect_error(F&& action,const std::string& message){
    try{std::forward<F>(action)();}
    catch(const Error&){return;}
    catch(const std::exception& error){throw std::runtime_error(message+": wrong exception: "+error.what());}
    throw std::runtime_error(message+": accepted invalid operation");
}
float value(std::size_t history,std::size_t layer,std::size_t kv,
            std::size_t position,std::size_t head,std::size_t element){
    return static_cast<float>(history*100000+layer*2000+kv*1000+position*20+head*4+element);
}
void append_layer(KVCachePaged& cache,std::size_t layer,SeqId id,std::size_t position,
                  std::size_t count,std::size_t history){
    constexpr std::size_t heads=2,dim=2;
    std::vector<float> k(count*heads*dim),v(k.size());
    for(std::size_t token=0;token<count;++token)for(std::size_t head=0;head<heads;++head)
        for(std::size_t element=0;element<dim;++element){
            const auto index=(token*heads+head)*dim+element;
            k[index]=value(history,layer,0,position+token,head,element);
            v[index]=value(history,layer,1,position+token,head,element);
        }
    const std::int64_t shape[]{static_cast<std::int64_t>(count),heads,dim};
    const Tensor kt{k.data(),DType::F32,shape,{}},vt{v.data(),DType::F32,shape,{}};
    cache.layer(layer).append(id,static_cast<Pos>(position),kt,vt);
}
void append_all(KVCachePaged& cache,SeqId id,std::size_t position,std::size_t count,std::size_t history){
    for(std::size_t layer=0;layer<28;++layer)append_layer(cache,layer,id,position,count,history);
}
void append_all_small(KVCachePaged& cache,SeqId id,std::size_t position,std::size_t count,std::size_t history){
    for(std::size_t layer=0;layer<2;++layer)append_layer(cache,layer,id,position,count,history);
}
void check_range(const KVCachePaged& cache,SeqId id,std::size_t first,std::size_t count,
                 std::size_t history,std::size_t layer_count){
    constexpr std::size_t heads=2,dim=2;
    const auto visible=first+count;
    std::vector<float> k(visible*heads*dim),v(k.size());
    const std::int64_t shape[]{static_cast<std::int64_t>(visible),heads,dim};
    for(std::size_t layer=0;layer<layer_count;++layer){
        Tensor kt{k.data(),DType::F32,shape,{}},vt{v.data(),DType::F32,shape,{}};
        cache.layer(layer).gather(id,static_cast<Pos>(visible),kt,vt);
        for(std::size_t token=0;token<count;++token)for(std::size_t head=0;head<heads;++head)
            for(std::size_t element=0;element<dim;++element){
                const auto index=((first+token)*heads+head)*dim+element;
                require(k[index]==value(history,layer,0,first+token,head,element)&&
                        v[index]==value(history,layer,1,first+token,head,element),
                        "prefix K/V mismatch: seq="+std::to_string(id)+" layer="+std::to_string(layer)+
                        " token="+std::to_string(first+token));
            }
    }
}
void check_prefix_and_tail(const KVCachePaged& cache,SeqId id,std::size_t history,
                           std::size_t tail_history,std::size_t layer_count){
    check_range(cache,id,0,8,history,layer_count);
    check_range(cache,id,8,4,tail_history,layer_count);
}

void group_reference_lifecycle_and_fanout(){
    constexpr std::size_t layers=28,heads=2,dim=2,block=4;
    KVCachePaged cache(layers,heads,dim,8,12,12,DType::F32,block);
    cache.prepare_sequence(1,12);
    for(std::size_t layer=0;layer+1<layers;++layer)append_layer(cache,layer,1,0,8,1);
    const std::array<BlockId,2> source_blocks{0,1};
    const auto before=cache.free_blocks();
    expect_error<std::logic_error>([&]{cache.layer(0).retain_blocks(source_blocks);},
                                   "partially complete Group block was retained");
    require(cache.free_blocks()==before,"failed retain changed the pool");
    append_layer(cache,layers-1,1,0,8,1);

    // Retention through any one layer view is one Group-level reference.
    cache.layer(layers-1).retain_blocks(source_blocks);
    const std::array<BlockId,2> duplicate{source_blocks[0],source_blocks[0]};
    expect_error<std::invalid_argument>([&]{cache.layer(0).retain_blocks(duplicate);},
                                        "duplicate retain list was accepted");
    const std::array<BlockId,2> invalid_release{source_blocks[0],999};
    expect_error<std::out_of_range>([&]{cache.layer(1).release_blocks(invalid_release);},
                                    "partially invalid external release list was accepted");
    cache.layer(0).release_blocks(source_blocks);
    expect_error<std::logic_error>([&]{cache.layer(1).release_blocks(source_blocks);},
                                   "external release stole a sequence-owned reference");
    check_range(cache,1,0,8,1,layers);

    cache.layer(5).retain_blocks(source_blocks);
    cache.layer(9).retain_blocks(source_blocks);
    const auto free_before_bind=cache.free_blocks();
    cache.prepare_sequence(2,12);cache.prepare_sequence(3,12);
    cache.bind_prefix(2,source_blocks);
    cache.bind_prefix(3,source_blocks);
    require(cache.block_ids(2)==std::vector<BlockId>{0,1}&&
            cache.block_ids(3)==std::vector<BlockId>{0,1}&&cache.free_blocks()==free_before_bind,
            "multiple bind recipients changed prefix mapping or pool accounting");
    expect_error<std::logic_error>([&]{cache.layer(0).release_blocks(source_blocks);},
                                   "bind failed to consume exactly one external reference");
    // A bound prefix is immutable; writes must continue at its end.
    const std::array<float,8> tail_k{1,2,3,4,5,6,7,8},tail_v{9,10,11,12,13,14,15,16};
    const std::int64_t tail_shape[]{2,2,2};
    const Tensor tk{const_cast<float*>(tail_k.data()),DType::F32,tail_shape,{}};
    const Tensor tv{const_cast<float*>(tail_v.data()),DType::F32,tail_shape,{}};
    expect_error<std::invalid_argument>([&]{cache.layer(0).append(2,4,tk,tv);},
                                        "bound prefix allowed an overwrite");

    cache.release_sequence(1); // External retention/bound owners keep both pages alive.
    require(cache.free_blocks()==free_before_bind,"source release freed referenced prefix pages");
    check_range(cache,2,0,8,1,layers);check_range(cache,3,0,8,1,layers);
    append_all(cache,2,8,4,2);append_all(cache,3,8,4,3);
    const auto ids2=cache.block_ids(2),ids3=cache.block_ids(3);
    require(ids2.size()==3&&ids3.size()==3&&ids2[0]==0&&ids2[1]==1&&
            ids3[0]==0&&ids3[1]==1&&ids2[2]!=ids3[2],
            "recipient tails are not independent after prefix sharing");
    check_prefix_and_tail(cache,2,1,2,layers);check_prefix_and_tail(cache,3,1,3,layers);

    cache.release_sequence(2);
    require(cache.block_ids(3)==std::vector<BlockId>({0,1,ids3[2]}),
            "one recipient release invalidated another shared owner");
    check_prefix_and_tail(cache,3,1,3,layers);
    cache.release_sequence(3);
    require(cache.free_blocks()==12,"shared-prefix fan-out did not release all physical blocks");
    std::cout<<"Group-level retain, external release and multi-recipient prefix ownership passed\n";
}

void bind_validation_and_atomic_transfer(){
    constexpr std::size_t layers=2,block=4;
    KVCachePaged cache(layers,2,2,10,12,16,DType::F32,block);
    for(const auto id:{10ULL,11ULL})cache.prepare_sequence(id,8);
    append_all_small(cache,10,0,8,10);append_all_small(cache,11,0,8,11);
    const auto a=cache.block_ids(10),b=cache.block_ids(11);
    require(a==std::vector<BlockId>{0,1}&&b==std::vector<BlockId>{2,3},
            "history-validation fixture did not allocate independent chains");
    cache.layer(0).retain_blocks(a);cache.layer(1).retain_blocks(b);

    cache.prepare_sequence(20,8);cache.prepare_sequence(21,8);cache.prepare_sequence(22,8);
    cache.prepare_sequence(23,3);cache.prepare_sequence(24,8);
    append_all_small(cache,24,0,4,24); // Prepared-but-nonempty bind target.
    const std::array<BlockId,1> suffix{a[1]};
    const std::array<BlockId,2> reordered{a[1],a[0]};
    const std::array<BlockId,2> mixed_history{a[0],b[1]};
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(20,suffix);},"suffix-only prefix accepted");
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(20,reordered);},"reordered prefix accepted");
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(20,mixed_history);},"mixed parent histories accepted");
    expect_error<std::length_error>([&]{cache.bind_prefix(23,a);},"prefix larger than recipient capacity accepted");
    expect_error<std::logic_error>([&]{cache.bind_prefix(24,std::span<const BlockId>(a).first(1));},
                                   "nonempty prepared recipient accepted a prefix");
    require(cache.block_ids(20).empty()&&cache.block_ids(21).empty()&&cache.block_ids(22).empty()&&
            cache.block_ids(23).empty()&&cache.block_ids(24)==std::vector<BlockId>{4},
            "failed prefix binding modified recipient mappings");
    check_range(cache,10,0,8,10,layers);check_range(cache,11,0,8,11,layers);

    // Failed binds did not steal references; the same valid prefix can still bind.
    cache.bind_prefix(20,a);
    cache.release_sequence(10); // Bound block 0/1 remain owned by recipient 20.
    check_range(cache,20,0,8,10,layers);
    expect_error<std::logic_error>([&]{cache.layer(0).release_blocks(a);},
                                   "successful bind left transferable external refs");
    cache.layer(0).release_blocks(b);
    cache.release_sequence(11);
    require(cache.free_blocks()==13,"failed binds or remaining owners leaked/early-freed blocks");

    // Empty lists are harmless and binding an empty prefix leaves a normal empty sequence.
    cache.prepare_sequence(25,8);
    const auto empty=std::span<const BlockId>{};
    cache.layer(0).retain_blocks(empty);cache.layer(1).release_blocks(empty);cache.bind_prefix(25,empty);
    require(cache.block_ids(25).empty()&&cache.free_blocks()==13,"empty prefix changed pool state");
    append_all_small(cache,25,0,4,25);check_range(cache,25,0,4,25,layers);

    cache.release_sequence(20);cache.release_sequence(24);cache.release_sequence(25);
    require(cache.free_blocks()==16,"bind validation fixture failed to reclaim every block");
    std::cout<<"Prefix order/history/capacity/target validation is atomic; empty bind is harmless\n";
}

void whole_blocks_and_donor_tail(){
    KVCachePaged cache(2,2,2,4,16,5,DType::F32,4);
    cache.prepare_sequence(40,16);cache.prepare_sequence(41,8);cache.prepare_sequence(42,8);
    append_all_small(cache,40,0,6,40);
    const auto initial=cache.block_ids(40);
    const auto root=std::span<const BlockId>(initial).first(1);
    expect_error<std::logic_error>([&]{cache.layer(0).retain_blocks(initial);},"partially filled tail was retained");
    expect_error<std::logic_error>([&]{cache.layer(1).release_blocks(root);},"failed retain list partially retained first block");
    const std::array<BlockId,2> invalid{initial[0],999};
    expect_error<std::out_of_range>([&]{cache.layer(0).retain_blocks(invalid);},"out-of-pool retain list accepted");
    expect_error<std::logic_error>([&]{cache.bind_prefix(41,root);},"binding unretained owner reference accepted");
    cache.layer(1).retain_blocks(root);
    // Sharing the first complete block cannot freeze another, still exclusive tail.
    append_all_small(cache,40,6,2,40);
    append_all_small(cache,40,8,4,40);
    check_range(cache,40,0,12,40,2);
    KVCacheGroup& group=cache;
    group.bind_prefix(41,root);
    check_range(cache,41,0,4,40,2);
    const auto all=cache.block_ids(40);
    cache.layer(0).retain_blocks(all);
    group.bind_prefix(42,std::span<const BlockId>(all).first(2));
    cache.release_sequence(40);
    require(cache.free_blocks()==2,"externally retained block or bound owners recycled early");
    cache.layer(1).release_blocks(std::span<const BlockId>(all).last(1));
    require(cache.free_blocks()==3,"last external-only reference failed to reclaim a block");
    check_range(cache,42,0,8,40,2);
    cache.release_sequence(41);cache.release_sequence(42);
    require(cache.free_blocks()==5,"donor tail scenario leaked references");
    KVCacheContiguous contiguous(1,1,1,1,4,DType::F32,4);
    contiguous.prepare_sequence(1,4);
    KVCacheGroup& unsupported=contiguous;
    expect_error<std::logic_error>([&]{unsupported.bind_prefix(1,{});},"Contiguous silently accepted prefix binding");
    std::cout<<"Incomplete tails rejected atomically; donor append and external-only lifetime passed\n";
}

void recycled_id_aba_history(){
    KVCachePaged cache(2,2,2,4,8,2,DType::F32,4);
    cache.prepare_sequence(30,8);append_all_small(cache,30,0,8,30); // block IDs 0 -> 1.
    const auto ancestor=cache.block_ids(30);
    const std::array<BlockId,1> retained_child{ancestor[1]};
    cache.layer(0).retain_blocks(retained_child);
    cache.release_sequence(30); // Ancestor page 0 is freed; descendant 1 remains externally retained.
    require(cache.free_blocks()==1,"retained descendant did not keep its page live");

    cache.prepare_sequence(31,4);append_all_small(cache,31,0,4,31);
    const auto new_root=cache.block_ids(31);
    require(new_root==std::vector<BlockId>{ancestor[0]},"fixture did not recycle the ancestor's numeric block ID");
    cache.layer(0).retain_blocks(new_root);
    cache.prepare_sequence(32,8);
    const std::array<BlockId,2> aba_chain{new_root[0],ancestor[1]};
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(32,aba_chain);},
                                        "recycled physical ID forged the old parent identity chain");
    require(cache.block_ids(32).empty(),"ABA-rejected bind modified target mapping");
    // Failed ABA validation leaves both external references with their original callers.
    cache.bind_prefix(32,new_root);
    check_range(cache,32,0,4,31,2);
    cache.release_sequence(31);
    check_range(cache,32,0,4,31,2);
    cache.layer(0).release_blocks(retained_child);
    require(cache.free_blocks()==1,"old retained child was not recycled after external release");
    cache.release_sequence(32);
    require(cache.free_blocks()==2,"ABA fixture failed to return all physical blocks");
    std::cout<<"Prefix binding rejects ABA after physical block ID reuse\n";
}

} // namespace

int main(){
    try{
        group_reference_lifecycle_and_fanout();
        bind_validation_and_atomic_transfer();
        whole_blocks_and_donor_tail();
        recycled_id_aba_history();
        std::cout<<"CPU paged prefix bind/reference tests passed\n";
    }catch(const std::exception& error){
        std::cerr<<"CPU paged prefix bind/reference test failed: "<<error.what()<<'\n';
        return 1;
    }
}
