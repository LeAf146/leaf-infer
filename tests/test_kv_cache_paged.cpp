#include "kv_cache_paged.h"
#include "ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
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

// Values identify logical layer/K-or-V/position/head/element, independently of
// physical blocks or the implementation's pool-storage offset calculation.
template<class T>
T tagged(std::size_t layer,std::size_t kv,std::size_t position,
         std::size_t head,std::size_t element,std::size_t sequence){
    if constexpr(std::is_same_v<T,float>){
        return static_cast<float>(sequence*1000000+layer*20000+kv*10000+position*100+head*10+element);
    }else{
        static_assert(std::is_same_v<T,std::uint16_t>);
        return static_cast<std::uint16_t>((sequence?0xA55AU:0x5AA5U)^
            (layer*2048+kv*1024+position*12+head*6+element));
    }
}
template<class T>
void append_tagged(KVCachePaged& cache,std::size_t layer,SeqId id,Pos position,
                   std::size_t length,std::size_t heads,std::size_t dim,DType dtype,std::size_t sequence){
    std::vector<T> k(length*heads*dim),v(k.size());
    for(std::size_t t=0;t<length;++t)for(std::size_t h=0;h<heads;++h)for(std::size_t d=0;d<dim;++d){
        const auto index=(t*heads+h)*dim+d;
        k[index]=tagged<T>(layer,0,static_cast<std::size_t>(position)+t,h,d,sequence);
        v[index]=tagged<T>(layer,1,static_cast<std::size_t>(position)+t,h,d,sequence);
    }
    const std::int64_t shape[]{static_cast<std::int64_t>(length),static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    const Tensor kt{k.data(),dtype,shape,{}},vt{v.data(),dtype,shape,{}};
    cache.layer(layer).append(id,position,kt,vt);
}
template<class T>
void check_tagged(const KVCachePaged& cache,std::size_t layer,SeqId id,std::size_t length,
                  std::size_t heads,std::size_t dim,DType dtype,std::size_t sequence){
    std::vector<T> k(length*heads*dim),v(k.size());
    const std::int64_t shape[]{static_cast<std::int64_t>(length),static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    Tensor kt{k.data(),dtype,shape,{}},vt{v.data(),dtype,shape,{}};
    cache.layer(layer).gather(id,static_cast<Pos>(length),kt,vt);
    for(std::size_t t=0;t<length;++t)for(std::size_t h=0;h<heads;++h)for(std::size_t d=0;d<dim;++d){
        const auto index=(t*heads+h)*dim+d;
        if(k[index]!=tagged<T>(layer,0,t,h,d,sequence)||v[index]!=tagged<T>(layer,1,t,h,d,sequence))
            throw std::runtime_error("logical KV mismatch: sequence="+std::to_string(id)+" layer="+
                std::to_string(layer)+" token="+std::to_string(t)+" head="+std::to_string(h)+" dim="+std::to_string(d));
    }
}

void constructors_and_metadata(){
    const auto invalid=[](std::size_t layers,std::size_t heads,std::size_t dim,std::size_t slots,
                          std::size_t tokens,std::size_t pool,DType dtype,std::size_t block){
        expect_error<std::invalid_argument>([&]{KVCachePaged cache(layers,heads,dim,slots,tokens,pool,dtype,block);},
                                           "invalid paged constructor");
    };
    invalid(0,1,1,1,1,1,DType::F32,16);
    invalid(1,0,1,1,1,1,DType::F32,16);
    invalid(1,1,0,1,1,1,DType::F32,16);
    invalid(1,1,1,0,1,1,DType::F32,16);
    invalid(1,1,1,1,0,1,DType::F32,16);
    invalid(1,1,1,1,1,0,DType::F32,16);
    invalid(1,1,1,1,1,1,DType::F32,0);
    invalid(1,1,1,1,1,1,DType::I32,16);
    invalid(1,1,1,1,1,1,static_cast<DType>(255),16);
    const auto maximum=std::numeric_limits<std::size_t>::max();
    expect_error<std::overflow_error>([&]{KVCachePaged cache(maximum,1,1,1,1,2,DType::F32,1);},
                                      "pool/layers product overflow");
    expect_error<std::overflow_error>([&]{KVCachePaged cache(1,1,1,1,1,maximum,DType::F32,1);},
                                      "pool byte product overflow");
    if constexpr(sizeof(std::size_t)>=sizeof(Pos)){
        const auto maximum_pos=static_cast<std::size_t>(std::numeric_limits<Pos>::max());
        expect_error<std::overflow_error>([&]{KVCachePaged cache(1,maximum_pos,2,1,1,1,DType::F32,1);},
                                          "token byte product overflow");
        invalid(1,maximum,1,1,1,1,DType::F32,16);
        invalid(1,1,maximum,1,1,1,DType::F32,16);
        invalid(1,1,1,1,maximum,1,DType::F32,16);
        invalid(1,1,1,1,1,1,DType::F32,maximum);
    }

    KVCachePaged cache(2,1,1,2,33,1); // Default dtype BF16 and block size 16.
    KVCache* stable=&cache.layer(0);
    const KVCachePaged& view=cache;
    require(view.layer(0).block_size()==16,"default paged block size differs");
    cache.prepare_sequence(7,33);
    cache.prepare_sequence(8,33); // Logical capacity is deliberately larger than the physical pool.
    require(cache.free_blocks()==1&&cache.block_ids(7).empty()&&cache.block_ids(8).empty(),
            "prepare_sequence allocated physical blocks");
    require(cache.layer(0).num_blocks(7)==0&&view.layer(1).num_blocks(8)==0,"new sequence has blocks");
    expect_error<std::invalid_argument>([&]{cache.prepare_sequence(7,1);},"duplicate sequence prepare");
    expect_error<std::length_error>([&]{cache.prepare_sequence(9,1);},"sequence slot exhaustion");
    expect_error<std::length_error>([&]{cache.prepare_sequence(9,0);},"zero logical capacity");
    expect_error<std::length_error>([&]{cache.prepare_sequence(9,-1);},"negative logical capacity");
    expect_error<std::length_error>([&]{cache.prepare_sequence(9,34);},"over-limit logical capacity");
    expect_error<std::out_of_range>([&]{(void)cache.layer(2);},"nonconst layer index");
    expect_error<std::out_of_range>([&]{(void)view.layer(2);},"const layer index");
    expect_error<std::out_of_range>([&]{(void)cache.block_ids(99);},"unknown block diagnostic");
    expect_error<std::out_of_range>([&]{(void)cache.layer(0).num_blocks(99);},"unknown block count");
    expect_error<std::out_of_range>([&]{cache.release_sequence(99);},"unknown sequence release");
    const std::array<BlockId,1> block{0};
    expect_error<std::logic_error>([&]{cache.layer(0).retain_blocks(block);},"retain free block");
    expect_error<std::logic_error>([&]{cache.layer(0).release_blocks(block);},"release free block");
    require(cache.free_blocks()==1,"metadata errors changed physical free count");
    cache.release_sequence(7);
    cache.prepare_sequence(9,1);
    require(stable==&cache.layer(0)&&cache.free_blocks()==1,"metadata reuse invalidated layer view or consumed pool");
    cache.release_sequence(8);cache.release_sequence(9);
    std::cout<<"paged constructor validation, metadata-only reservation and sequence slots passed\n";
}

template<class T>
void noncontiguous_layers(DType dtype,const char* name){
    constexpr std::size_t layers=28,heads=2,dim=3;
    KVCachePaged cache(layers,heads,dim,2,33,5,dtype,16);
    cache.prepare_sequence(1,33);cache.prepare_sequence(2,17);
    require(cache.free_blocks()==5,"logical prepare consumed paged pool");
    append_tagged<T>(cache,0,1,0,15,heads,dim,dtype,0); // A -> physical block 0.
    require(cache.block_ids(1)==std::vector<BlockId>{0},"first physical block was not block 0");
    check_tagged<T>(cache,0,1,15,heads,dim,dtype,0);
    append_tagged<T>(cache,0,2,0,16,heads,dim,dtype,1); // B -> physical block 1.
    require(cache.block_ids(2)==std::vector<BlockId>{1},"interleaved sequence did not acquire block 1");
    append_tagged<T>(cache,0,1,15,1,heads,dim,dtype,0);
    require(cache.block_ids(1)==std::vector<BlockId>{0},"token 16 incorrectly allocated another block");
    check_tagged<T>(cache,0,1,16,heads,dim,dtype,0);
    append_tagged<T>(cache,0,1,16,1,heads,dim,dtype,0); // A -> physical block 2.
    require(cache.block_ids(1)==std::vector<BlockId>{0,2},"logical A blocks did not become non-contiguous {0,2}");
    check_tagged<T>(cache,0,1,17,heads,dim,dtype,0);
    append_tagged<T>(cache,0,1,17,16,heads,dim,dtype,0); // Crosses the 32-token boundary.
    require(cache.block_ids(1)==std::vector<BlockId>{0,2,3},"cross-block append mapping mismatch");
    append_tagged<T>(cache,0,2,16,1,heads,dim,dtype,1);
    require(cache.free_blocks()==0&&cache.block_ids(2)==std::vector<BlockId>{1,4},"interleaved pool allocation mismatch");
    auto diagnostic=cache.block_ids(1);diagnostic[0]=99;
    require(cache.block_ids(1).front()==0,"block_ids did not return an independent snapshot");
    for(std::size_t layer=0;layer<layers;++layer)
        require(cache.layer(layer).num_blocks(1)==3,"physical block map is not shared across all layers");
    // Layer 0 populated the shared mapping, but no other layer may read it yet.
    const std::int64_t one_shape[]{1,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    std::array<T,heads*dim> out_k{},out_v{};
    Tensor kt{out_k.data(),dtype,one_shape,{}},vt{out_v.data(),dtype,one_shape,{}};
    expect_error<std::invalid_argument>([&]{cache.layer(1).gather(1,1,kt,vt);},"unwritten layer inherited another layer cursor");
    for(std::size_t layer=1;layer<layers;++layer){
        const auto split=layer%2?15U:17U;
        append_tagged<T>(cache,layer,1,0,split,heads,dim,dtype,0);
        append_tagged<T>(cache,layer,1,split,33-split,heads,dim,dtype,0);
        append_tagged<T>(cache,layer,2,0,17,heads,dim,dtype,1);
    }
    require(cache.free_blocks()==0&&cache.block_ids(1)==std::vector<BlockId>{0,2,3},
            "other layers allocated duplicate physical blocks");
    for(std::size_t layer=0;layer<layers;++layer){
        for(const auto prefix:{15U,16U,17U,33U})check_tagged<T>(cache,layer,1,prefix,heads,dim,dtype,0);
        check_tagged<T>(cache,layer,2,17,heads,dim,dtype,1);
    }
    cache.release_sequence(1);
    require(cache.free_blocks()==3,"release did not return all Group blocks exactly once");
    cache.release_sequence(2);
    require(cache.free_blocks()==5,"interleaved sequence release leaked physical blocks");
    std::cout<<"paged "<<name<<": 28-layer K/V isolation, 15/16/17/33 boundaries and non-contiguous mapping passed\n";
}

void validation_and_no_change(){
    KVCachePaged cache(2,2,3,1,17,2,DType::F32,16);
    cache.prepare_sequence(1,17);
    append_tagged<float>(cache,0,1,0,15,2,3,DType::F32,0);
    const auto mapping=cache.block_ids(1);
    const auto free=cache.free_blocks();
    const auto unchanged=[&]{
        require(cache.block_ids(1)==mapping&&cache.free_blocks()==free,"rejected append changed mapping/free pool");
        check_tagged<float>(cache,0,1,15,2,3,DType::F32,0);
    };
    const std::int64_t two[]{2,2,3},zero[]{0,2,3},negative[]{-1,2,3},rank_two[]{2,6};
    const std::int64_t wrong_heads[]{2,1,3},wrong_dim[]{2,2,4},too_long[]{3,2,3},prefix[]{15,2,3};
    std::array<float,24> k{},v{};
    const Tensor good_k{k.data(),DType::F32,two,{}},good_v{v.data(),DType::F32,two,{}};
    alignas(float) std::array<std::byte,512> unaligned{};
    const QuantMeta quant{DType::F32,DType::F32,16,nullptr};
    std::vector<std::pair<std::string,Tensor>> bad{
        {"dtype",{k.data(),DType::BF16,two,{}}},
        {"shape rank",{k.data(),DType::F32,rank_two,{}}},
        {"heads",{k.data(),DType::F32,wrong_heads,{}}},
        {"dimension",{k.data(),DType::F32,wrong_dim,{}}},
        {"zero append",{nullptr,DType::F32,zero,{}}},
        {"negative shape",{k.data(),DType::F32,negative,{}}},
        {"capacity crossing",{k.data(),DType::F32,too_long,{}}},
        {"null",{nullptr,DType::F32,two,{}}},
        {"alignment",{unaligned.data()+1,DType::F32,two,{}}},
        {"CUDA device",{k.data(),DType::F32,two,{Backend::CUDA,0}}},
        {"CPU ordinal",{k.data(),DType::F32,two,{Backend::CPU,1}}},
        {"quant metadata",{k.data(),DType::F32,two,{},&quant}}};
    for(const auto& [name,tensor]:bad){
        expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,15,tensor,good_v);},"append K "+name);unchanged();
        expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,15,good_k,tensor);},"append V "+name);unchanged();
    }
    for(const auto position:{-1,0,14,16}){
        expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,position,good_k,good_v);},"nonsequential append position");unchanged();
    }
    expect_error<std::out_of_range>([&]{cache.layer(0).append(99,0,good_k,good_v);},"unknown append sequence");unchanged();

    std::vector<float> output_k(91,-77),output_v(91,-88);
    Tensor out_k{output_k.data(),DType::F32,prefix,{}},out_v{output_v.data(),DType::F32,prefix,{}};
    const auto reject_gather=[&](Tensor invalid_k,Tensor invalid_v,Pos length,const std::string& name){
        std::ranges::fill(output_k,-77);std::ranges::fill(output_v,-88);
        expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,length,invalid_k,invalid_v);},"gather "+name);
        require(std::ranges::all_of(output_k,[](float x){return x==-77;})&&
                std::ranges::all_of(output_v,[](float x){return x==-88;}),"rejected gather partially wrote outputs");
        unchanged();
    };
    reject_gather(out_k,out_v,-1,"negative length");
    reject_gather(out_k,out_v,16,"unwritten length");
    std::vector<std::pair<std::string,Tensor>> bad_outputs{
        {"dtype",{output_k.data(),DType::F16,prefix,{}}},
        {"shape",{output_k.data(),DType::F32,two,{}}},
        {"null",{nullptr,DType::F32,prefix,{}}},
        {"alignment",{unaligned.data()+1,DType::F32,prefix,{}}},
        {"device",{output_k.data(),DType::F32,prefix,{Backend::CUDA,0}}},
        {"CPU ordinal",{output_k.data(),DType::F32,prefix,{Backend::CPU,1}}},
        {"quant",{output_k.data(),DType::F32,prefix,{},&quant}}};
    for(const auto& [name,tensor]:bad_outputs){
        reject_gather(tensor,out_v,15,"K "+name);
        reject_gather(out_k,tensor,15,"V "+name);
    }
    reject_gather(out_k,out_k,15,"exact K/V overlap");
    Tensor partial{output_k.data()+1,DType::F32,prefix,{}};
    reject_gather(out_k,partial,15,"partial K/V overlap");
    expect_error<std::out_of_range>([&]{cache.layer(0).gather(99,0,out_k,out_v);},"unknown gather sequence");
    Tensor empty_k{nullptr,DType::F32,zero,{}},empty_v{nullptr,DType::F32,zero,{}};
    cache.layer(0).gather(1,0,empty_k,empty_v);
    cache.layer(1).gather(1,0,empty_k,empty_v);
    Tensor empty_alias{k.data(),DType::F32,zero,{}};
    cache.layer(1).gather(1,0,empty_alias,empty_alias); // No bytes: null/overlap are harmless.
    empty_v.quant=&quant;
    expect_error<std::invalid_argument>([&]{cache.layer(1).gather(1,0,empty_k,empty_v);},"zero gather quant still validates");
    empty_v.quant=nullptr;empty_v.dtype=DType::F16;
    expect_error<std::invalid_argument>([&]{cache.layer(1).gather(1,0,empty_k,empty_v);},"zero gather dtype still validates");
    unchanged();

    // Appending read-only K and V aliases is safe; only writable gather outputs must be disjoint.
    cache.layer(0).append(1,15,good_k,good_k);
    const std::int64_t full[]{17,2,3},one[]{1,2,3};
    std::vector<float> full_k(102),full_v(102);
    Tensor fk{full_k.data(),DType::F32,full,{}},fv{full_v.data(),DType::F32,full,{}};
    cache.layer(0).gather(1,17,fk,fv);
    require(std::equal(full_k.begin()+90,full_k.end(),k.begin())&&
            std::equal(full_v.begin()+90,full_v.end(),k.begin()),"read-only append alias copied incorrectly");
    const Tensor one_k{k.data(),DType::F32,one,{}},one_v{v.data(),DType::F32,one,{}};
    expect_error<std::length_error>([&]{cache.layer(0).append(1,17,one_k,one_v);},"append at full capacity");
    std::cout<<"paged descriptor/position/capacity validation and no-change errors passed\n";
}

void exhaustion_recycle(){
    KVCachePaged cache(2,2,3,2,40,3,DType::F32,16);
    cache.prepare_sequence(1,40);cache.prepare_sequence(2,16);
    append_tagged<float>(cache,0,1,0,15,2,3,DType::F32,0);
    append_tagged<float>(cache,1,1,0,3,2,3,DType::F32,0);
    append_tagged<float>(cache,0,2,0,16,2,3,DType::F32,1);
    const auto a_blocks=cache.block_ids(1),b_blocks=cache.block_ids(2);
    const auto free=cache.free_blocks();
    require(free==1,"pool exhaustion fixture must leave exactly one free block");
    // A would need TWO new blocks (end=33), so the one available block must not be consumed.
    expect_error<std::length_error>([&]{append_tagged<float>(cache,0,1,15,18,2,3,DType::F32,0);},"atomic multi-block pool exhaustion");
    require(cache.free_blocks()==free&&cache.block_ids(1)==a_blocks&&cache.block_ids(2)==b_blocks,
            "pool exhaustion partially allocated mapping/free blocks");
    check_tagged<float>(cache,0,1,15,2,3,DType::F32,0);
    check_tagged<float>(cache,1,1,3,2,3,DType::F32,0);
    check_tagged<float>(cache,0,2,16,2,3,DType::F32,1);
    const std::int64_t shape[]{16,2,3};std::array<float,96> out_k{},out_v{};
    Tensor kt{out_k.data(),DType::F32,shape,{}},vt{out_v.data(),DType::F32,shape,{}};
    expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,16,kt,vt);},"failed append advanced layer cursor");
    cache.release_sequence(2);
    require(cache.free_blocks()==2,"release did not make two-block retry possible");
    append_tagged<float>(cache,0,1,15,18,2,3,DType::F32,0); // Retry the exact same position and input.
    require(cache.free_blocks()==0&&cache.block_ids(1).size()==3,"same append failed to allocate after release");
    check_tagged<float>(cache,0,1,33,2,3,DType::F32,0);
    check_tagged<float>(cache,1,1,3,2,3,DType::F32,0);
    cache.release_sequence(1);
    require(cache.free_blocks()==3,"physical blocks not fully returned after release");
    cache.prepare_sequence(1,17); // Same ID, recycled blocks, but new per-layer cursors.
    require(cache.block_ids(1).empty()&&cache.free_blocks()==3,"recycled sequence retained stale block mapping");
    const std::int64_t one_shape[]{1,2,3};
    Tensor one_k{out_k.data(),DType::F32,one_shape,{}},one_v{out_v.data(),DType::F32,one_shape,{}};
    expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,1,one_k,one_v);},"recycled layer exposed stale data before append");
    append_tagged<float>(cache,1,1,0,17,2,3,DType::F32,2);
    check_tagged<float>(cache,1,1,17,2,3,DType::F32,2);
    expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,1,one_k,one_v);},"recycled layer inherited another layer writes");
    append_tagged<float>(cache,0,1,0,17,2,3,DType::F32,2);
    check_tagged<float>(cache,0,1,17,2,3,DType::F32,2);
    cache.release_sequence(1);
    expect_error<std::out_of_range>([&]{(void)cache.block_ids(1);},"released sequence diagnostic");
    require(cache.free_blocks()==3,"recycling leaked physical pool blocks");
    std::cout<<"paged atomic pool exhaustion, exact retry, release/recycle and independent cursors passed\n";
}

void raw_bits(DType dtype,const char* name){
    KVCachePaged cache(1,1,1,1,17,2,dtype,16);cache.prepare_sequence(1,17);
    const std::array<std::uint16_t,17> k{0x0000,0x8000,0x0001,0xFFFF,0x7F80,0xFF80,0x7FC1,0x3F80,
        0x7C00,0xFC00,0x7E01,0x3555,0x03FF,0x0400,0x7BFF,0x1234,0xABCD};
    auto v=k;std::ranges::reverse(v);
    std::array<std::uint16_t,17> output_k{},output_v{};
    const std::int64_t shape[]{17,1,1};
    const Tensor kt{const_cast<std::uint16_t*>(k.data()),dtype,shape,{}},vt{v.data(),dtype,shape,{}};
    cache.layer(0).append(1,0,kt,vt);
    Tensor ko{output_k.data(),dtype,shape,{}},vo{output_v.data(),dtype,shape,{}};
    cache.layer(0).gather(1,17,ko,vo);
    require(output_k==k&&output_v==v,std::string(name)+" raw signed-zero/NaN/Inf/payload bits were converted");
    std::cout<<"paged "<<name<<" raw uint16 bit-copy passed\n";
}

void attention_after_gather(){
    constexpr std::size_t heads=2,dim=2,q_heads=4,tokens=18;
    KVCachePaged paged(1,heads,dim,2,tokens,3,DType::F32,16);
    KVCacheContiguous contiguous(1,heads,dim,1,tokens,DType::F32,16);
    paged.prepare_sequence(1,tokens);paged.prepare_sequence(2,16);contiguous.prepare_sequence(1,tokens);
    std::vector<float> k(tokens*heads*dim),v(k.size());
    for(std::size_t t=0;t<tokens;++t)for(std::size_t h=0;h<heads;++h)for(std::size_t d=0;d<dim;++d){
        const auto i=(t*heads+h)*dim+d;
        k[i]=(static_cast<int>(t%7)-3)*0.125F+static_cast<float>(h)*0.25F+static_cast<float>(d)*0.0625F;
        v[i]=static_cast<float>(t+1)*0.3F+static_cast<float>(h)*0.7F+static_cast<float>(d)*0.1F;
    }
    const auto append=[&](std::size_t begin,std::size_t count){
        const std::int64_t shape[]{static_cast<std::int64_t>(count),heads,dim};
        const Tensor kt{k.data()+begin*heads*dim,DType::F32,shape,{}},vt{v.data()+begin*heads*dim,DType::F32,shape,{}};
        paged.layer(0).append(1,static_cast<Pos>(begin),kt,vt);
        contiguous.layer(0).append(1,static_cast<Pos>(begin),kt,vt);
    };
    append(0,15);
    const std::int64_t distractor_shape[]{16,heads,dim};
    const Tensor distractor_k{k.data(),DType::F32,distractor_shape,{}},distractor_v{v.data(),DType::F32,distractor_shape,{}};
    paged.layer(0).append(2,0,distractor_k,distractor_v);
    append(15,2);
    require(paged.block_ids(1)==std::vector<BlockId>{0,2},"attention fixture did not use non-contiguous KV");
    const auto compare=[&](std::size_t prefix,std::size_t queries){
        const std::int64_t kv_shape[]{static_cast<std::int64_t>(prefix),heads,dim};
        const std::int64_t q_shape[]{static_cast<std::int64_t>(queries),q_heads,dim};
        std::vector<float> pk(prefix*heads*dim),pv(pk.size()),ck(pk.size()),cv(pk.size());
        Tensor pkt{pk.data(),DType::F32,kv_shape,{}},pvt{pv.data(),DType::F32,kv_shape,{}};
        Tensor ckt{ck.data(),DType::F32,kv_shape,{}},cvt{cv.data(),DType::F32,kv_shape,{}};
        paged.layer(0).gather(1,static_cast<Pos>(prefix),pkt,pvt);
        contiguous.layer(0).gather(1,static_cast<Pos>(prefix),ckt,cvt);
        require(pk==ck&&pv==cv,"paged attention gather differs from contiguous gather");
        std::vector<float> q(queries*q_heads*dim),po(q.size()),co(q.size());
        for(std::size_t i=0;i<q.size();++i)q[i]=(static_cast<int>((i*3)%11)-5)*0.2F;
        const Tensor qt{q.data(),DType::F32,q_shape,{}};
        Tensor pot{po.data(),DType::F32,q_shape,{}},cot{co.data(),DType::F32,q_shape,{}};
        cpu::attention_naive(qt,pkt,pvt,0.5F,true,pot);
        cpu::attention_naive(qt,ckt,cvt,0.5F,true,cot);
        for(std::size_t i=0;i<po.size();++i)
            require(std::isfinite(po[i])&&std::abs(po[i]-co[i])<1e-6F,"paged-gather GQA attention differs from contiguous");
    };
    compare(17,17); // Full causal prefill.
    compare(17,2);  // Chunk queries align to the KV tail.
    append(17,1);compare(18,1); // Single-token decode GQA.
    std::cout<<"paged gather -> CPU NAIVE causal prefill/chunk/decode GQA parity passed\n";
}
}

int main(){
    try{
        constructors_and_metadata();
        noncontiguous_layers<float>(DType::F32,"F32");
        noncontiguous_layers<std::uint16_t>(DType::BF16,"BF16");
        noncontiguous_layers<std::uint16_t>(DType::F16,"F16");
        validation_and_no_change();
        exhaustion_recycle();
        raw_bits(DType::BF16,"BF16");raw_bits(DType::F16,"F16");
        attention_after_gather();
        std::cout<<"CPU KVCachePaged tests passed\n";
    }catch(const std::exception& error){std::cerr<<"CPU KVCachePaged test failed: "<<error.what()<<'\n';return 1;}
}
