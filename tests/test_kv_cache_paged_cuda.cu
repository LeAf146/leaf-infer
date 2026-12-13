#include "kv_cache_cuda.h"
#include "kv_cache_paged_cuda.h"
#include "ops_cuda.h"

#include <cuda_runtime_api.h>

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

void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
void require(bool condition,const std::string& message){if(!condition)throw std::runtime_error(message);}
template<class Error,class F>
void expect_error(F&& operation,const std::string& message){
    try{std::forward<F>(operation)();}
    catch(const Error&){return;}
    catch(const std::exception& error){throw std::runtime_error(message+": wrong exception: "+error.what());}
    throw std::runtime_error(message+": accepted invalid operation");
}

class Stream {
public:
    explicit Stream(int ordinal):device_(ordinal){
        check(cudaSetDevice(device_),"select CUDA test device");
        check(cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking),"create CUDA test stream");
    }
    ~Stream(){if(stream_){cudaSetDevice(device_);cudaStreamSynchronize(stream_);cudaStreamDestroy(stream_);}}
    Stream(const Stream&)=delete;
    Stream& operator=(const Stream&)=delete;
    [[nodiscard]] cudaStream_t get()const noexcept{return stream_;}
private:
    int device_;
    cudaStream_t stream_=nullptr;
};

class DeviceBuffer {
public:
    DeviceBuffer(std::size_t bytes,cudaStream_t stream):stream_(stream){
        if(bytes==0)throw std::invalid_argument("test DeviceBuffer cannot be empty");
        check(cudaMalloc(&data_,bytes),"allocate CUDA test buffer");
    }
    ~DeviceBuffer(){if(data_){cudaStreamSynchronize(stream_);cudaFree(data_);}}
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    [[nodiscard]] void* data()const noexcept{return data_;}
private:
    cudaStream_t stream_;
    void* data_=nullptr;
};

template<class T>
T tag_value(std::size_t sequence,std::size_t layer,std::size_t kv,
            std::size_t token,std::size_t head,std::size_t element){
    if constexpr(std::is_same_v<T,float>){
        return static_cast<float>(sequence*1000000+layer*20000+kv*10000+token*100+head*10+element);
    }else{
        static_assert(std::is_same_v<T,std::uint16_t>);
        const auto payload=sequence*1229+layer*137+kv*4099+token*31+head*7+element;
        return static_cast<std::uint16_t>((sequence?0x8000U:0x4000U)^(payload&0x3fffU));
    }
}

template<class T>
void append_pattern(KVCachePagedCuda& cache,std::size_t layer,SeqId id,Pos position,
                    std::size_t tokens,std::size_t heads,std::size_t dim,DType dtype,
                    std::size_t sequence,DeviceBuffer& input_k,DeviceBuffer& input_v){
    std::vector<T> host_k(tokens*heads*dim),host_v(host_k.size());
    for(std::size_t t=0;t<tokens;++t)for(std::size_t h=0;h<heads;++h)for(std::size_t d=0;d<dim;++d){
        const auto index=(t*heads+h)*dim+d;
        host_k[index]=tag_value<T>(sequence,layer,0,static_cast<std::size_t>(position)+t,h,d);
        host_v[index]=tag_value<T>(sequence,layer,1,static_cast<std::size_t>(position)+t,h,d);
    }
    const auto bytes=host_k.size()*sizeof(T);
    check(cudaMemcpyAsync(input_k.data(),host_k.data(),bytes,cudaMemcpyHostToDevice,cache.stream()),"stage paged K input");
    check(cudaMemcpyAsync(input_v.data(),host_v.data(),bytes,cudaMemcpyHostToDevice,cache.stream()),"stage paged V input");
    const std::int64_t shape[]{static_cast<std::int64_t>(tokens),static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    const Tensor k{input_k.data(),dtype,shape,{Backend::CUDA,cache.device()}};
    const Tensor v{input_v.data(),dtype,shape,{Backend::CUDA,cache.device()}};
    try{cache.layer(layer).append(id,position,k,v);}
    catch(...){cache.synchronize();throw;}
    cache.synchronize(); // The host source and staging buffers stay alive through H2D and D2D copies.
}

template<class T>
void gather_check(KVCachePagedCuda& cache,std::size_t layer,SeqId id,std::size_t tokens,
                  std::size_t heads,std::size_t dim,DType dtype,std::size_t sequence,
                  DeviceBuffer& output_k,DeviceBuffer& output_v){
    std::vector<T> host_k(tokens*heads*dim),host_v(host_k.size());
    const std::int64_t shape[]{static_cast<std::int64_t>(tokens),static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    Tensor k{output_k.data(),dtype,shape,{Backend::CUDA,cache.device()}};
    Tensor v{output_v.data(),dtype,shape,{Backend::CUDA,cache.device()}};
    cache.layer(layer).gather(id,static_cast<Pos>(tokens),k,v);
    check(cudaMemcpyAsync(host_k.data(),output_k.data(),host_k.size()*sizeof(T),cudaMemcpyDeviceToHost,cache.stream()),"copy gathered K to host");
    check(cudaMemcpyAsync(host_v.data(),output_v.data(),host_v.size()*sizeof(T),cudaMemcpyDeviceToHost,cache.stream()),"copy gathered V to host");
    cache.synchronize();
    for(std::size_t t=0;t<tokens;++t)for(std::size_t h=0;h<heads;++h)for(std::size_t d=0;d<dim;++d){
        const auto index=(t*heads+h)*dim+d;
        if(host_k[index]!=tag_value<T>(sequence,layer,0,t,h,d)||host_v[index]!=tag_value<T>(sequence,layer,1,t,h,d))
            throw std::runtime_error("CUDA paged logical KV mismatch: sequence="+std::to_string(id)+
                " layer="+std::to_string(layer)+" token="+std::to_string(t));
    }
}

void constructor_and_metadata(){
    Stream stream(0);
    expect_error<std::invalid_argument>([&]{KVCachePagedCuda bad(0,1,1,1,1,1,DType::F32,0,stream.get());},"zero layers");
    expect_error<std::invalid_argument>([&]{KVCachePagedCuda bad(1,1,1,1,2049,1,DType::F32,0,stream.get());},"context above 2048");
    expect_error<std::overflow_error>([&]{KVCachePagedCuda bad(1,1,1,1,1,std::numeric_limits<std::size_t>::max(),DType::F32,0,stream.get(),1);},"pool allocation overflow");

    KVCachePagedCuda cache(2,2,3,2,33,1,DType::BF16,0,stream.get());
    auto* stable=&cache.layer(0);
    const KVCachePagedCuda& const_cache=cache;
    require(cache.stream()==stream.get()&&cache.device()==0&&cache.layers()==2&&
            cache.kv_heads()==2&&cache.head_dim()==3&&cache.max_tokens()==33&&cache.dtype()==DType::BF16,
            "CUDA paged metadata mismatch");
    require(cache.free_blocks()==1,"CUDA prepare fixture started with wrong pool state");
    cache.prepare_sequence(1,33);cache.prepare_sequence(2,33);
    require(cache.free_blocks()==1&&cache.block_ids(1).empty()&&cache.block_ids(2).empty(),
            "CUDA prepare_sequence allocated physical blocks");
    require(cache.layer(0).block_size()==16&&cache.layer(1).num_blocks(2)==0,"CUDA paged logical metadata mismatch");
    require(stable==&cache.layer(0)&&&const_cache.layer(1)==&cache.layer(1),"CUDA layer views are not stable");
    expect_error<std::invalid_argument>([&]{cache.prepare_sequence(1,8);},"duplicate sequence");
    expect_error<std::length_error>([&]{cache.prepare_sequence(3,1);},"logical sequence slot exhaustion");
    expect_error<std::length_error>([&]{cache.prepare_sequence(3,0);},"zero sequence capacity");
    expect_error<std::length_error>([&]{cache.prepare_sequence(3,-1);},"negative sequence capacity");
    expect_error<std::out_of_range>([&]{(void)cache.layer(2);},"CUDA layer index");
    expect_error<std::out_of_range>([&]{(void)cache.block_ids(99);},"unknown block table");
    expect_error<std::out_of_range>([&]{cache.release_sequence(99);},"unknown sequence release");
    const std::array<BlockId,1> ref{0};
    expect_error<std::logic_error>([&]{cache.layer(0).retain_blocks(ref);},"CUDA retain free block");
    expect_error<std::logic_error>([&]{cache.layer(0).release_blocks(ref);},"CUDA release free block");
    cache.release_sequence(1);cache.release_sequence(2);
    cache.prepare_sequence(3,1);
    require(cache.block_ids(3).empty()&&cache.free_blocks()==1,"CUDA metadata-only sequence reuse changed pool");
    cache.release_sequence(3);
}

template<class T>
void noncontiguous_all_layers(DType dtype,const char* name){
    constexpr std::size_t layers=28,heads=2,dim=3,max_tokens=33;
    Stream stream(0);
    DeviceBuffer input_k(max_tokens*heads*dim*sizeof(T),stream.get());
    DeviceBuffer input_v(max_tokens*heads*dim*sizeof(T),stream.get());
    DeviceBuffer output_k(max_tokens*heads*dim*sizeof(T),stream.get());
    DeviceBuffer output_v(max_tokens*heads*dim*sizeof(T),stream.get());
    KVCachePagedCuda cache(layers,heads,dim,2,max_tokens,5,dtype,0,stream.get());
    cache.prepare_sequence(1,33);cache.prepare_sequence(2,17);
    append_pattern<T>(cache,0,1,0,15,heads,dim,dtype,0,input_k,input_v);
    require(cache.block_ids(1)==std::vector<BlockId>{0},"CUDA first sequence did not acquire block 0");
    append_pattern<T>(cache,0,2,0,16,heads,dim,dtype,1,input_k,input_v);
    require(cache.block_ids(2)==std::vector<BlockId>{1},"CUDA interleaved sequence did not acquire block 1");
    append_pattern<T>(cache,0,1,15,18,heads,dim,dtype,0,input_k,input_v);
    require(cache.block_ids(1)==std::vector<BlockId>({0,2,3}),"CUDA logical mapping is not non-contiguous {0,2,3}");
    append_pattern<T>(cache,0,2,16,1,heads,dim,dtype,1,input_k,input_v);
    require(cache.block_ids(2)==std::vector<BlockId>({1,4})&&cache.free_blocks()==0,
            "CUDA interleaved physical blocks differ from expected {1,4}");
    std::vector<T> unread_k(heads*dim),unread_v(heads*dim);
    const std::int64_t unread_shape[]{1,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    Tensor unread_out_k{output_k.data(),dtype,unread_shape,{Backend::CUDA,0}};
    Tensor unread_out_v{output_v.data(),dtype,unread_shape,{Backend::CUDA,0}};
    expect_error<std::invalid_argument>([&]{cache.layer(1).gather(1,1,unread_out_k,unread_out_v);},
                                        "another CUDA layer must not inherit group cursor");
    auto snapshot=cache.block_ids(1);snapshot[0]=99;
    require(cache.block_ids(1).front()==0,"CUDA block_ids exposes mutable internal mapping");
    for(std::size_t layer=1;layer<layers;++layer)
        append_pattern<T>(cache,layer,1,0,33,heads,dim,dtype,0,input_k,input_v);
    for(std::size_t layer=0;layer<layers;++layer){
        require(cache.layer(layer).num_blocks(1)==3,"CUDA Group block mapping differs by layer");
        if(layer==0){
            for(const auto prefix:{15U,16U,17U,33U})
                gather_check<T>(cache,layer,1,prefix,heads,dim,dtype,0,output_k,output_v);
        }else{
            gather_check<T>(cache,layer,1,33,heads,dim,dtype,0,output_k,output_v);
        }
    }
    gather_check<T>(cache,0,2,17,heads,dim,dtype,1,output_k,output_v);
    cache.release_sequence(1);cache.release_sequence(2);
    require(cache.free_blocks()==5,"CUDA interleaved sequence release leaked blocks");
    std::cout<<"CUDA paged "<<name<<": 28 layers, non-contiguous IDs and 15/16/17/33 token boundaries passed\n";
}

void atomic_exhaustion_and_recycle(){
    constexpr std::size_t heads=2,dim=3;
    Stream stream(0);
    DeviceBuffer input_k(18*heads*dim*sizeof(float),stream.get());
    DeviceBuffer input_v(18*heads*dim*sizeof(float),stream.get());
    DeviceBuffer output_k(33*heads*dim*sizeof(float),stream.get());
    DeviceBuffer output_v(33*heads*dim*sizeof(float),stream.get());
    KVCachePagedCuda cache(2,heads,dim,2,40,3,DType::F32,0,stream.get());
    cache.prepare_sequence(1,40);cache.prepare_sequence(2,16);
    append_pattern<float>(cache,0,1,0,15,heads,dim,DType::F32,0,input_k,input_v);
    append_pattern<float>(cache,1,1,0,3,heads,dim,DType::F32,0,input_k,input_v);
    append_pattern<float>(cache,0,2,0,16,heads,dim,DType::F32,1,input_k,input_v);
    const auto map_a=cache.block_ids(1),map_b=cache.block_ids(2);
    const auto free=cache.free_blocks();
    require(free==1,"CUDA atomic exhaustion fixture did not leave one block");
    const std::int64_t one[]{1,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    const std::int64_t wrong_shape[]{1,static_cast<std::int64_t>(heads*dim)};
    const Tensor good_k{input_k.data(),DType::F32,one,{Backend::CUDA,0}};
    const Tensor good_v{input_v.data(),DType::F32,one,{Backend::CUDA,0}};
    const Tensor wrong_dtype{input_k.data(),DType::BF16,one,{Backend::CUDA,0}};
    const Tensor bad_rank{input_k.data(),DType::F32,wrong_shape,{Backend::CUDA,0}};
    const Tensor null_tensor{nullptr,DType::F32,one,{Backend::CUDA,0}};
    const Tensor wrong_device{input_k.data(),DType::F32,one,{Backend::CUDA,1}};
    const Tensor unaligned{static_cast<std::byte*>(input_k.data())+1,DType::F32,one,{Backend::CUDA,0}};
    const QuantMeta quant{DType::F32,DType::F32,16,nullptr};
    const Tensor quantized{input_k.data(),DType::F32,one,{Backend::CUDA,0},&quant};
    expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,15,wrong_dtype,good_v);},"append dtype");
    expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,15,good_k,bad_rank);},"append rank");
    expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,15,null_tensor,good_v);},"append null pointer");
    expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,15,wrong_device,good_v);},"append device ordinal");
    expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,15,unaligned,good_v);},"append alignment");
    expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,15,quantized,good_v);},"append quant metadata");
    expect_error<std::out_of_range>([&]{cache.layer(0).append(99,0,good_k,good_v);},"append unknown sequence");
    for(const auto position:{-1,0,14,16})
        expect_error<std::invalid_argument>([&]{cache.layer(0).append(1,position,good_k,good_v);},"append cursor mismatch");
    require(cache.block_ids(1)==map_a&&cache.block_ids(2)==map_b&&cache.free_blocks()==free,
            "rejected CUDA descriptors or positions changed Group allocation");
    gather_check<float>(cache,0,1,15,heads,dim,DType::F32,0,output_k,output_v);

    const std::int64_t fifteen[]{15,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    Tensor out_k{output_k.data(),DType::F32,fifteen,{Backend::CUDA,0}};
    Tensor out_v{output_v.data(),DType::F32,fifteen,{Backend::CUDA,0}};
    const std::int64_t wrong_gather[]{14,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    Tensor wrong_out{output_k.data(),DType::F32,wrong_gather,{Backend::CUDA,0}};
    expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,15,wrong_out,out_v);},"gather shape");
    expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,16,out_k,out_v);},"gather beyond written prefix");
    Tensor overlap{output_k.data(),DType::F32,fifteen,{Backend::CUDA,0}};
    expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,15,out_k,overlap);},"gather overlapping K/V outputs");
    const std::int64_t empty_shape[]{0,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    Tensor empty_k{nullptr,DType::F32,empty_shape,{Backend::CUDA,0}},empty_v{nullptr,DType::F32,empty_shape,{Backend::CUDA,0}};
    cache.layer(1).gather(1,0,empty_k,empty_v);
    require(cache.block_ids(1)==map_a&&cache.block_ids(2)==map_b&&cache.free_blocks()==free,
            "rejected gather changed CUDA Group allocation");
    // A would need two more blocks at position 15, but only one is free.
    expect_error<std::length_error>([&]{
        append_pattern<float>(cache,0,1,15,18,heads,dim,DType::F32,0,input_k,input_v);
    },"atomic multi-block pool exhaustion");
    require(cache.free_blocks()==free&&cache.block_ids(1)==map_a&&cache.block_ids(2)==map_b,
            "pool exhaustion partially allocated CUDA mapping");
    gather_check<float>(cache,0,1,15,heads,dim,DType::F32,0,output_k,output_v);
    gather_check<float>(cache,1,1,3,heads,dim,DType::F32,0,output_k,output_v);
    gather_check<float>(cache,0,2,16,heads,dim,DType::F32,1,output_k,output_v);
    const std::int64_t sixteen[]{16,static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    out_k={output_k.data(),DType::F32,sixteen,{Backend::CUDA,0}};
    out_v={output_v.data(),DType::F32,sixteen,{Backend::CUDA,0}};
    expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,16,out_k,out_v);},
                                        "failed append advanced CUDA layer cursor");

    cache.release_sequence(2); // Returns B's one page; together with the existing free page it permits retry.
    require(cache.free_blocks()==2,"release did not make two CUDA blocks available");
    append_pattern<float>(cache,0,1,15,18,heads,dim,DType::F32,0,input_k,input_v);
    require(cache.block_ids(1).size()==3&&cache.free_blocks()==0,
            "same-position retry failed to acquire released CUDA pages");
    gather_check<float>(cache,0,1,33,heads,dim,DType::F32,0,output_k,output_v);
    gather_check<float>(cache,1,1,3,heads,dim,DType::F32,0,output_k,output_v);

    cache.release_sequence(1);
    require(cache.free_blocks()==3,"CUDA release leaked blocks");
    cache.prepare_sequence(1,17);
    require(cache.block_ids(1).empty()&&cache.free_blocks()==3,"recycled CUDA sequence kept stale map");
    Tensor one_k{output_k.data(),DType::F32,one,{Backend::CUDA,0}},one_v{output_v.data(),DType::F32,one,{Backend::CUDA,0}};
    expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,1,one_k,one_v);},
                                        "recycled CUDA layer exposed stale data");
    append_pattern<float>(cache,1,1,0,17,heads,dim,DType::F32,2,input_k,input_v);
    gather_check<float>(cache,1,1,17,heads,dim,DType::F32,2,output_k,output_v);
    expect_error<std::invalid_argument>([&]{cache.layer(0).gather(1,1,one_k,one_v);},
                                        "recycled CUDA layer inherited writes");
    append_pattern<float>(cache,0,1,0,17,heads,dim,DType::F32,2,input_k,input_v);
    gather_check<float>(cache,0,1,17,heads,dim,DType::F32,2,output_k,output_v);
    cache.release_sequence(1);
    require(cache.free_blocks()==3,"recycled CUDA sequence leaked pages");
    std::cout<<"CUDA Paged atomic pool exhaustion, retry, independent cursors and recycle passed\n";
}

void raw_bits(DType dtype,const char* name){
    constexpr std::size_t tokens=17;
    Stream stream(0);
    DeviceBuffer input_k(tokens*sizeof(std::uint16_t),stream.get());
    DeviceBuffer input_v(tokens*sizeof(std::uint16_t),stream.get());
    DeviceBuffer output_k(tokens*sizeof(std::uint16_t),stream.get());
    DeviceBuffer output_v(tokens*sizeof(std::uint16_t),stream.get());
    KVCachePagedCuda cache(1,1,1,1,tokens,2,dtype,0,stream.get());
    cache.prepare_sequence(1,tokens);
    const std::array<std::uint16_t,tokens> host_k{0x0000,0x8000,0x0001,0xFFFF,0x7F80,0xFF80,0x7FC1,0x3F80,
        0x7C00,0xFC00,0x7E01,0x3555,0x03FF,0x0400,0x7BFF,0x1234,0xABCD};
    auto host_v=host_k;std::ranges::reverse(host_v);
    check(cudaMemcpyAsync(input_k.data(),host_k.data(),sizeof(host_k),cudaMemcpyHostToDevice,stream.get()),"stage special-bit K");
    check(cudaMemcpyAsync(input_v.data(),host_v.data(),sizeof(host_v),cudaMemcpyHostToDevice,stream.get()),"stage special-bit V");
    const std::int64_t shape[]{static_cast<std::int64_t>(tokens),1,1};
    Tensor k{input_k.data(),dtype,shape,{Backend::CUDA,0}},v{input_v.data(),dtype,shape,{Backend::CUDA,0}};
    cache.layer(0).append(1,0,k,v);
    std::array<std::uint16_t,tokens> result_k{},result_v{};
    Tensor ok{output_k.data(),dtype,shape,{Backend::CUDA,0}},ov{output_v.data(),dtype,shape,{Backend::CUDA,0}};
    cache.layer(0).gather(1,tokens,ok,ov);
    check(cudaMemcpyAsync(result_k.data(),output_k.data(),sizeof(result_k),cudaMemcpyDeviceToHost,stream.get()),"read special-bit K");
    check(cudaMemcpyAsync(result_v.data(),output_v.data(),sizeof(result_v),cudaMemcpyDeviceToHost,stream.get()),"read special-bit V");
    cache.synchronize();
    require(result_k==host_k&&result_v==host_v,std::string(name)+" raw bits were converted");
    cache.release_sequence(1);
}

void attention_after_gather(){
    constexpr std::size_t heads=2,dim=2,q_heads=4,tokens=18;
    Stream stream(0);
    DeviceBuffer input_k(16*heads*dim*sizeof(float),stream.get());
    DeviceBuffer input_v(16*heads*dim*sizeof(float),stream.get());
    DeviceBuffer paged_k(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer paged_v(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer linear_k(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer linear_v(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer query(tokens*q_heads*dim*sizeof(float),stream.get());
    DeviceBuffer paged_output(tokens*q_heads*dim*sizeof(float),stream.get());
    DeviceBuffer linear_output(tokens*q_heads*dim*sizeof(float),stream.get());
    KVCachePagedCuda paged(1,heads,dim,2,tokens,3,DType::F32,0,stream.get());
    KVCacheCuda contiguous(1,heads,dim,1,tokens,DType::F32,0,stream.get(),16);
    paged.prepare_sequence(1,tokens);paged.prepare_sequence(2,16);contiguous.prepare_sequence(1,tokens);

    const auto append_both=[&](std::size_t begin,std::size_t length){
        std::vector<float> host_k(length*heads*dim),host_v(host_k.size());
        for(std::size_t t=0;t<length;++t)for(std::size_t h=0;h<heads;++h)for(std::size_t d=0;d<dim;++d){
            const auto index=(t*heads+h)*dim+d,pos=begin+t;
            host_k[index]=static_cast<float>(static_cast<int>(pos%7)-3)*0.125F+static_cast<float>(h)*0.25F+static_cast<float>(d)*0.0625F;
            host_v[index]=static_cast<float>(pos+1)*0.3F+static_cast<float>(h)*0.7F+static_cast<float>(d)*0.1F;
        }
        const auto bytes=host_k.size()*sizeof(float);
        check(cudaMemcpyAsync(input_k.data(),host_k.data(),bytes,cudaMemcpyHostToDevice,stream.get()),"stage attention K");
        check(cudaMemcpyAsync(input_v.data(),host_v.data(),bytes,cudaMemcpyHostToDevice,stream.get()),"stage attention V");
        const std::int64_t shape[]{static_cast<std::int64_t>(length),static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
        const Tensor k{input_k.data(),DType::F32,shape,{Backend::CUDA,0}},v{input_v.data(),DType::F32,shape,{Backend::CUDA,0}};
        paged.layer(0).append(1,static_cast<Pos>(begin),k,v);
        contiguous.layer(0).append(1,static_cast<Pos>(begin),k,v);
        paged.synchronize();
    };
    append_both(0,15);
    append_pattern<float>(paged,0,2,0,16,heads,dim,DType::F32,1,input_k,input_v);
    append_both(15,2);
    require(paged.block_ids(1)==std::vector<BlockId>({0,2}),"CUDA attention fixture did not force fragmented KV");

    const auto compare=[&](std::size_t prefix,std::size_t q_len){
        const std::int64_t kv_shape[]{static_cast<std::int64_t>(prefix),static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
        const std::int64_t q_shape[]{static_cast<std::int64_t>(q_len),static_cast<std::int64_t>(q_heads),static_cast<std::int64_t>(dim)};
        const auto q_bytes=q_len*q_heads*dim*sizeof(float);
        std::vector<float> host_q(q_len*q_heads*dim),host_paged(host_q.size()),host_linear(host_q.size());
        for(std::size_t i=0;i<host_q.size();++i)host_q[i]=static_cast<float>(static_cast<int>((i*3)%11)-5)*0.2F;
        check(cudaMemcpyAsync(query.data(),host_q.data(),q_bytes,cudaMemcpyHostToDevice,stream.get()),"stage attention Q");
        Tensor pk{paged_k.data(),DType::F32,kv_shape,{Backend::CUDA,0}},pv{paged_v.data(),DType::F32,kv_shape,{Backend::CUDA,0}};
        Tensor lk{linear_k.data(),DType::F32,kv_shape,{Backend::CUDA,0}},lv{linear_v.data(),DType::F32,kv_shape,{Backend::CUDA,0}};
        paged.layer(0).gather(1,static_cast<Pos>(prefix),pk,pv);
        contiguous.layer(0).gather(1,static_cast<Pos>(prefix),lk,lv);
        const Tensor q{query.data(),DType::F32,q_shape,{Backend::CUDA,0}};
        Tensor po{paged_output.data(),DType::F32,q_shape,{Backend::CUDA,0}};
        Tensor lo{linear_output.data(),DType::F32,q_shape,{Backend::CUDA,0}};
        cuda::attention_naive(q,pk,pv,0.5F,true,po,stream.get());
        cuda::attention_naive(q,lk,lv,0.5F,true,lo,stream.get());
        check(cudaMemcpyAsync(host_paged.data(),paged_output.data(),q_bytes,cudaMemcpyDeviceToHost,stream.get()),"copy paged attention output");
        check(cudaMemcpyAsync(host_linear.data(),linear_output.data(),q_bytes,cudaMemcpyDeviceToHost,stream.get()),"copy contiguous attention output");
        paged.synchronize();
        for(std::size_t i=0;i<host_paged.size();++i)
            if(!std::isfinite(host_paged[i])||!std::isfinite(host_linear[i])||
               std::abs(host_paged[i]-host_linear[i])>1e-5F)
                throw std::runtime_error("CUDA Paged gather -> NAIVE GQA differs from contiguous Attention");
    };
    compare(17,17); // Full causal prefill.
    compare(17,2);  // Chunk queries are aligned to the KV tail.
    append_both(17,1);compare(18,1); // Single-token decode.
    paged.release_sequence(1);contiguous.release_sequence(1);paged.release_sequence(2);
    std::cout<<"CUDA paged gather -> NAIVE prefill/chunk/decode GQA parity passed\n";
}

void gather_flushes_before_release(){
    constexpr std::size_t heads=2,dim=3,tokens=17;
    Stream stream(0);
    DeviceBuffer input_k(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer input_v(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer output_k(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer output_v(tokens*heads*dim*sizeof(float),stream.get());
    KVCachePagedCuda cache(2,heads,dim,1,tokens,2,DType::F32,0,stream.get());
    cache.prepare_sequence(7,tokens);
    append_pattern<float>(cache,0,7,0,tokens,heads,dim,DType::F32,0,input_k,input_v);
    std::vector<float> host_k(tokens*heads*dim),host_v(host_k.size());
    const std::int64_t shape[]{static_cast<std::int64_t>(tokens),static_cast<std::int64_t>(heads),static_cast<std::int64_t>(dim)};
    Tensor k{output_k.data(),DType::F32,shape,{Backend::CUDA,0}},v{output_v.data(),DType::F32,shape,{Backend::CUDA,0}};
    cache.layer(0).gather(7,tokens,k,v);
    check(cudaMemcpyAsync(host_k.data(),output_k.data(),host_k.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.get()),"queue pre-release gather K result");
    check(cudaMemcpyAsync(host_v.data(),output_v.data(),host_v.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.get()),"queue pre-release gather V result");
    cache.release_sequence(7); // Must flush the queued gather and DtoH copies before recycling blocks.
    check(cudaStreamQuery(stream.get()),"release must finish the bound stream");
    for(std::size_t t=0;t<tokens;++t)for(std::size_t h=0;h<heads;++h)for(std::size_t d=0;d<dim;++d){
        const auto index=(t*heads+h)*dim+d;
        if(host_k[index]!=tag_value<float>(0,0,0,t,h,d)||host_v[index]!=tag_value<float>(0,0,1,t,h,d))
            throw std::runtime_error("release_sequence returned before pending gather copies completed");
    }
    cache.prepare_sequence(7,tokens);
    append_pattern<float>(cache,0,7,0,tokens,heads,dim,DType::F32,1,input_k,input_v);
    gather_check<float>(cache,0,7,tokens,heads,dim,DType::F32,1,output_k,output_v);
    cache.release_sequence(7);
    require(cache.free_blocks()==2,"flush-before-release test leaked blocks");
    std::cout<<"CUDA release synchronized pending gather results before physical page reuse\n";
}

void maximum_context_2048(){
    constexpr std::size_t heads=2,dim=3,tokens=2048;
    Stream stream(0);
    DeviceBuffer input_k(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer input_v(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer output_k(tokens*heads*dim*sizeof(float),stream.get());
    DeviceBuffer output_v(tokens*heads*dim*sizeof(float),stream.get());
    KVCachePagedCuda cache(1,heads,dim,1,tokens,128,DType::F32,0,stream.get());
    cache.prepare_sequence(1,tokens);
    append_pattern<float>(cache,0,1,0,tokens,heads,dim,DType::F32,0,input_k,input_v);
    require(cache.block_ids(1).size()==128&&cache.free_blocks()==0,"CUDA 2048-token write did not map 128 blocks");
    gather_check<float>(cache,0,1,tokens,heads,dim,DType::F32,0,output_k,output_v);
    cache.release_sequence(1);
    require(cache.free_blocks()==128,"CUDA maximum context release did not return its pool");
    std::cout<<"CUDA Paged 2048-token append/gather/release passed\n";
}

}

int main(){
    try{
        check(cudaSetDevice(0),"select GPU 0");
        constructor_and_metadata();
        noncontiguous_all_layers<float>(DType::F32,"F32");
        noncontiguous_all_layers<std::uint16_t>(DType::BF16,"BF16");
        noncontiguous_all_layers<std::uint16_t>(DType::F16,"F16");
        atomic_exhaustion_and_recycle();
        raw_bits(DType::BF16,"BF16");raw_bits(DType::F16,"F16");
        maximum_context_2048();
        attention_after_gather();
        gather_flushes_before_release();
        std::cout<<"CUDA KVCachePaged tests passed\n";
    }catch(const std::exception& error){std::cerr<<"CUDA KVCachePaged test failed: "<<error.what()<<'\n';return 1;}
}
