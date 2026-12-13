#include "kv_cache_paged_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace leaf;
constexpr std::size_t heads=2,dim=2,width=heads*dim;
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class Error,class F> void expect_error(F&& action,const char* message){
    try{std::forward<F>(action)();}catch(const Error&){return;}
    throw std::runtime_error(message);
}
class Stream {
public:
    Stream(){check(cudaSetDevice(0),"select GPU 0");check(cudaStreamCreateWithFlags(&value_,cudaStreamNonBlocking),"create test stream");}
    ~Stream(){if(value_){cudaStreamSynchronize(value_);cudaStreamDestroy(value_);}}
    Stream(const Stream&)=delete;Stream& operator=(const Stream&)=delete;
    [[nodiscard]] cudaStream_t get()const noexcept{return value_;}
private:cudaStream_t value_=nullptr;
};
class Buffer {
public:
    Buffer(std::size_t bytes,cudaStream_t stream):stream_(stream){check(cudaMalloc(&data_,bytes),"allocate test device buffer");}
    ~Buffer(){if(data_){cudaStreamSynchronize(stream_);cudaFree(data_);}}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    [[nodiscard]] void* data()const noexcept{return data_;}
private:void* data_=nullptr;cudaStream_t stream_;
};
class Pinned {
public:
    Pinned(std::size_t bytes,cudaStream_t stream):stream_(stream){check(cudaMallocHost(&data_,bytes),"allocate pinned readback");}
    ~Pinned(){if(data_){cudaStreamSynchronize(stream_);cudaFreeHost(data_);}}
    Pinned(const Pinned&)=delete;Pinned& operator=(const Pinned&)=delete;
    [[nodiscard]] void* data()const noexcept{return data_;}
private:void* data_=nullptr;cudaStream_t stream_;
};
class Drain {
public:explicit Drain(cudaStream_t stream):stream_(stream){}~Drain(){cudaStreamSynchronize(stream_);}
    Drain(const Drain&)=delete;Drain& operator=(const Drain&)=delete;
private:cudaStream_t stream_;
};
std::uint16_t bits(std::size_t history,std::size_t layer,std::size_t kv,std::size_t token,std::size_t element){
    constexpr std::array<std::uint16_t,8> special{0,0x8000,1,0xFFFF,0x7F80,0xFF80,0x7FC1,0x3F80};
    if(token==0)return special[(history+layer+kv+element)%special.size()];
    return static_cast<std::uint16_t>(history*3907+layer*733+kv*16001+token*31+element);
}
struct Pattern {std::vector<std::uint16_t> k,v;};
Pattern pattern(std::size_t layer,std::size_t start,std::size_t length,std::size_t history){
    Pattern value{std::vector<std::uint16_t>(length*width),std::vector<std::uint16_t>(length*width)};
    for(std::size_t t=0;t<length;++t)for(std::size_t e=0;e<width;++e){
        value.k[t*width+e]=bits(history,layer,0,start+t,e);value.v[t*width+e]=bits(history,layer,1,start+t,e);
    }
    return value;
}
void enqueue(KVCachePagedCuda& cache,std::size_t layer,SeqId id,Pos start,const Pattern& host,Buffer& k,Buffer& v){
    const auto bytes=host.k.size()*sizeof(std::uint16_t);
    check(cudaMemcpyAsync(k.data(),host.k.data(),bytes,cudaMemcpyHostToDevice,cache.stream()),"stage K bits");
    check(cudaMemcpyAsync(v.data(),host.v.data(),bytes,cudaMemcpyHostToDevice,cache.stream()),"stage V bits");
    const std::int64_t shape[]{static_cast<std::int64_t>(host.k.size()/width),heads,dim};
    const Tensor kt{k.data(),DType::BF16,shape,{Backend::CUDA,0}},vt{v.data(),DType::BF16,shape,{Backend::CUDA,0}};
    cache.layer(layer).append(id,start,kt,vt);
}
void append(KVCachePagedCuda& cache,std::size_t layer,SeqId id,Pos start,std::size_t count,std::size_t history,Buffer& k,Buffer& v){
    const auto host=pattern(layer,static_cast<std::size_t>(start),count,history);Drain drain(cache.stream());
    enqueue(cache,layer,id,start,host,k,v);cache.synchronize();
}
void append_all(KVCachePagedCuda& cache,SeqId id,Pos start,std::size_t count,std::size_t history,Buffer& k,Buffer& v){
    for(std::size_t layer=0;layer<cache.layers();++layer)append(cache,layer,id,start,count,history,k,v);
}
void check_contents(KVCachePagedCuda& cache,SeqId id,std::size_t length,std::size_t prefix,std::size_t history,
                    std::size_t tail_history,Buffer& k,Buffer& v){
    Pattern host{std::vector<std::uint16_t>(length*width),std::vector<std::uint16_t>(length*width)};Drain drain(cache.stream());
    const std::int64_t shape[]{static_cast<std::int64_t>(length),heads,dim};
    Tensor kt{k.data(),DType::BF16,shape,{Backend::CUDA,0}},vt{v.data(),DType::BF16,shape,{Backend::CUDA,0}};
    for(std::size_t layer=0;layer<cache.layers();++layer){
        cache.layer(layer).gather(id,static_cast<Pos>(length),kt,vt);
        check(cudaMemcpyAsync(host.k.data(),k.data(),host.k.size()*sizeof(std::uint16_t),cudaMemcpyDeviceToHost,cache.stream()),"read K bits");
        check(cudaMemcpyAsync(host.v.data(),v.data(),host.v.size()*sizeof(std::uint16_t),cudaMemcpyDeviceToHost,cache.stream()),"read V bits");
        cache.synchronize();
        for(std::size_t t=0;t<length;++t)for(std::size_t e=0;e<width;++e){
            const auto identity=t<prefix?history:tail_history;
            require(host.k[t*width+e]==bits(identity,layer,0,t,e)&&host.v[t*width+e]==bits(identity,layer,1,t,e),
                    "shared CUDA prefix/tail raw bits differ");
        }
    }
}

void full_group_sync_and_fanout(){
    Stream stream;const auto bytes=48*width*sizeof(std::uint16_t);
    Buffer k(bytes,stream.get()),v(bytes,stream.get()),ok(bytes,stream.get()),ov(bytes,stream.get()),marker(4,stream.get());
    Pinned result(4,stream.get());KVCachePagedCuda cache(28,heads,dim,3,48,6,DType::BF16,0,stream.get());
    cache.prepare_sequence(1,48);require(cache.layer(0).block_size()==16,"default CUDA block size changed");
    for(std::size_t layer=0;layer<27;++layer)append(cache,layer,1,0,32,1,k,v);
    const auto ids=cache.block_ids(1);require(ids==std::vector<BlockId>({0,1}),"prefix fixture blocks differ");
    expect_error<std::logic_error>([&]{cache.layer(0).retain_blocks(ids);},"Group missing a layer was retained");
    append(cache,27,1,0,31,1,k,v);
    expect_error<std::logic_error>([&]{cache.layer(5).retain_blocks(ids);},"partial final layer was retained");
    expect_error<std::logic_error>([&]{cache.layer(6).release_blocks(std::span<const BlockId>(ids).first(1));},"failed retain partially acquired references");
    // Keep the final host source alive; no external sync between append and retain.
    const auto last=pattern(27,31,1,1);Drain drain(stream.get());
    enqueue(cache,27,1,31,last,k,v);
    *static_cast<std::uint32_t*>(result.data())=0;
    check(cudaMemsetAsync(marker.data(),0x5A,4,stream.get()),"queue retain marker");
    check(cudaMemcpyAsync(result.data(),marker.data(),4,cudaMemcpyDeviceToHost,stream.get()),"queue retain readback");
    cache.layer(9).retain_blocks(ids);
    check(cudaStreamQuery(stream.get()),"retain must synchronize the Group stream");
    require(*static_cast<std::uint32_t*>(result.data())==0x5A5A5A5AU,"retain returned before queued readback completed");
    cache.layer(17).retain_blocks(ids);cache.release_sequence(1);
    require(cache.free_blocks()==4,"donor release freed retained prefix");
    cache.prepare_sequence(2,48);cache.prepare_sequence(3,48);
    *static_cast<std::uint32_t*>(result.data())=0;
    check(cudaMemsetAsync(marker.data(),0xA6,4,stream.get()),"queue bind marker");
    check(cudaMemcpyAsync(result.data(),marker.data(),4,cudaMemcpyDeviceToHost,stream.get()),"queue bind readback");
    cache.bind_prefix(2,ids);
    check(cudaStreamQuery(stream.get()),"bind must synchronize the Group stream");
    require(*static_cast<std::uint32_t*>(result.data())==0xA6A6A6A6U,"bind returned before queued readback completed");
    cache.bind_prefix(3,ids);
    require(cache.block_ids(2)==ids&&cache.block_ids(3)==ids&&cache.free_blocks()==4,"bind fanout allocated or changed prefix");
    expect_error<std::logic_error>([&]{cache.layer(0).release_blocks(ids);},"external release stole bound sequence owners");
    check_contents(cache,2,32,32,1,1,ok,ov);check_contents(cache,3,32,32,1,1,ok,ov);
    const std::int64_t one[]{1,heads,dim};const Tensor tk{k.data(),DType::BF16,one,{Backend::CUDA,0}},tv{v.data(),DType::BF16,one,{Backend::CUDA,0}};
    expect_error<std::invalid_argument>([&]{cache.layer(0).append(2,31,tk,tv);},"bound prefix allowed overwrite");
    append_all(cache,2,32,16,2,k,v);append_all(cache,3,32,16,3,k,v);
    require(cache.block_ids(2).back()!=cache.block_ids(3).back()&&cache.free_blocks()==2,"recipient tails not exclusive");
    check_contents(cache,2,48,32,1,2,ok,ov);check_contents(cache,3,48,32,1,3,ok,ov);
    cache.release_sequence(2);require(cache.free_blocks()==3,"first recipient release reclaimed shared pages");
    check_contents(cache,3,48,32,1,3,ok,ov);cache.release_sequence(3);
    require(cache.free_blocks()==6,"fanout leaked physical blocks");
    std::cout<<"CUDA 28-layer BF16 completion, retain synchronization, donor release and independent tails passed\n";
}

void validation_and_partial_tail(){
    Stream stream;Buffer k(12*width*2,stream.get()),v(12*width*2,stream.get()),ok(12*width*2,stream.get()),ov(12*width*2,stream.get());
    KVCachePagedCuda cache(2,heads,dim,6,12,10,DType::BF16,0,stream.get(),4);
    cache.prepare_sequence(10,12);cache.prepare_sequence(11,8);
    append_all(cache,10,0,6,10,k,v);const auto a=cache.block_ids(10);const auto first=std::span<const BlockId>(a).first(1);
    expect_error<std::logic_error>([&]{cache.layer(0).retain_blocks(a);},"incomplete tail retained");
    expect_error<std::logic_error>([&]{cache.layer(1).release_blocks(first);},"partial-list retain changed first reference");
    const std::array<BlockId,2> invalid{a[0],999},duplicate{a[0],a[0]};
    expect_error<std::out_of_range>([&]{cache.layer(0).retain_blocks(invalid);},"invalid retain list accepted");
    expect_error<std::logic_error>([&]{cache.layer(1).release_blocks(first);},"invalid retain partially acquired first reference");
    cache.layer(1).retain_blocks(first);append_all(cache,10,6,2,10,k,v);append_all(cache,10,8,4,10,k,v);
    cache.layer(0).release_blocks(first); // Sharing an early block did not freeze donor's exclusive tail.
    append_all(cache,11,0,8,11,k,v);const auto b=cache.block_ids(11);
    cache.layer(0).retain_blocks(a);cache.layer(1).retain_blocks(b);
    cache.prepare_sequence(20,8);cache.prepare_sequence(21,3);cache.prepare_sequence(22,8);
    append_all(cache,22,0,4,22,k,v);const auto free=cache.free_blocks();
    expect_error<std::invalid_argument>([&]{cache.layer(0).retain_blocks(duplicate);},"duplicate retain accepted");
    expect_error<std::invalid_argument>([&]{cache.layer(1).release_blocks(duplicate);},"duplicate release accepted");
    expect_error<std::out_of_range>([&]{cache.layer(1).release_blocks(invalid);},"invalid release list accepted");
    const std::array<BlockId,1> suffix{a[1]};const std::array<BlockId,2> reversed{a[1],a[0]},mixed{a[0],b[1]};
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(20,duplicate);},"duplicate bind accepted");
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(20,suffix);},"suffix-only bind accepted");
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(20,reversed);},"reordered bind accepted");
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(20,mixed);},"mixed-history bind accepted");
    expect_error<std::out_of_range>([&]{cache.bind_prefix(20,invalid);},"invalid block bind accepted");
    expect_error<std::length_error>([&]{cache.bind_prefix(21,a);},"overcapacity bind accepted");
    expect_error<std::logic_error>([&]{cache.bind_prefix(22,first);},"nonempty target bind accepted");
    require(cache.block_ids(20).empty()&&cache.block_ids(21).empty()&&cache.free_blocks()==free,"failed ownership operation changed pool or target");
    cache.bind_prefix(20,a);cache.release_sequence(10);check_contents(cache,20,8,8,10,10,ok,ov);
    require(cache.free_blocks()==free+1,"donor's unshared third block did not recycle");
    expect_error<std::logic_error>([&]{cache.layer(0).release_blocks(a);},"binding did not consume retained references");
    cache.layer(0).release_blocks(b);cache.release_sequence(11);cache.release_sequence(22);cache.release_sequence(20);
    const auto empty=std::span<const BlockId>{};cache.layer(0).retain_blocks(empty);cache.layer(1).release_blocks(empty);cache.bind_prefix(21,empty);
    cache.release_sequence(21);require(cache.free_blocks()==10,"validation fixture leaked blocks");
    std::cout<<"CUDA retain/release/bind whole-list validation, partial tails and empty spans passed\n";
}

void external_release_flush_and_reuse(){
    Stream stream;constexpr std::size_t length=8,bytes=length*width*sizeof(std::uint16_t);
    Buffer k(bytes,stream.get()),v(bytes,stream.get()),ok(bytes,stream.get()),ov(bytes,stream.get());
    Pinned host_k(bytes,stream.get()),host_v(bytes,stream.get());KVCachePagedCuda cache(2,heads,dim,1,length,2,DType::BF16,0,stream.get(),4);
    cache.prepare_sequence(1,length);append_all(cache,1,0,length,7,k,v);const auto ids=cache.block_ids(1);cache.layer(1).retain_blocks(ids);
    const std::int64_t shape[]{length,heads,dim};Tensor kt{ok.data(),DType::BF16,shape,{Backend::CUDA,0}},vt{ov.data(),DType::BF16,shape,{Backend::CUDA,0}};
    cache.layer(1).gather(1,length,kt,vt);cache.release_sequence(1); // Retained pages outlive the donor; release drains the gather.
    require(cache.free_blocks()==0,"external-only pages were freed with donor");
    check(cudaMemcpyAsync(host_k.data(),ok.data(),bytes,cudaMemcpyDeviceToHost,stream.get()),"queue final external K readback");
    check(cudaMemcpyAsync(host_v.data(),ov.data(),bytes,cudaMemcpyDeviceToHost,stream.get()),"queue final external V readback");
    cache.layer(0).release_blocks(ids);
    check(cudaStreamQuery(stream.get()),"last external release must finish pending stream work");
    require(cache.free_blocks()==2,"last external release did not reclaim pages");
    for(std::size_t t=0;t<length;++t)for(std::size_t e=0;e<width;++e)
        require(static_cast<std::uint16_t*>(host_k.data())[t*width+e]==bits(7,1,0,t,e)&&static_cast<std::uint16_t*>(host_v.data())[t*width+e]==bits(7,1,1,t,e),"external release returned before DtoH completed");
    cache.prepare_sequence(2,length);append_all(cache,2,0,length,8,k,v);check_contents(cache,2,length,length,8,8,ok,ov);
    for(std::size_t t=0;t<length;++t)for(std::size_t e=0;e<width;++e)
        require(static_cast<std::uint16_t*>(host_k.data())[t*width+e]==bits(7,1,0,t,e),"physical reuse changed completed host readback");
    cache.release_sequence(2);require(cache.free_blocks()==2,"reused external-only pool leaked");
    std::cout<<"CUDA last external release synchronizes readback before immediate page reuse\n";
}

void recycled_parent_identity(){
    Stream stream;Buffer k(8*width*2,stream.get()),v(8*width*2,stream.get()),ok(8*width*2,stream.get()),ov(8*width*2,stream.get());
    KVCachePagedCuda cache(2,heads,dim,4,8,2,DType::BF16,0,stream.get(),4);
    cache.prepare_sequence(30,8);append_all(cache,30,0,8,30,k,v);const auto old=cache.block_ids(30);
    const std::array<BlockId,1> child{old[1]};cache.layer(0).retain_blocks(child);cache.release_sequence(30);
    cache.prepare_sequence(31,4);append_all(cache,31,0,4,31,k,v);const auto root=cache.block_ids(31);
    require(root==std::vector<BlockId>{old[0]},"ABA fixture did not recycle parent physical ID");
    cache.layer(1).retain_blocks(root);cache.prepare_sequence(32,8);const std::array<BlockId,2> forged{root[0],old[1]};
    expect_error<std::invalid_argument>([&]{cache.bind_prefix(32,forged);},"new parent physical ID forged old history");
    require(cache.block_ids(32).empty()&&cache.free_blocks()==0,"ABA rejection changed ownership");
    cache.bind_prefix(32,root);cache.release_sequence(31);check_contents(cache,32,4,4,31,31,ok,ov);
    cache.layer(0).release_blocks(child);cache.release_sequence(32);require(cache.free_blocks()==2,"ABA fixture leaked references");
    std::cout<<"CUDA prefix bind rejects a recycled physical parent ID with an old child\n";
}
}
int main(){
    try{full_group_sync_and_fanout();validation_and_partial_tail();external_release_flush_and_reuse();recycled_parent_identity();
        std::cout<<"CUDA paged prefix reference/bind tests passed\n";
    }catch(const std::exception& error){std::cerr<<"CUDA prefix reference/bind test failed: "<<error.what()<<'\n';return 1;}
}
