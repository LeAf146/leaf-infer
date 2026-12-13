#include "kv_cache_cuda.h"
#include "kv_cache_prefix_cuda.h"
#include "qwen3_executor_cuda.h"
#include "sampler_cuda.h"
#include "scheduler_continuous.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace leaf;
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class Error,class F>void expect_error(F&& action,const char* message){
    try{std::forward<F>(action)();}catch(const Error&){return;}
    throw std::runtime_error(message);
}
class Stream {
public:
    Stream(){check(cudaSetDevice(0),"select GPU");check(cudaStreamCreateWithFlags(&value_,cudaStreamNonBlocking),"create stream");}
    ~Stream(){if(value_){cudaStreamSynchronize(value_);cudaStreamDestroy(value_);}}
    Stream(const Stream&)=delete;Stream& operator=(const Stream&)=delete;
    cudaStream_t get()const noexcept{return value_;}
private:cudaStream_t value_=nullptr;
};
class Buffer {
public:
    Buffer(std::size_t bytes,cudaStream_t stream,bool pinned=false):stream_(stream),pinned_(pinned){
        if(pinned_)check(cudaMallocHost(&data_,bytes),"allocate pinned buffer");
        else check(cudaMalloc(&data_,bytes),"allocate device buffer");
    }
    ~Buffer(){if(data_){cudaStreamSynchronize(stream_);if(pinned_)cudaFreeHost(data_);else cudaFree(data_);}}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    void* data()const noexcept{return data_;}
private:void* data_=nullptr;cudaStream_t stream_;bool pinned_;
};
class Drain {
public:explicit Drain(cudaStream_t stream):stream_(stream){}~Drain(){cudaStreamSynchronize(stream_);}
    Drain(const Drain&)=delete;Drain& operator=(const Drain&)=delete;
private:cudaStream_t stream_;
};
Batch batch(SeqId id,Pos position,std::size_t length,bool prefill,bool sample){
    Batch result;result.seq_ids={id};result.token_positions={position};result.is_prefill={static_cast<std::uint8_t>(prefill)};
    result.sample_logits={static_cast<std::uint8_t>(sample)};result.scheduled_len={static_cast<std::int32_t>(length)};return result;
}
std::uint16_t tag(std::size_t layer,std::size_t kv,std::size_t token,std::size_t element,std::size_t history){
    return static_cast<std::uint16_t>(history*700+layer*100+kv*4096+token*4+element);
}
void publication_completion(){
    Stream stream;
    KVCachePagedWithPrefixCuda cache(2,2,2,2,12,4,2,"completion-layout",DType::BF16,0,stream.get(),4);
    Buffer k(12*4*2,stream.get()),v(12*4*2,stream.get()),ok(12*4*2,stream.get()),ov(12*4*2,stream.get());
    Buffer marker(4,stream.get()),readback(4,stream.get(),true);
    cache.prepare_sequence(1,8);
    const auto append_sync=[&](std::size_t layer,SeqId id,std::size_t pos,std::size_t length,std::size_t history){
        std::vector<std::uint16_t> hk(length*4),hv(hk.size());Drain drain(stream.get());
        for(std::size_t t=0;t<length;++t)for(std::size_t e=0;e<4;++e){
            hk[t*4+e]=tag(layer,0,pos+t,e,history);hv[t*4+e]=tag(layer,1,pos+t,e,history);
        }
        check(cudaMemcpyAsync(k.data(),hk.data(),hk.size()*2,cudaMemcpyHostToDevice,stream.get()),"stage K");
        check(cudaMemcpyAsync(v.data(),hv.data(),hv.size()*2,cudaMemcpyHostToDevice,stream.get()),"stage V");
        const std::int64_t shape[]{static_cast<std::int64_t>(length),2,2};
        const Tensor kt{k.data(),DType::BF16,shape,{Backend::CUDA,0}},vt{v.data(),DType::BF16,shape,{Backend::CUDA,0}};
        cache.layer(layer).append(id,static_cast<Pos>(pos),kt,vt);cache.synchronize();
    };
    const auto queue_marker=[&](int value){
        *static_cast<std::uint32_t*>(readback.data())=0;
        check(cudaMemsetAsync(marker.data(),value,4,stream.get()),"queue marker");
        check(cudaMemcpyAsync(readback.data(),marker.data(),4,cudaMemcpyDeviceToHost,stream.get()),"queue pinned marker readback");
    };
    const auto check_marker=[&](std::uint32_t value){
        check(cudaStreamQuery(stream.get()),"operation must complete its bound stream");
        require(*static_cast<const std::uint32_t*>(readback.data())==value,"operation returned before marker completion");
    };
    append_sync(0,1,0,8,1);append_sync(1,1,0,7,1);
    const std::vector<TokenId> history{10,11,12,13,14,15,16,17};
    expect_error<std::invalid_argument>([&]{cache.publish_prefix(1,history,8);},"unfinished layer published");
    require(cache.cached_blocks()==0,"failed publication changed index");
    std::array<std::uint16_t,4> last_k{},last_v{};Drain pending(stream.get());
    for(std::size_t e=0;e<4;++e){last_k[e]=tag(1,0,7,e,1);last_v[e]=tag(1,1,7,e,1);}
    check(cudaMemcpyAsync(k.data(),last_k.data(),sizeof(last_k),cudaMemcpyHostToDevice,stream.get()),"stage final K");
    check(cudaMemcpyAsync(v.data(),last_v.data(),sizeof(last_v),cudaMemcpyHostToDevice,stream.get()),"stage final V");
    const std::int64_t one[]{1,2,2};
    const Tensor last_kt{k.data(),DType::BF16,one,{Backend::CUDA,0}},last_vt{v.data(),DType::BF16,one,{Backend::CUDA,0}};
    cache.layer(1).append(1,7,last_kt,last_vt); // Deliberately no outside synchronization.
    queue_marker(0x5A);cache.publish_prefix(1,history,8);check_marker(0x5A5A5A5AU);
    queue_marker(0xA6);cache.publish_prefix(1,history,8);check_marker(0xA6A6A6A6U);
    require(cache.cached_blocks()==2,"duplicate publication added references");
    auto extended=history;extended.push_back(99);
    const auto hit=cache.layer(0).find_cached_blocks(extended,4);
    require(hit.size()==2&&cache.layer(0).find_cached_blocks(history,4).size()==1,"last-token lookup cap differs");
    expect_error<std::logic_error>([&]{cache.layer(0).release_blocks(hit);},"caller stole index references");
    cache.release_sequence(1);cache.prepare_sequence(2,12);cache.layer(1).retain_blocks(hit);cache.bind_prefix(2,hit);
    require(cache.reclaim_for(2)&&cache.cached_blocks()==2,"sufficient free pages caused unnecessary eviction");
    queue_marker(0x39);
    require(!cache.reclaim_for(3),"reclaim counted pages still owned by an active sequence as free");
    check_marker(0x39393939U);
    require(cache.cached_blocks()==0&&cache.free_blocks()==2,"eviction freed active prefix");
    for(std::size_t layer=0;layer<2;++layer)append_sync(layer,2,8,1,2);
    std::vector<std::uint16_t> hk(9*4),hv(hk.size());Drain gather_drain(stream.get());
    const std::int64_t shape[]{9,2,2};Tensor kt{ok.data(),DType::BF16,shape,{Backend::CUDA,0}},vt{ov.data(),DType::BF16,shape,{Backend::CUDA,0}};
    for(std::size_t layer=0;layer<2;++layer){
        cache.layer(layer).gather(2,9,kt,vt);
        check(cudaMemcpyAsync(hk.data(),ok.data(),hk.size()*2,cudaMemcpyDeviceToHost,stream.get()),"read bound K");
        check(cudaMemcpyAsync(hv.data(),ov.data(),hv.size()*2,cudaMemcpyDeviceToHost,stream.get()),"read bound V");cache.synchronize();
        for(std::size_t t=0;t<9;++t)for(std::size_t e=0;e<4;++e)
            require(hk[t*4+e]==tag(layer,0,t,e,t<8?1:2)&&hv[t*4+e]==tag(layer,1,t,e,t<8?1:2),"indexed prefix/tail data mismatch");
    }
    cache.release_sequence(2);require(cache.free_blocks()==4,"index lifecycle leaked pages");
    cache.prepare_sequence(3,1);queue_marker(0x7C);cache.publish_prefix(3,{},0);check_marker(0x7C7C7C7CU);cache.release_sequence(3);
    std::cout<<"CUDA Prefix first/duplicate/zero publication completion, lookup, active eviction and raw KV passed\n";
}
struct Snapshot{std::vector<float> logits;TokenId next=-1;};
void model_parity(const std::filesystem::path& directory){
    const auto config=load_qwen3_config(directory);const auto tokenizer=Tokenizer::load(directory/"tokenizer.json",config.vocab_size);
    const auto seed=tokenizer.encode("Hello.");require(!seed.empty()&&config.num_hidden_layers==28,"unexpected model fixture");
    std::vector<TokenId> prompt(33);for(std::size_t i=0;i<prompt.size();++i)prompt[i]=seed[i%seed.size()];
    const MappedModelWeights host(directory/"model.safetensors",config);
    Stream stream;const CudaModelWeights weights(host.weights(),0,stream.get());cuda::BlasContext blas(stream.get());
    constexpr std::size_t capacity=64,pool=6;
    KVCachePagedWithPrefixCuda cached(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,2,capacity,pool,2,"Qwen3-0.6B",DType::BF16,0,stream.get());
    KVCacheCuda reference(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,1,capacity,DType::BF16,0,stream.get());
    CudaQwen3Executor hot(config,weights.weights(),cached,blas,capacity),cold(config,weights.weights(),reference,blas,capacity);
    const auto vocab=static_cast<std::size_t>(config.vocab_size),logit_bytes=vocab*sizeof(float);
    Buffer ids(16*sizeof(TokenId),stream.get()),p_logits_buffer(logit_bytes,stream.get()),r_logits_buffer(logit_bytes,stream.get());
    Buffer p_sample_buffer(sizeof(TokenId),stream.get()),r_sample_buffer(sizeof(TokenId),stream.get());
    const std::int64_t logits_shape[]{1,config.vocab_size},sample_shape[]{1};
    Tensor p_logits{p_logits_buffer.data(),DType::F32,logits_shape,{Backend::CUDA,0}},r_logits{r_logits_buffer.data(),DType::F32,logits_shape,{Backend::CUDA,0}};
    Tensor p_sample{p_sample_buffer.data(),DType::I32,sample_shape,{Backend::CUDA,0}},r_sample{r_sample_buffer.data(),DType::I32,sample_shape,{Backend::CUDA,0}};
    const auto prime=[&](CudaQwen3Executor& executor,SeqId id){
        Drain drain(stream.get());
        for(std::size_t cursor=0;cursor<32;cursor+=16){
            const auto chunk=std::span<const TokenId>(prompt).subspan(cursor,16);
            check(cudaMemcpyAsync(ids.data(),chunk.data(),chunk.size_bytes(),cudaMemcpyHostToDevice,stream.get()),"stage prefix IDs");
            const std::int64_t input_shape[]{16};
            const std::array<Tensor,1> input{Tensor{ids.data(),DType::I32,input_shape,{Backend::CUDA,0}}};std::array<Tensor,1> skipped{};
            executor.forward_batch(batch(id,static_cast<Pos>(cursor),16,true,false),input,skipped);
        }
        check(cudaStreamSynchronize(stream.get()),"finish prefix priming");
    };
    require(cached.layer(0).find_cached_blocks(prompt,16).empty(),"cold index unexpectedly hit");
    require(reference.layer(0).find_cached_blocks(prompt,16).empty(),"Contiguous acquired an index");
    cached.prepare_sequence(10,capacity);prime(hot,10);cached.publish_prefix(10,std::span<const TokenId>(prompt).first(32),32);
    const auto hit=cached.layer(0).find_cached_blocks(prompt,16);
    require(hit.size()==2&&cached.cached_blocks()==2,"33-token prompt did not match 32-token prefix");
    require(cached.layer(0).find_cached_blocks(std::span<const TokenId>(prompt).first(32),16).size()==1,"32-token exact prompt failed last-token cap");
    auto wrong=prompt;wrong[0]=wrong[0]==0?1:0;
    require(cached.layer(0).find_cached_blocks(wrong,16).empty(),"equal suffix with different history matched");
    cached.release_sequence(10);require(cached.free_blocks()==pool-2,"donor release lost indexed pages");
    cached.prepare_sequence(20,capacity);cached.layer(27).retain_blocks(hit);cached.bind_prefix(20,hit);
    SchedulerContinuous scheduler(config.eos_tokens,static_cast<Pos>(capacity),1,1,16,false);
    scheduler.enqueue_cached(Request{20,prompt,5},32,16);
    require(scheduler.sequence(20).prefill_position()==32&&scheduler.sequence(20).prefill_tokens().size()==1,
            "logical cached admission did not match the bound physical prefix");
    reference.prepare_sequence(20,capacity);prime(cold,20); // Recompute the same 16+16 shapes without an index.
    cached.evict_prefixes(0);
    require(cached.cached_blocks()==0&&cached.free_blocks()==pool-2&&cached.layer(0).find_cached_blocks(prompt,16).empty(),"active prefix was invalidated by index eviction");
    float maximum=0;std::vector<TokenId> generated;std::vector<Pos> positions;
    const auto compare=[&](const Batch& work,TokenId token){
        require(work.seq_ids==std::vector<SeqId>{20}&&work.scheduled_len==std::vector<std::int32_t>{1},
                "cached scheduler returned an unexpected model Batch");
        const auto position=work.token_positions.front();
        Snapshot actual{std::vector<float>(vocab)},expected{std::vector<float>(vocab)};Drain drain(stream.get());
        check(cudaMemcpyAsync(ids.data(),&token,sizeof(token),cudaMemcpyHostToDevice,stream.get()),"stage final/decode ID");
        const std::int64_t one[]{1};const std::array<Tensor,1> inputs{Tensor{ids.data(),DType::I32,one,{Backend::CUDA,0}}};
        std::array<Tensor,1> a{p_logits},b{r_logits};
        hot.forward_batch(work,inputs,a);cold.forward_batch(work,inputs,b);
        cuda::greedy(p_logits,p_sample,stream.get());cuda::greedy(r_logits,r_sample,stream.get());
        check(cudaMemcpyAsync(actual.logits.data(),p_logits.data,logit_bytes,cudaMemcpyDeviceToHost,stream.get()),"read hot logits");
        check(cudaMemcpyAsync(expected.logits.data(),r_logits.data,logit_bytes,cudaMemcpyDeviceToHost,stream.get()),"read cold logits");
        check(cudaMemcpyAsync(&actual.next,p_sample.data,sizeof(TokenId),cudaMemcpyDeviceToHost,stream.get()),"read hot greedy");
        check(cudaMemcpyAsync(&expected.next,r_sample.data,sizeof(TokenId),cudaMemcpyDeviceToHost,stream.get()),"read cold greedy");cached.synchronize();
        float error=0;for(std::size_t i=0;i<vocab;++i){
            require(std::isfinite(actual.logits[i])&&std::isfinite(expected.logits[i]),"nonfinite indexed model logits");
            error=std::max(error,std::abs(actual.logits[i]-expected.logits[i]));
        }
        require(error<=1e-5F&&actual.next==expected.next,"indexed model differs from recomputed prefix");
        require(actual.next==static_cast<TokenId>(std::ranges::max_element(actual.logits)-actual.logits.begin()),"greedy differs from logits argmax");
        maximum=std::max(maximum,error);generated.push_back(actual.next);positions.push_back(position);
        std::cout<<"indexed position="<<position<<" max_abs="<<error<<" greedy="<<actual.next<<'\n';return actual.next;
    };
    while(scheduler.has_pending()){
        const auto work=scheduler.next_batch();
        const auto& sequence=scheduler.sequence(20);
        const auto token=work.is_prefill.front()?sequence.prefill_tokens().front():sequence.decode_input();
        const auto next=compare(work,token);
        const std::array<std::optional<TokenId>,1> sampled{next};scheduler.on_batch_done(work,sampled);
    }
    require(positions==std::vector<Pos>{32,33,34,35,36}&&scheduler.take_finished(20)==generated,
            "cached scheduler sampled or advanced positions incorrectly");
    constexpr Pos visible=37;const auto elements=static_cast<std::size_t>(visible)*config.num_key_value_heads*config.head_dim,bytes=elements*2;
    Buffer p_kv(2*bytes,stream.get()),r_kv(2*bytes,stream.get());std::vector<std::uint16_t> p_bits(2*elements),r_bits(p_bits.size());Drain drain(stream.get());
    const std::int64_t shape[]{visible,config.num_key_value_heads,config.head_dim};
    Tensor pk{p_kv.data(),DType::BF16,shape,{Backend::CUDA,0}},pv{static_cast<std::byte*>(p_kv.data())+bytes,DType::BF16,shape,{Backend::CUDA,0}};
    Tensor rk{r_kv.data(),DType::BF16,shape,{Backend::CUDA,0}},rv{static_cast<std::byte*>(r_kv.data())+bytes,DType::BF16,shape,{Backend::CUDA,0}};
    cached.layer(27).gather(20,visible,pk,pv);reference.layer(27).gather(20,visible,rk,rv);
    check(cudaMemcpyAsync(p_bits.data(),p_kv.data(),2*bytes,cudaMemcpyDeviceToHost,stream.get()),"read indexed KV");
    check(cudaMemcpyAsync(r_bits.data(),r_kv.data(),2*bytes,cudaMemcpyDeviceToHost,stream.get()),"read cold KV");cached.synchronize();
    require(p_bits==r_bits,"indexed last-layer KV differs");require(cached.free_blocks()==pool-3,"tail page accounting differs");
    cached.release_sequence(20);reference.release_sequence(20);require(cached.free_blocks()==pool,"indexed model leaked pages");
    std::cout<<"CUDA Prefix model rows="<<generated.size()<<" reused_tokens=32 max_abs="<<maximum<<" last_layer_KV=byte_equal released_free_blocks="<<cached.free_blocks()<<'\n';
}
}
int main(int argc,char** argv){
    if(argc!=2)return 2;
    try{publication_completion();model_parity(std::filesystem::path(argv[1]));}
    catch(const std::exception& error){std::cerr<<"CUDA Prefix test failed: "<<error.what()<<'\n';return 1;}
}
