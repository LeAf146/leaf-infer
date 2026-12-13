#include "qwen3_executor_cuda.h"
#include "kv_cache_cuda.h"
#include "kv_cache_paged_cuda.h"
#include "sampler_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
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
template<class Error,class F> void expect_error(F&& action,const char* message){
    try{std::forward<F>(action)();}catch(const Error&){return;}
    throw std::runtime_error(message);
}
class Stream {
public:
    Stream(){check(cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking),"create paged-model stream");}
    ~Stream(){if(stream_){cudaStreamSynchronize(stream_);cudaStreamDestroy(stream_);}}
    Stream(const Stream&)=delete;Stream& operator=(const Stream&)=delete;
    [[nodiscard]] cudaStream_t get()const noexcept{return stream_;}
private:cudaStream_t stream_=nullptr;
};
class Buffer {
public:
    Buffer(std::size_t bytes,cudaStream_t stream):stream_(stream){check(cudaMalloc(&data_,bytes),"allocate paged-model buffer");}
    ~Buffer(){if(data_){cudaStreamSynchronize(stream_);cudaFree(data_);}}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    [[nodiscard]] void* data()const noexcept{return data_;}
private:void* data_=nullptr;cudaStream_t stream_;
};
class DrainOnExit {
public:
    explicit DrainOnExit(cudaStream_t stream):stream_(stream){}
    ~DrainOnExit(){cudaStreamSynchronize(stream_);}
    DrainOnExit(const DrainOnExit&)=delete;DrainOnExit& operator=(const DrainOnExit&)=delete;
private:cudaStream_t stream_;
};
Batch one_batch(SeqId id,Pos position,std::int32_t length,bool prefill,bool sample){
    Batch batch;batch.seq_ids={id};batch.token_positions={position};
    batch.scheduled_len={length};batch.is_prefill={static_cast<std::uint8_t>(prefill)};
    batch.sample_logits={static_cast<std::uint8_t>(sample)};return batch;
}
struct Snapshot {std::vector<float> logits;TokenId next=-1;};
}

int main(int argc,char** argv){
    using namespace leaf;
    if(argc!=2)return 2;
    try{
        check(cudaSetDevice(0),"select GPU 0");
        const std::filesystem::path directory(argv[1]);
        const auto config=load_qwen3_config(directory);
        const auto tokenizer=Tokenizer::load(directory/"tokenizer.json",config.vocab_size);
        const auto seed=tokenizer.encode("Hello."),hi=tokenizer.encode("Hi.");
        require(!seed.empty()&&hi.size()==2&&config.num_hidden_layers==28,"unexpected Qwen3 test fixture");
        std::vector<TokenId> prompt(17);
        for(std::size_t i=0;i<prompt.size();++i)prompt[i]=seed[i%seed.size()]; // IDs, not decoded text, are authoritative.
        const MappedModelWeights host(directory/"model.safetensors",config);
        Stream stream;
        const CudaModelWeights weights(host.weights(),0,stream.get());
        cuda::BlasContext blas(stream.get());
        constexpr std::size_t capacity=32;
        {
            KVCachePagedCuda wrong_heads(1,1,config.head_dim,1,capacity,1,DType::BF16,0,stream.get());
            expect_error<std::invalid_argument>([&]{
                CudaQwen3Layer invalid(config,weights.weights().layers.front(),0,wrong_heads,blas,capacity);
            },"Layer accepted incompatible KV heads");
            require(wrong_heads.free_blocks()==1,"metadata rejection consumed physical KV blocks");
        }
        {
            Stream other;
            KVCachePagedCuda wrong_stream(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,
                                          1,capacity,1,DType::BF16,0,other.get());
            expect_error<std::invalid_argument>([&]{
                CudaQwen3Executor invalid(config,weights.weights(),wrong_stream,blas,capacity);
            },"Executor accepted a KV Group on a different stream");
        }
        KVCachePagedCuda paged_kv(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,
                                 2,capacity,4,DType::BF16,0,stream.get());
        KVCacheCuda contiguous_kv(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,
                                 2,capacity,DType::BF16,0,stream.get());
        for(const auto id:{SeqId{1},SeqId{2}}){paged_kv.prepare_sequence(id,capacity);contiguous_kv.prepare_sequence(id,capacity);}
        CudaQwen3Executor paged(config,weights.weights(),paged_kv,blas,capacity);
        CudaQwen3Executor contiguous(config,weights.weights(),contiguous_kv,blas,capacity);
        const auto vocab=static_cast<std::size_t>(config.vocab_size),row_bytes=vocab*sizeof(float);
        Buffer ids(2*capacity*sizeof(TokenId),stream.get());
        Buffer paged_logits(2*row_bytes,stream.get()),contiguous_logits(2*row_bytes,stream.get());
        Buffer paged_samples(2*sizeof(TokenId),stream.get()),contiguous_samples(2*sizeof(TokenId),stream.get());
        float maximum=0;std::size_t compared_rows=0;
        const auto run_pair=[&](const Batch& batch,const std::vector<std::vector<TokenId>>& tokens,const char* label){
            const auto count=batch.seq_ids.size();
            require(count==tokens.size()&&count>0&&count<=2,"invalid paired test batch");
            std::vector<Snapshot> result(count),reference(count);
            DrainOnExit drain(stream.get());
            std::array<std::array<std::int64_t,1>,2> id_shapes{};
            const std::int64_t logits_shape[]{1,config.vocab_size},sample_shape[]{1};
            std::array<Tensor,2> inputs{},p_rows{},c_rows{};
            for(std::size_t row=0;row<count;++row){
                require(!tokens[row].empty()&&tokens[row].size()<=capacity,"invalid paired input length");
                auto* input=static_cast<std::byte*>(ids.data())+row*capacity*sizeof(TokenId);
                check(cudaMemcpyAsync(input,tokens[row].data(),tokens[row].size()*sizeof(TokenId),
                                      cudaMemcpyHostToDevice,stream.get()),"copy paired token IDs");
                id_shapes[row][0]=static_cast<std::int64_t>(tokens[row].size());
                inputs[row]={input,DType::I32,id_shapes[row],{Backend::CUDA,0}};
                if(batch.sample_logits[row]){
                    p_rows[row]={static_cast<std::byte*>(paged_logits.data())+row*row_bytes,DType::F32,logits_shape,{Backend::CUDA,0}};
                    c_rows[row]={static_cast<std::byte*>(contiguous_logits.data())+row*row_bytes,DType::F32,logits_shape,{Backend::CUDA,0}};
                }
            }
            // Both layouts execute identical query/chunk shapes, isolating KV layout from BF16 GEMM shape effects.
            paged.forward_batch(batch,std::span<const Tensor>(inputs.data(),count),std::span<Tensor>(p_rows.data(),count));
            contiguous.forward_batch(batch,std::span<const Tensor>(inputs.data(),count),std::span<Tensor>(c_rows.data(),count));
            for(std::size_t row=0;row<count;++row){
                if(!batch.sample_logits[row])continue;
                result[row].logits.resize(vocab);reference[row].logits.resize(vocab);
                Tensor ps{static_cast<std::byte*>(paged_samples.data())+row*sizeof(TokenId),DType::I32,sample_shape,{Backend::CUDA,0}};
                Tensor cs{static_cast<std::byte*>(contiguous_samples.data())+row*sizeof(TokenId),DType::I32,sample_shape,{Backend::CUDA,0}};
                cuda::greedy(p_rows[row],ps,stream.get());cuda::greedy(c_rows[row],cs,stream.get());
                check(cudaMemcpyAsync(result[row].logits.data(),p_rows[row].data,row_bytes,cudaMemcpyDeviceToHost,stream.get()),"read paged logits");
                check(cudaMemcpyAsync(reference[row].logits.data(),c_rows[row].data,row_bytes,cudaMemcpyDeviceToHost,stream.get()),"read contiguous logits");
                check(cudaMemcpyAsync(&result[row].next,ps.data,sizeof(TokenId),cudaMemcpyDeviceToHost,stream.get()),"read paged greedy");
                check(cudaMemcpyAsync(&reference[row].next,cs.data,sizeof(TokenId),cudaMemcpyDeviceToHost,stream.get()),"read contiguous greedy");
            }
            check(cudaStreamSynchronize(stream.get()),"complete paired model forward");
            for(std::size_t row=0;row<count;++row){
                if(!batch.sample_logits[row])continue;
                float error=0;
                for(std::size_t i=0;i<vocab;++i){
                    const auto a=result[row].logits[i],b=reference[row].logits[i];
                    require(std::isfinite(a)&&std::isfinite(b),"nonfinite paged/contiguous model logits");
                    error=std::max(error,std::abs(a-b));
                }
                require(error<=1e-5F,"paged model logits differ from identical-shape contiguous reference");
                require(result[row].next==reference[row].next,"paged model changed CUDA greedy token");
                const auto argmax=static_cast<TokenId>(std::ranges::max_element(reference[row].logits)-reference[row].logits.begin());
                require(result[row].next==argmax,"CUDA greedy differs from reference logit argmax");
                maximum=std::max(maximum,error);++compared_rows;
                std::cout<<label<<" seq="<<batch.seq_ids[row]<<" max_abs="<<error<<" greedy="<<result[row].next<<'\n';
            }
            return result;
        };
        const std::vector<TokenId> first_chunk(prompt.begin(),prompt.begin()+15),last_chunk(prompt.begin()+15,prompt.end());
        (void)run_pair(one_batch(1,0,15,true,false),{first_chunk},"intermediate-prefill");
        require(paged_kv.block_ids(1)==std::vector<BlockId>{0},"first prefill did not claim physical block 0");
        const auto short_baseline=run_pair(one_batch(2,0,2,true,true),{hi},"short-prefill").front();
        require(paged_kv.block_ids(2)==std::vector<BlockId>{1},"interleaved short sequence did not claim block 1");
        auto next=run_pair(one_batch(1,15,2,true,true),{last_chunk},"final-prefill").front().next;
        require(paged_kv.block_ids(1)==std::vector<BlockId>({0,2})&&paged_kv.free_blocks()==1,"long prompt did not force fragmented {0,2} mapping");
        for(std::size_t layer=0;layer<28;++layer)
            require(paged_kv.layer(layer).num_blocks(1)==2&&paged_kv.layer(layer).num_blocks(2)==1,"Group block mapping differs across layers");
        for(Pos step=0;step<4;++step){
            if(step==0){
                Batch mixed;mixed.seq_ids={1,2};mixed.token_positions={17,2};mixed.is_prefill={0,0};
                mixed.sample_logits={1,1};mixed.scheduled_len={1,1};
                next=run_pair(mixed,{{next},{short_baseline.next}},"mixed-decode").front().next;
            }else{
                next=run_pair(one_batch(1,17+step,1,false,true),{{next}},"decode").front().next;
            }
        }
        // Last layer KV is an additional exact byte-level check of full-model writes.
        constexpr Pos visible=21;
        const auto kv_elements=static_cast<std::size_t>(visible)*config.num_key_value_heads*config.head_dim;
        const auto kv_bytes=kv_elements*sizeof(std::uint16_t);
        Buffer paged_kv_out(2*kv_bytes,stream.get()),contiguous_kv_out(2*kv_bytes,stream.get());
        std::vector<std::uint16_t> paged_bits(2*kv_elements),contiguous_bits(paged_bits.size());
        DrainOnExit kv_drain(stream.get());
        const std::int64_t kv_shape[]{visible,config.num_key_value_heads,config.head_dim};
        Tensor pk{paged_kv_out.data(),DType::BF16,kv_shape,{Backend::CUDA,0}};
        Tensor pv{static_cast<std::byte*>(paged_kv_out.data())+kv_bytes,DType::BF16,kv_shape,{Backend::CUDA,0}};
        Tensor ck{contiguous_kv_out.data(),DType::BF16,kv_shape,{Backend::CUDA,0}};
        Tensor cv{static_cast<std::byte*>(contiguous_kv_out.data())+kv_bytes,DType::BF16,kv_shape,{Backend::CUDA,0}};
        paged_kv.layer(27).gather(1,visible,pk,pv);contiguous_kv.layer(27).gather(1,visible,ck,cv);
        check(cudaMemcpyAsync(paged_bits.data(),paged_kv_out.data(),2*kv_bytes,cudaMemcpyDeviceToHost,stream.get()),"read last-layer paged KV");
        check(cudaMemcpyAsync(contiguous_bits.data(),contiguous_kv_out.data(),2*kv_bytes,cudaMemcpyDeviceToHost,stream.get()),"read last-layer contiguous KV");
        check(cudaStreamSynchronize(stream.get()),"finish last-layer KV parity");
        require(paged_bits==contiguous_bits,"last-layer full-model KV bytes differ across layouts");
        for(const auto id:{SeqId{2},SeqId{1}}){paged_kv.release_sequence(id);contiguous_kv.release_sequence(id);}
        require(paged_kv.free_blocks()==4,"full-model release leaked paged blocks");
        paged_kv.prepare_sequence(1,capacity);contiguous_kv.prepare_sequence(1,capacity);
        require(paged_kv.block_ids(1).empty()&&paged_kv.layer(27).num_blocks(1)==0,"reprepared ID retained stale mapping");
        const std::int64_t one_kv_shape[]{1,config.num_key_value_heads,config.head_dim};
        pk.shape=one_kv_shape;pv.shape=one_kv_shape;ck.shape=one_kv_shape;cv.shape=one_kv_shape;
        expect_error<std::invalid_argument>([&]{paged_kv.layer(27).gather(1,1,pk,pv);},"recycled paged ID exposed stale KV");
        expect_error<std::invalid_argument>([&]{contiguous_kv.layer(27).gather(1,1,ck,cv);},"recycled contiguous ID exposed stale KV");
        const auto reused=run_pair(one_batch(1,0,2,true,true),{hi},"reused-ID-prefill").front();
        float reuse_error=0;
        for(std::size_t i=0;i<vocab;++i)reuse_error=std::max(reuse_error,std::abs(reused.logits[i]-short_baseline.logits[i]));
        require(reuse_error<=1e-5F&&reused.next==short_baseline.next,"ID reuse changed short-prompt logits or greedy token");
        paged_kv.release_sequence(1);contiguous_kv.release_sequence(1);
        require(paged_kv.free_blocks()==4,"reused full-model sequence leaked blocks");

        // Compute one full 16-token prefix in both layouts, then reuse the paged
        // copy through retain -> donor release -> bind without recomputing it.
        paged_kv.prepare_sequence(1,capacity);contiguous_kv.prepare_sequence(1,capacity);
        const std::vector<TokenId> reusable_prompt_prefix(prompt.begin(),prompt.begin()+16);
        (void)run_pair(one_batch(1,0,16,true,false),{reusable_prompt_prefix},"shared-prefix-source");
        const auto retained_prefix=paged_kv.block_ids(1);
        require(retained_prefix.size()==1,"shared prefix fixture must contain one full block");
        paged_kv.layer(27).retain_blocks(retained_prefix);
        paged_kv.release_sequence(1);
        require(paged_kv.free_blocks()==3,"retained prefix was freed with donor sequence");
        paged_kv.prepare_sequence(1,capacity);
        paged_kv.bind_prefix(1,retained_prefix);
        expect_error<std::logic_error>([&]{paged_kv.layer(0).release_blocks(retained_prefix);},
                                       "bind did not consume external prefix reference");
        auto shared_next=run_pair(one_batch(1,16,1,true,true),{{prompt[16]}},"bound-prefix-final-token").front().next;
        for(Pos step=0;step<4;++step)
            shared_next=run_pair(one_batch(1,17+step,1,false,true),{{shared_next}},"bound-prefix-decode").front().next;
        pk.shape=kv_shape;pv.shape=kv_shape;ck.shape=kv_shape;cv.shape=kv_shape;
        paged_kv.layer(27).gather(1,visible,pk,pv);contiguous_kv.layer(27).gather(1,visible,ck,cv);
        check(cudaMemcpyAsync(paged_bits.data(),paged_kv_out.data(),2*kv_bytes,cudaMemcpyDeviceToHost,stream.get()),"read bound-prefix last-layer KV");
        check(cudaMemcpyAsync(contiguous_bits.data(),contiguous_kv_out.data(),2*kv_bytes,cudaMemcpyDeviceToHost,stream.get()),"read recomputed last-layer KV");
        paged_kv.synchronize();
        require(paged_bits==contiguous_bits,"bound-prefix last-layer KV differs from recomputed prefix");
        paged_kv.release_sequence(1);contiguous_kv.release_sequence(1);
        require(paged_kv.free_blocks()==4,"shared-prefix sequence leaked Group references");
        std::cout<<"Qwen3 paged/contiguous parity passed rows="<<compared_rows<<" max_abs="<<maximum
                 <<" reuse_max_abs="<<reuse_error<<" last_layer_KV=byte_equal decode_steps=4 bound_prefix_rows=5\n";
    }catch(const std::exception& error){std::cerr<<"Qwen3 paged CUDA test failed: "<<error.what()<<'\n';return 1;}
}
