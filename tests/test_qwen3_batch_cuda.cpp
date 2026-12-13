#include "qwen3_executor_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
class DeviceBuffer{
public:
    explicit DeviceBuffer(std::size_t bytes){check(cudaMalloc(&data_,bytes),"cudaMalloc batch test buffer");}
    ~DeviceBuffer(){if(data_)cudaFree(data_);}
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    [[nodiscard]] void* data()const noexcept{return data_;}
private:void* data_=nullptr;
};
}
int main(int argc,char** argv){
    if(argc!=2)return 2;
    try{
        using namespace leaf;
        check(cudaSetDevice(0),"cudaSetDevice");
        const std::filesystem::path directory(argv[1]);
        const auto config=load_qwen3_config(directory);
        const auto tokenizer=Tokenizer::load(directory/"tokenizer.json",config.vocab_size);
        const auto hello=tokenizer.encode("Hello."),hi=tokenizer.encode("Hi.");
        if(hello.empty()||hi.empty()||hello.size()>32||hi.size()>32)
            throw std::runtime_error("unexpected model tokenizer prompt");
        const MappedModelWeights host(directory/"model.safetensors",config);
        cudaStream_t stream=nullptr;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create batch stream");
        {
            const CudaModelWeights weights(host.weights(),0,stream);
            KVCacheCuda actual_kv(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,2,32,DType::BF16,0,stream);
            KVCacheCuda reference_kv(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,2,32,DType::BF16,0,stream);
            actual_kv.prepare_sequence(1,32);actual_kv.prepare_sequence(2,32);
            reference_kv.prepare_sequence(1,32);reference_kv.prepare_sequence(2,32);
            cuda::BlasContext blas(stream);
            CudaQwen3Executor actual(config,weights.weights(),actual_kv,blas,32);
            CudaQwen3Executor reference(config,weights.weights(),reference_kv,blas,32);

            DeviceBuffer hello_ids(hello.size()*sizeof(TokenId)),hi_ids(hi.size()*sizeof(TokenId));
            DeviceBuffer warm_logits(static_cast<std::size_t>(config.vocab_size)*sizeof(float));
            DeviceBuffer batch_logits(2*static_cast<std::size_t>(config.vocab_size)*sizeof(float));
            DeviceBuffer reference_logits(2*static_cast<std::size_t>(config.vocab_size)*sizeof(float));
            DeviceBuffer decode_one(sizeof(TokenId)),decode_two(sizeof(TokenId));
            check(cudaMemcpyAsync(hello_ids.data(),hello.data(),hello.size()*sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy Hello IDs");
            check(cudaMemcpyAsync(hi_ids.data(),hi.data(),hi.size()*sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy Hi IDs");
            const std::int64_t hello_shape[]{static_cast<std::int64_t>(hello.size())};
            const std::int64_t hi_shape[]{static_cast<std::int64_t>(hi.size())};
            const std::int64_t decode_shape[]{1},logits_shape[]{1,config.vocab_size};
            const Tensor hello_tensor{hello_ids.data(),DType::I32,hello_shape,{Backend::CUDA,0}};
            const Tensor hi_tensor{hi_ids.data(),DType::I32,hi_shape,{Backend::CUDA,0}};
            Tensor warm{warm_logits.data(),DType::F32,logits_shape,{Backend::CUDA,0}};
            std::vector<float> host_logits(static_cast<std::size_t>(config.vocab_size));
            auto discover_next=[&](CudaQwen3Executor& executor,SeqId id,Pos pos,const Tensor& ids){
                executor.forward_tokens(id,pos,ids,warm);
                check(cudaMemcpyAsync(host_logits.data(),warm_logits.data(),host_logits.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"copy warm logits");
                check(cudaStreamSynchronize(stream),"finish warm forward");
                return static_cast<TokenId>(std::ranges::max_element(host_logits)-host_logits.begin());
            };
            const auto first=discover_next(actual,1,0,hello_tensor);
            check(cudaMemcpyAsync(decode_one.data(),&first,sizeof(first),cudaMemcpyHostToDevice,stream),"copy first decode token");
            const Tensor first_decode{decode_one.data(),DType::I32,decode_shape,{Backend::CUDA,0}};
            const auto second=discover_next(actual,1,static_cast<Pos>(hello.size()),first_decode);
            check(cudaMemcpyAsync(decode_two.data(),&second,sizeof(second),cudaMemcpyHostToDevice,stream),"copy second decode token");
            const Tensor second_decode{decode_two.data(),DType::I32,decode_shape,{Backend::CUDA,0}};
            (void)discover_next(reference,1,0,hello_tensor);
            (void)discover_next(reference,1,static_cast<Pos>(hello.size()),first_decode);

            Batch mixed;
            mixed.seq_ids={1,2};mixed.token_positions={static_cast<Pos>(hello.size()+1),0};
            mixed.is_prefill={0,1};mixed.sample_logits={1,1};
            mixed.scheduled_len={1,static_cast<std::int32_t>(hi.size())};
            const std::int64_t one_row[]{1,config.vocab_size};
            const auto row_bytes=static_cast<std::size_t>(config.vocab_size)*sizeof(float);
            std::array<Tensor,2> actual_rows{
                Tensor{batch_logits.data(),DType::F32,one_row,{Backend::CUDA,0}},
                Tensor{static_cast<std::byte*>(batch_logits.data())+row_bytes,DType::F32,one_row,{Backend::CUDA,0}}};
            std::array<Tensor,2> reference_rows{
                Tensor{reference_logits.data(),DType::F32,one_row,{Backend::CUDA,0}},
                Tensor{static_cast<std::byte*>(reference_logits.data())+row_bytes,DType::F32,one_row,{Backend::CUDA,0}}};
            const std::array<Tensor,2> mixed_inputs{second_decode,hi_tensor};
            auto malformed=mixed;malformed.scheduled_len[1]++;
            bool rejected=false;
            try{actual.forward_batch(malformed,mixed_inputs,actual_rows);}catch(const std::invalid_argument&){rejected=true;}
            if(!rejected)throw std::runtime_error("malformed batch was not rejected during preflight");
            actual.forward_batch(mixed,mixed_inputs,actual_rows);
            reference.forward_tokens(1,mixed.token_positions[0],mixed_inputs[0],reference_rows[0]);
            reference.forward_tokens(2,mixed.token_positions[1],mixed_inputs[1],reference_rows[1]);
            std::vector<float> actual_host(2*static_cast<std::size_t>(config.vocab_size));
            std::vector<float> reference_host(actual_host.size());
            check(cudaMemcpyAsync(actual_host.data(),batch_logits.data(),actual_host.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"copy batch logits");
            check(cudaMemcpyAsync(reference_host.data(),reference_logits.data(),reference_host.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"copy serial reference logits");
            check(cudaStreamSynchronize(stream),"finish mixed eager batch");
            float mixed_error=0;
            for(std::size_t i=0;i<actual_host.size();++i){
                if(!std::isfinite(actual_host[i])||!std::isfinite(reference_host[i]))throw std::runtime_error("nonfinite mixed batch logits");
                mixed_error=std::max(mixed_error,std::abs(actual_host[i]-reference_host[i]));
            }
            if(mixed_error>1e-4F)throw std::runtime_error("mixed-stage batch differs from serial forward");
            std::cout<<"mixed eager batch rows=2 max_abs_vs_serial="<<mixed_error<<'\n';

            // Reuse sequence 2 for full-versus-chunked prefill comparison.
            actual_kv.release_sequence(2);reference_kv.release_sequence(2);
            actual_kv.prepare_sequence(2,32);reference_kv.prepare_sequence(2,32);
            std::vector<TokenId> prompt_ids(5);
            for(std::size_t i=0;i<prompt_ids.size();++i)prompt_ids[i]=hi[i%hi.size()];
            DeviceBuffer full_ids_buffer(prompt_ids.size()*sizeof(TokenId));
            DeviceBuffer middle_ids_buffer(2*sizeof(TokenId)),final_id_buffer(sizeof(TokenId));
            check(cudaMemcpyAsync(full_ids_buffer.data(),prompt_ids.data(),prompt_ids.size()*sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy prompt IDs");
            check(cudaMemcpyAsync(middle_ids_buffer.data(),prompt_ids.data()+2,2*sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy second chunk IDs");
            check(cudaMemcpyAsync(final_id_buffer.data(),prompt_ids.data()+4,sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy final chunk ID");
            const std::int64_t full_shape[]{5},middle_shape[]{2},last_shape[]{1};
            const Tensor full_input{full_ids_buffer.data(),DType::I32,full_shape,{Backend::CUDA,0}};
            const Tensor first_chunk{full_ids_buffer.data(),DType::I32,middle_shape,{Backend::CUDA,0}};
            const Tensor second_chunk{middle_ids_buffer.data(),DType::I32,middle_shape,{Backend::CUDA,0}};
            const Tensor last_chunk{final_id_buffer.data(),DType::I32,last_shape,{Backend::CUDA,0}};
            reference.forward_tokens(2,0,full_input,reference_rows[0]);
            std::array<Tensor,1> skipped_output{};
            std::array<Tensor,1> final_output{actual_rows[0]};
            Batch chunk;chunk.seq_ids={2};chunk.token_positions={0};chunk.is_prefill={1};
            chunk.sample_logits={0};chunk.scheduled_len={2};
            const std::array<Tensor,1> input0{first_chunk};
            actual.forward_batch(chunk,input0,skipped_output);
            chunk.token_positions[0]=2;
            const std::array<Tensor,1> input1{second_chunk};
            actual.forward_batch(chunk,input1,skipped_output);
            chunk.token_positions[0]=4;chunk.scheduled_len[0]=1;chunk.sample_logits[0]=1;
            const std::array<Tensor,1> input2{last_chunk};
            actual.forward_batch(chunk,input2,final_output);
            check(cudaStreamSynchronize(stream),"finish chunked and full forwards");
            std::vector<float> chunked_logits(static_cast<std::size_t>(config.vocab_size));
            std::vector<float> full_logits(chunked_logits.size());
            check(cudaMemcpyAsync(chunked_logits.data(),actual_rows[0].data,chunked_logits.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"copy chunked logits");
            check(cudaMemcpyAsync(full_logits.data(),reference_rows[0].data,full_logits.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"copy full logits");
            check(cudaStreamSynchronize(stream),"finish logit parity copies");
            float chunk_error=0;double chunk_squared_error=0;
            for(std::size_t i=0;i<chunked_logits.size();++i){
                if(!std::isfinite(chunked_logits[i])||!std::isfinite(full_logits[i]))throw std::runtime_error("nonfinite chunked logits");
                const auto delta=std::abs(chunked_logits[i]-full_logits[i]);
                if(delta>0.35F+0.01F*std::abs(full_logits[i]))
                    throw std::runtime_error("chunked/full logit exceeds BF16 tolerance at vocabulary ID "+std::to_string(i));
                chunk_error=std::max(chunk_error,delta);chunk_squared_error+=delta*delta;
            }
            const auto chunked_greedy=static_cast<TokenId>(std::ranges::max_element(chunked_logits)-chunked_logits.begin());
            const auto full_greedy=static_cast<TokenId>(std::ranges::max_element(full_logits)-full_logits.begin());
            std::cout<<"chunked/full prefill max_abs="<<chunk_error<<" rmse="
                     <<std::sqrt(chunk_squared_error/chunked_logits.size())<<" greedy="<<chunked_greedy<<"/"<<full_greedy<<'\n';
            if(chunked_greedy!=full_greedy)throw std::runtime_error("chunked prefill changed greedy token");
            actual_kv.release_sequence(1);actual_kv.release_sequence(2);
            reference_kv.release_sequence(1);reference_kv.release_sequence(2);
        }
        check(cudaStreamDestroy(stream),"destroy batch stream");
    }catch(const std::exception& error){
        std::cerr<<error.what()<<'\n';return 1;
    }
}
