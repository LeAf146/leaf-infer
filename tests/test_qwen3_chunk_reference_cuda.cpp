#include "qwen3_executor_cuda.h"
#include "json.h"
#include "mapped_file.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
class Buffer{
public:
    explicit Buffer(std::size_t bytes){check(cudaMalloc(&data_,bytes),"cudaMalloc chunk reference buffer");}
    ~Buffer(){if(data_)cudaFree(data_);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    [[nodiscard]] void* data()const noexcept{return data_;}
private:void* data_=nullptr;
};
std::vector<leaf::TokenId> ids_from_json(const leaf::json::Value& value){
    std::vector<leaf::TokenId> result;
    for(const auto& item:std::get<leaf::json::Value::Array>(value.data))
        result.push_back(static_cast<leaf::TokenId>(std::get<std::uint64_t>(item.data)));
    return result;
}
}
int main(int argc,char** argv){
    if(argc!=4)return 2;
    try{
        using namespace leaf;
        const std::filesystem::path model_dir(argv[1]);
        const MappedFile meta_file(argv[2]);const auto meta_bytes=meta_file.bytes();
        const auto doc=json::parse({reinterpret_cast<const char*>(meta_bytes.data()),meta_bytes.size()});
        const auto& meta=std::get<json::Value::Object>(doc.data);
        if(std::get<std::string>(meta.at("fixture_type").data)!="prefill_logits_only"||
           std::get<std::string>(meta.at("model_type").data)!="qwen3")
            throw std::runtime_error("unexpected chunk reference fixture type/model");
        const auto ids=ids_from_json(meta.at("prompt_ids"));
        const auto expected=static_cast<TokenId>(std::get<std::uint64_t>(meta.at("expected_next_token").data));
        const auto vocab=std::get<std::uint64_t>(meta.at("vocab_size").data);
        const auto margin=static_cast<float>(std::get<double>(std::get<json::Value::Array>(meta.at("top1_margins").data).at(0).data));
        if(ids.size()!=5||vocab==0)throw std::runtime_error("chunk fixture must contain five token IDs");
        const MappedFile ref_file(argv[3]);const auto ref=ref_file.bytes();
        if(ref.size()!=checked_multiply(static_cast<std::size_t>(vocab),sizeof(float)))
            throw std::runtime_error("chunk fixture logits byte count mismatch");
        const auto config=load_qwen3_config(model_dir);
        if(vocab!=static_cast<std::uint64_t>(config.vocab_size))throw std::runtime_error("chunk fixture vocabulary mismatch");
        const MappedModelWeights host(model_dir/"model.safetensors",config);
        check(cudaSetDevice(0),"cudaSetDevice");cudaStream_t stream=nullptr;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create chunk reference stream");
        {
            const CudaModelWeights weights(host.weights(),0,stream);
            KVCacheCuda kv(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,2,16,DType::BF16,0,stream);
            kv.prepare_sequence(1,8);kv.prepare_sequence(2,8);
            cuda::BlasContext blas(stream);CudaQwen3Executor executor(config,weights.weights(),kv,blas,8);
            Buffer full_ids(ids.size()*sizeof(TokenId)),first_ids(2*sizeof(TokenId)),middle_ids(2*sizeof(TokenId)),last_id(sizeof(TokenId));
            Buffer full_logits(static_cast<std::size_t>(config.vocab_size)*sizeof(float));
            Buffer chunk_logits(static_cast<std::size_t>(config.vocab_size)*sizeof(float));
            check(cudaMemcpyAsync(full_ids.data(),ids.data(),ids.size()*sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy full prompt IDs");
            check(cudaMemcpyAsync(first_ids.data(),ids.data(),2*sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy first prompt chunk");
            check(cudaMemcpyAsync(middle_ids.data(),ids.data()+2,2*sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy middle prompt chunk");
            check(cudaMemcpyAsync(last_id.data(),ids.data()+4,sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy final prompt chunk");
            const std::int64_t full_shape[]{5},two_shape[]{2},one_shape[]{1},logits_shape[]{1,config.vocab_size};
            const Tensor full_input{full_ids.data(),DType::I32,full_shape,{Backend::CUDA,0}};
            const Tensor first_input{first_ids.data(),DType::I32,two_shape,{Backend::CUDA,0}};
            const Tensor middle_input{middle_ids.data(),DType::I32,two_shape,{Backend::CUDA,0}};
            const Tensor last_input{last_id.data(),DType::I32,one_shape,{Backend::CUDA,0}};
            Tensor full_output{full_logits.data(),DType::F32,logits_shape,{Backend::CUDA,0}};
            Tensor chunk_output{chunk_logits.data(),DType::F32,logits_shape,{Backend::CUDA,0}};
            executor.forward_tokens(2,0,full_input,full_output);
            std::array<Tensor,1> ignored_logits{};
            std::array<Tensor,1> final_logits{chunk_output};
            Batch batch;batch.seq_ids={1};batch.is_prefill={1};batch.sample_logits={0};
            batch.scheduled_len={2};batch.token_positions={0};
            const std::array<Tensor,1> input0{first_input};executor.forward_batch(batch,input0,ignored_logits);
            batch.token_positions[0]=2;
            const std::array<Tensor,1> input1{middle_input};executor.forward_batch(batch,input1,ignored_logits);
            batch.token_positions[0]=4;batch.scheduled_len[0]=1;batch.sample_logits[0]=1;
            const std::array<Tensor,1> input2{last_input};executor.forward_batch(batch,input2,final_logits);
            std::vector<float> chunked(static_cast<std::size_t>(config.vocab_size));
            std::vector<float> complete(chunked.size());
            check(cudaMemcpyAsync(chunked.data(),chunk_logits.data(),chunked.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"copy chunked logits");
            check(cudaMemcpyAsync(complete.data(),full_logits.data(),complete.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"copy complete logits");
            check(cudaStreamSynchronize(stream),"finish chunk parity copies");
            const auto* reference=reinterpret_cast<const float*>(ref.data());
            float max_to_full=0,max_to_torch=0,ref_best=-std::numeric_limits<float>::infinity();
            float ref_second=ref_best;double squared=0;
            TokenId chunked_greedy=0,full_greedy=0,ref_greedy=0;
            for(std::size_t i=0;i<chunked.size();++i){
                if(!std::isfinite(chunked[i])||!std::isfinite(complete[i])||!std::isfinite(reference[i]))
                    throw std::runtime_error("nonfinite prefill logits");
                const auto full_error=std::abs(chunked[i]-complete[i]);
                const auto ref_error=std::abs(chunked[i]-reference[i]);
                if(ref_error>0.35F+0.01F*std::abs(reference[i]))
                    throw std::runtime_error("chunked/Torch logit exceeds BF16 tolerance at vocab ID "+std::to_string(i));
                max_to_full=std::max(max_to_full,full_error);max_to_torch=std::max(max_to_torch,ref_error);
                squared+=static_cast<double>(ref_error)*ref_error;
                if(chunked[i]>chunked[chunked_greedy])chunked_greedy=static_cast<TokenId>(i);
                if(complete[i]>complete[full_greedy])full_greedy=static_cast<TokenId>(i);
                if(reference[i]>ref_best){ref_second=ref_best;ref_best=reference[i];ref_greedy=static_cast<TokenId>(i);}
                else if(reference[i]>ref_second)ref_second=reference[i];
            }
            if(chunked_greedy!=full_greedy||chunked_greedy!=ref_greedy||chunked_greedy!=expected||
               std::abs((ref_best-ref_second)-margin)>1e-3F)
                throw std::runtime_error("chunked/full/Torch greedy mismatch");
            std::cout<<"reference="<<std::get<std::string>(meta.at("transformers_version").data)
                     <<" tokens=5 greedy="<<chunked_greedy<<" max_abs_vs_full="<<max_to_full
                     <<" max_abs_vs_torch="<<max_to_torch<<" rmse_vs_torch="
                     <<std::sqrt(squared/chunked.size())<<" top1_margin="<<(ref_best-ref_second)<<'\n';
            kv.release_sequence(1);kv.release_sequence(2);
        }
        check(cudaStreamDestroy(stream),"destroy chunk reference stream");
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
