#include "qwen3_executor_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
class DeviceBuffer{
public:
    explicit DeviceBuffer(std::size_t bytes){check(cudaMalloc(&data_,bytes),"cudaMalloc full-context buffer");}
    ~DeviceBuffer(){if(data_)cudaFree(data_);}
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    [[nodiscard]] void* get()const noexcept{return data_;}
private:void* data_=nullptr;
};
struct Memory{std::size_t free,total;};
Memory memory(){Memory m{};check(cudaMemGetInfo(&m.free,&m.total),"cudaMemGetInfo");return m;}
void report(const char* label,Memory m){
    std::cout<<label<<" used_mib="<<(m.total-m.free)/(1024*1024)
             <<" free_mib="<<m.free/(1024*1024)<<" total_mib="<<m.total/(1024*1024)<<'\n';
}
}

int main(int argc,char** argv){
    if(argc!=2)return 2;
    try{
        using namespace leaf;
        check(cudaSetDevice(0),"cudaSetDevice");
        const auto config=load_qwen3_config(argv[1]);
        const auto tokenizer=Tokenizer::load(std::filesystem::path(argv[1])/"tokenizer.json",config.vocab_size);
        const auto pair=tokenizer.encode("Hello.");
        if(pair.size()!=2)throw std::runtime_error("unexpected local tokenizer behavior");
        std::vector<TokenId> input(Qwen3Config::context_limit);
        for(std::size_t i=0;i<input.size();++i)input[i]=pair[i%pair.size()];
        const MappedModelWeights host(std::filesystem::path(argv[1])/"model.safetensors",config);
        cudaStream_t stream=nullptr;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create context stream");
        {
            report("baseline",memory());
            const CudaModelWeights weights(host.weights(),0,stream);
            check(cudaStreamSynchronize(stream),"finish weight upload");
            report("weights",memory());
            KVCacheCuda kv(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,1,
                           Qwen3Config::context_limit,DType::BF16,0,stream);
            kv.prepare_sequence(1,Qwen3Config::context_limit);
            cuda::BlasContext blas(stream);
            CudaQwen3Executor executor(config,weights.weights(),kv,blas,Qwen3Config::context_limit);
            report("kv_and_executor_workspace",memory());

            DeviceBuffer ids_device(input.size()*sizeof(TokenId));
            DeviceBuffer logits_device(static_cast<std::size_t>(config.vocab_size)*sizeof(float));
            check(cudaMemcpyAsync(ids_device.get(),input.data(),input.size()*sizeof(TokenId),cudaMemcpyHostToDevice,stream),"copy full prompt IDs");
            const std::int64_t ids_shape[]{static_cast<std::int64_t>(input.size())};
            const std::int64_t logits_shape[]{1,config.vocab_size};
            const Tensor ids{ids_device.get(),DType::I32,ids_shape,{Backend::CUDA,0}};
            Tensor logits{logits_device.get(),DType::F32,logits_shape,{Backend::CUDA,0}};
            cudaEvent_t begin=nullptr,end=nullptr;
            check(cudaEventCreate(&begin),"create prefill start event");
            check(cudaEventCreate(&end),"create prefill end event");
            check(cudaEventRecord(begin,stream),"record prefill start");
            executor.forward_tokens(1,0,ids,logits);
            check(cudaEventRecord(end,stream),"record prefill end");
            check(cudaEventSynchronize(end),"wait for 2048-token prefill");
            float elapsed_ms=0;check(cudaEventElapsedTime(&elapsed_ms,begin,end),"measure full prefill");
            check(cudaEventDestroy(begin),"destroy prefill start event");
            check(cudaEventDestroy(end),"destroy prefill end event");
            std::vector<float> host_logits(static_cast<std::size_t>(config.vocab_size));
            check(cudaMemcpyAsync(host_logits.data(),logits_device.get(),host_logits.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"copy full-context logits");
            check(cudaStreamSynchronize(stream),"finish full-context result copy");
            if(!std::ranges::all_of(host_logits,[](float value){return std::isfinite(value);}))
                throw std::runtime_error("full-context logits contain nonfinite values");
            const auto greedy=static_cast<TokenId>(std::ranges::max_element(host_logits)-host_logits.begin());
            const auto expected_blocks=Qwen3Config::context_limit/kv.layer(0).block_size()+
                (Qwen3Config::context_limit%kv.layer(0).block_size()!=0);
            for(std::size_t layer=0;layer<kv.layers();++layer){
                if(kv.layer(layer).num_blocks(1)!=expected_blocks)
                    throw std::runtime_error("full-context KV block count mismatch at layer "+std::to_string(layer));
            }
            report("after_2048_prefill",memory());
            std::cout<<"tokens="<<input.size()<<" elapsed_ms="<<elapsed_ms<<" greedy="<<greedy
                     <<" kv_blocks_per_layer="<<expected_blocks<<'\n';
        }
        check(cudaStreamDestroy(stream),"destroy context stream");
    }catch(const std::exception& error){
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
