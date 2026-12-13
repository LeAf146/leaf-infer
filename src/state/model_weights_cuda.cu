#include "model_weights_cuda.h"

#include <cuda_runtime_api.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace leaf {
namespace {
void check(cudaError_t status,const char* op){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(status));
}
struct Upload { const safetensors::TensorView* source; DeviceWeight* destination; std::size_t offset; };
}

CudaModelWeights::CudaModelWeights(const ModelWeights& host,int device,cudaStream_t stream)
    :device_(device),stream_(stream){
    if(device_<0)throw std::invalid_argument("CUDA model weights require a nonnegative device ordinal");
    int previous=-1;check(cudaGetDevice(&previous),"cudaGetDevice");
    if(previous!=device_)throw std::invalid_argument("CUDA model weights device is not current");
    std::vector<Upload> uploads;
    uploads.reserve(2+host.layers.size()*11);
    const auto add=[&](const safetensors::TensorView& source,DeviceWeight& destination){
        const auto size=tensor_byte_size(source.dtype,source.shape);
        if(size!=source.bytes.size())throw WeightError("host weight byte count changed before upload");
        if(size>std::numeric_limits<std::size_t>::max()-bytes_)throw std::overflow_error("device weights size overflow");
        destination.dtype=source.dtype;
        destination.shape=source.shape;
        uploads.push_back({&source,&destination,bytes_});
        bytes_+=size;
    };
    add(host.embedding,weights_.embedding);
    add(host.final_norm,weights_.final_norm);
    weights_.layers.resize(host.layers.size());
    for(std::size_t i=0;i<host.layers.size();++i){
        const auto& src=host.layers[i];auto& dst=weights_.layers[i];
        add(src.input_norm,dst.input_norm);add(src.q_proj,dst.q_proj);add(src.k_proj,dst.k_proj);
        add(src.v_proj,dst.v_proj);add(src.q_norm,dst.q_norm);add(src.k_norm,dst.k_norm);
        add(src.o_proj,dst.o_proj);add(src.post_attention_norm,dst.post_attention_norm);
        add(src.gate_proj,dst.gate_proj);add(src.up_proj,dst.up_proj);add(src.down_proj,dst.down_proj);
    }
    try{
        check(cudaMalloc(&allocation_,bytes_),"cudaMalloc model weights");
        for(const auto& upload:uploads){
            auto* destination=static_cast<std::byte*>(allocation_)+upload.offset;
            check(cudaMemcpyAsync(destination,upload.source->bytes.data(),upload.source->bytes.size(),
                                  cudaMemcpyHostToDevice,stream_),"upload model weight");
            upload.destination->data=destination;
        }
        check(cudaStreamSynchronize(stream_),"synchronize model weight upload");
        for (auto& layer : weights_.layers)
            layer.storage = {static_cast<const std::byte*>(allocation_), bytes_};
    }catch(...){
        if(allocation_){cudaFree(allocation_);allocation_=nullptr;}
        bytes_=0;
        throw;
    }
}

CudaModelWeights::~CudaModelWeights(){reset();}
CudaModelWeights::CudaModelWeights(CudaModelWeights&& other)noexcept
    :allocation_(std::exchange(other.allocation_,nullptr)),bytes_(std::exchange(other.bytes_,0)),
     device_(std::exchange(other.device_,-1)),stream_(std::exchange(other.stream_,nullptr)),
     weights_(std::move(other.weights_)){}
CudaModelWeights& CudaModelWeights::operator=(CudaModelWeights&& other)noexcept{
    if(this!=&other){reset();allocation_=std::exchange(other.allocation_,nullptr);
        bytes_=std::exchange(other.bytes_,0);device_=std::exchange(other.device_,-1);
        stream_=std::exchange(other.stream_,nullptr);weights_=std::move(other.weights_);}
    return *this;
}
void CudaModelWeights::reset()noexcept{
    if(!allocation_)return;
    int previous=-1;cudaGetDevice(&previous);cudaSetDevice(device_);cudaDeviceSynchronize();cudaFree(allocation_);
    if(previous>=0&&previous!=device_)cudaSetDevice(previous);
    allocation_=nullptr;bytes_=0;device_=-1;stream_=nullptr;
}

} // namespace leaf
