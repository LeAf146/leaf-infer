#include "qwen3_layer_cuda.h"
#include "attention_cuda.h"
#ifdef LEAF_ENABLE_CUDA_GRAPH
#include "kv_cache_paged_cuda.h"
#endif

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace leaf {
namespace {
void check(cudaError_t s,const char* op){if(s!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(s));}
struct LayerLayout {
    std::size_t norm, q, k, v, attention, projection, residual, gate, up, mlp;
    std::size_t bytes = 0, expansion = 0;

    LayerLayout(const Qwen3Config& c, std::size_t tokens, bool quantized) {
        if (c.hidden_size <= 0 || c.intermediate_size <= 0 || c.num_attention_heads <= 0 ||
            c.num_key_value_heads <= 0 || c.head_dim <= 0 || !tokens || tokens > Qwen3Config::context_limit)
            throw std::invalid_argument("invalid Qwen3 layer scratch dimensions");
        const auto q_width = checked_multiply(c.num_attention_heads, c.head_dim);
        const auto kv_width = checked_multiply(c.num_key_value_heads, c.head_dim);
        const auto reserve = [&](std::size_t width, std::size_t rows = 0) {
            const auto size = checked_multiply(checked_multiply(rows ? rows : tokens, width), sizeof(std::uint16_t));
            const auto offset = bytes;
            if (size > std::numeric_limits<std::size_t>::max() - 255 - offset)
                throw std::overflow_error("Qwen3 layer scratch size overflow");
            bytes = (offset + size + 255) & ~std::size_t{255};
            return offset;
        };
        norm = reserve(c.hidden_size);
        q = reserve(q_width);
        k = reserve(kv_width);
        v = reserve(kv_width);
        attention = reserve(q_width);
        projection = reserve(c.hidden_size);
        residual = reserve(c.hidden_size);
        gate = reserve(c.intermediate_size);
        up = reserve(c.intermediate_size);
        mlp = reserve(c.hidden_size);
        if (quantized && tokens > 1) {
            // All seven projection matrices have hidden_size on one axis.
            const auto largest = std::max({q_width, kv_width, static_cast<std::size_t>(c.intermediate_size)});
            expansion = reserve(largest, c.hidden_size);
        }
    }
};
void require_weight(const DeviceWeight& w,int device,std::initializer_list<std::int64_t> shape){
 if(w.dtype!=DType::BF16||!w.data||!std::ranges::equal(w.shape,shape))
  throw std::invalid_argument("Qwen3 layer weight view mismatch");
 const auto t=w.tensor(device);
 if(t.device.backend!=Backend::CUDA||t.device.index!=device||tensor_byte_size(t.dtype,t.shape)==0)
  throw std::invalid_argument("Qwen3 layer weight device mismatch");
}
template<CudaWeightMode Format>
void require_projection(const Tensor& w, int device, std::initializer_list<std::int64_t> shape) {
    constexpr auto storage = Format == CudaWeightMode::W4 ? DType::U8 : DType::I8;
    constexpr auto group = Format == CudaWeightMode::W4 ? quant::w4_group_size : quant::group_size;
    const auto* m = w.quant;
    if (!w.data || w.device != Device{Backend::CUDA, device} || w.dtype != DType::BF16 || w.rank != -1 ||
        !std::ranges::equal(w.shape, shape) || !m || m->storage_dtype != storage ||
        m->compute_dtype != DType::BF16 || m->group_size != group || m->zero_points || !m->scales)
        throw std::invalid_argument("Qwen3 quantized projection mismatch");
    const auto& s = *m->scales;
    if (!s.data || s.device != w.device || s.dtype != DType::F32 || s.quant || s.rank != -1 ||
        s.shape.size() != 2 || s.shape[0] != w.shape[0] || s.shape[1] != 1 + (w.shape[1] - 1) / m->group_size ||
        reinterpret_cast<std::uintptr_t>(s.data) % alignof(float))
        throw std::invalid_argument("Qwen3 quantized scales mismatch");
}
// Bind a single matrix only if all the validated BF16 projections occupy
// consecutive rows of the same allocation. The extent is not ownership.
std::int64_t packed_rows(std::span<const std::byte> storage,
                         std::initializer_list<const DeviceWeight*> weights) {
    if (storage.empty()) return 0;
    const auto base = reinterpret_cast<std::uintptr_t>(storage.data());
    const auto start = reinterpret_cast<std::uintptr_t>((*weights.begin())->data);
    if (start < base || start - base >= storage.size()) return 0;
    std::size_t offset = start - base;
    std::int64_t rows = 0;
    for (const auto* w : weights) {
        const auto bytes = tensor_byte_size(w->dtype, w->shape);
        if (bytes > storage.size() - offset || w->data != storage.data() + offset ||
            w->shape[0] > std::numeric_limits<int>::max() - rows) return 0;
        rows += w->shape[0];
        offset += bytes;
    }
    return rows;
}

bool overlap(const void* a,std::size_t as,const void* b,std::size_t bs){
 const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
 return x<=y?y-x<as:x-y<bs;
}
KVCache& bind_layer(KVCacheGroupCuda& cache,std::size_t index){
 if(index>=cache.layers())throw std::invalid_argument("Qwen3 layer index exceeds KV Group");
 return cache.layer(index);
}
}

template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
struct CudaQwen3LayerT<Mode, Attention, Format>::Impl {
 static constexpr bool direct = Attention == CudaAttentionMode::FlashPaged;
 static constexpr bool fast = Attention == CudaAttentionMode::FlashFast;
 static constexpr bool borrowed = Attention == CudaAttentionMode::FlashBorrowed || fast;
 std::optional<cuda::Attention> bound_attention;
 const std::size_t layer_index;
 struct Packed { std::int64_t qkv_rows = 0, gate_up_rows = 0; };
 struct Separate {};
 struct QuantScratch { void* expansion = nullptr; };
 [[no_unique_address]] std::conditional_t<quantized, QuantScratch,
     std::conditional_t<fast, Packed, Separate>> packed{};
 const Qwen3Config config;
 const Weights& weights;
 KVCache& kv;
 Context& blas;
 std::size_t max_tokens,q_width,kv_width,hidden,intermediate;
 int device;
 void* owned_scratch=nullptr;
 void *norm=nullptr,*q=nullptr,*k=nullptr,*v=nullptr,*attention=nullptr;
 void *attention_projection=nullptr,*residual=nullptr,*gate=nullptr,*up=nullptr,*mlp_output=nullptr;

 Impl(const Qwen3Config& c,const Weights& w,std::size_t layer,KVCacheGroupCuda& cache,
      Context& context,std::size_t max_t,std::span<std::byte> scratch)
   :layer_index(layer),config(c),weights(w),kv(bind_layer(cache,layer)),blas(context),max_tokens(max_t),
    q_width(static_cast<std::size_t>(c.num_attention_heads)*c.head_dim),
    kv_width(static_cast<std::size_t>(c.num_key_value_heads)*c.head_dim),
    hidden(c.hidden_size),intermediate(c.intermediate_size),device(context.device()) {
  const auto hidden=static_cast<std::int64_t>(c.hidden_size);
  const auto intermediate=static_cast<std::int64_t>(c.intermediate_size);
  const auto q_width=static_cast<std::int64_t>(static_cast<std::size_t>(c.num_attention_heads)*c.head_dim);
  const auto kv_width=static_cast<std::int64_t>(static_cast<std::size_t>(c.num_key_value_heads)*c.head_dim);

   if(cache.kv_heads()!=static_cast<std::size_t>(c.num_key_value_heads)||cache.head_dim()!=static_cast<std::size_t>(c.head_dim)||cache.dtype()!=DType::BF16||cache.device()!=device||cache.stream()!=context.stream()||max_tokens==0||max_tokens>Qwen3Config::context_limit||max_tokens>cache.max_tokens())throw std::invalid_argument("Qwen3 layer and CUDA KV configuration mismatch");
   if(c.weight_dtype!=DType::BF16||c.num_attention_heads<=0||c.num_key_value_heads<=0||
      c.num_attention_heads%c.num_key_value_heads)throw std::invalid_argument("Qwen3 CUDA layer requires BF16 GQA weights");
   if constexpr(Attention==CudaAttentionMode::Flash || direct || borrowed){
    if(c.head_dim<=0||c.head_dim>cuda::flash_max_head_dim)
     throw std::invalid_argument("Qwen3 FLASH head dimension is unsupported");
   }
   const auto projection = [&](const auto& weight, std::initializer_list<std::int64_t> shape) {
    if constexpr(quantized) require_projection<Format>(weight, device, shape);
    else require_weight(weight, device, shape);
   };
   require_weight(w.input_norm,device,{hidden});
   projection(w.q_proj,{q_width,hidden});
   projection(w.k_proj,{kv_width,hidden});
   projection(w.v_proj,{kv_width,hidden});
   require_weight(w.q_norm,device,{c.head_dim});require_weight(w.k_norm,device,{c.head_dim});
   projection(w.o_proj,{hidden,q_width});
   require_weight(w.post_attention_norm,device,{hidden});
   projection(w.gate_proj,{intermediate,hidden});
   projection(w.up_proj,{intermediate,hidden});
   projection(w.down_proj,{hidden,intermediate});
   if constexpr(fast && !quantized){
    packed.qkv_rows = packed_rows(w.storage, {&w.q_proj, &w.k_proj, &w.v_proj});
    packed.gate_up_rows = packed_rows(w.storage, {&w.gate_proj, &w.up_proj});
   }
   cuda::Attention::Resources resources;
   if constexpr(direct) resources.pages = cache.device_pages();
   if constexpr(borrowed) resources.prefix = cache.device_prefix();
  int current=-1;check(cudaGetDevice(&current),"cudaGetDevice");if(current!=device)throw std::invalid_argument("Qwen3 executor device is not current");
  const LayerLayout layout(c,max_tokens,quantized);
  auto* base=scratch.data();
  if(scratch.empty()){
   check(cudaMalloc(&owned_scratch,layout.bytes),"allocate Qwen3 layer workspace");
   base=static_cast<std::byte*>(owned_scratch);
  }else if(scratch.size()<layout.bytes||reinterpret_cast<std::uintptr_t>(base)%256){
   throw std::invalid_argument("invalid shared Qwen3 layer workspace");
  }
  if constexpr(quantized) packed.expansion = max_tokens > 1 ? base + layout.expansion : nullptr;
  norm=base+layout.norm;q=base+layout.q;k=base+layout.k;v=base+layout.v;
  attention=base+layout.attention;attention_projection=base+layout.projection;
  residual=base+layout.residual;gate=base+layout.gate;up=base+layout.up;mlp_output=base+layout.mlp;
  if constexpr(!direct && !borrowed){
   resources.keys = {base + layout.k, layout.v - layout.k};
   resources.values = {base + layout.v, layout.attention - layout.v};
  }
  try {
   bound_attention.emplace(Attention, kv, layer, device, blas.stream(), DType::BF16,
                           max_tokens, c.num_key_value_heads, c.head_dim, resources);
  } catch (...) {
   if (owned_scratch) cudaFree(owned_scratch);
   throw;
  }
 }
 ~Impl(){if(owned_scratch){cudaSetDevice(device);cudaStreamSynchronize(blas.stream());cudaFree(owned_scratch);}}

 Tensor scratch(void* data,std::span<const std::int64_t> shape)const{
  return {data,DType::BF16,shape,{Backend::CUDA,device},nullptr,-1};
 }
 void project_default(const Tensor& input, const auto& weight, Tensor& output) {
  if constexpr(quantized){
   auto tmp = scratch(packed.expansion, weight.shape);
   if constexpr(Format == CudaWeightMode::W4) cuda::matmul_w4(blas, input, weight, output, &tmp);
   else cuda::matmul_w8(blas, input, weight, output, &tmp);
  }else cuda::matmul(blas,input,weight.tensor(device),output);
 }

 template<bool Recording = false, bool Batched = false>
 void forward(SeqId seq_id,Pos position,const Tensor& input,Tensor& output,
              [[maybe_unused]] const cuda::graph_detail::DecodeRecording* recording = nullptr,
              [[maybe_unused]] const DecodeLayout* batch = nullptr){
  static_assert(!Batched || (supports_batch && !Recording));
  static_assert(!Recording || fast || direct);
  if(input.device!=Device{Backend::CUDA,device}||output.device!=input.device||input.dtype!=DType::BF16||output.dtype!=DType::BF16||
     input.quant||output.quant||input.shape.size()!=2||input.shape[0]<=0||input.shape[1]!=static_cast<std::int64_t>(hidden)||
     !std::ranges::equal(input.shape,output.shape)||!input.data||!output.data)
   throw std::invalid_argument("Qwen3 layer expects matching BF16 [tokens,hidden] tensors");
  const auto count=static_cast<std::size_t>(input.shape[0]);
  if(count>max_tokens||position<0||position>static_cast<Pos>(max_tokens)-static_cast<Pos>(count))
   throw std::length_error("Qwen3 layer token range exceeds cache capacity");
  const auto input_bytes=tensor_byte_size(input.dtype,input.shape);
  if(input.data!=output.data&&overlap(input.data,input_bytes,output.data,input_bytes))
   throw std::invalid_argument("Qwen3 layer input/output partially overlap");
  if constexpr(direct || borrowed){
   // Reject capture before append advances a host cursor, not at view().
   cudaStreamCaptureStatus capture{};
   check(cudaStreamIsCapturing(blas.stream(),&capture),"Qwen3 direct FLASH capture query");
#ifdef LEAF_ENABLE_CUDA_GRAPH
   if constexpr (Batched) {
    if (recording) {
     KVCacheGroupCuda* owner = direct ? static_cast<KVCacheGroupCuda*>(recording->pages) : recording->dense;
     if (capture != cudaStreamCaptureStatusActive || !owner || &owner->layer(layer_index) != &kv)
      throw std::logic_error("invalid batched decode capture owner");
    } else if (capture != cudaStreamCaptureStatusNone) {
     throw std::logic_error("batched decode cannot be captured externally");
    }
   } else if constexpr(Recording){
    if(capture!=cudaStreamCaptureStatusActive || !recording || count!=1 || seq_id!=0)
     throw std::logic_error("invalid private FLASH decode recording");
    if constexpr(direct){
     if(!recording->pages || !recording->step || position!=1 || &recording->pages->layer(layer_index)!=&kv)
      throw std::logic_error("invalid paged capture owner");
    }else if(!recording->dense || &recording->dense->layer(layer_index)!=&kv){
     throw std::logic_error("invalid contiguous capture owner");
    }
   }else
#endif
   if(capture!=cudaStreamCaptureStatusNone)throw std::logic_error("Qwen3 direct FLASH requires eager execution");
  }
  const auto kv_len=static_cast<std::size_t>(position)+count;
  const std::array<std::int64_t,2> hshape{static_cast<std::int64_t>(count),static_cast<std::int64_t>(hidden)};
  const std::array<std::int64_t,3> qshape{static_cast<std::int64_t>(count),config.num_attention_heads,config.head_dim};
  const std::array<std::int64_t,3> kvshape{static_cast<std::int64_t>(count),config.num_key_value_heads,config.head_dim};
  const std::array<std::int64_t,2> qmatrix{static_cast<std::int64_t>(count),static_cast<std::int64_t>(q_width)};
  const std::array<std::int64_t,2> kvmatrix{static_cast<std::int64_t>(count),static_cast<std::int64_t>(kv_width)};
  const std::array<std::int64_t,2> intermediate_shape{static_cast<std::int64_t>(count),static_cast<std::int64_t>(intermediate)};
  auto norm_tensor=scratch(norm,hshape),q_matrix=scratch(q,qmatrix),k_matrix=scratch(k,kvmatrix),v_matrix=scratch(v,kvmatrix);
  auto q_tensor=scratch(q,qshape),k_tensor=scratch(k,kvshape),v_tensor=scratch(v,kvshape);
  auto attention_tensor=scratch(attention,qshape),attention_matrix=scratch(attention,qmatrix);
  auto attention_projection_tensor=scratch(attention_projection,hshape),residual_tensor=scratch(residual,hshape);
  auto gate_tensor=scratch(gate,intermediate_shape),up_tensor=scratch(up,intermediate_shape),mlp_output_tensor=scratch(mlp_output,hshape);
  const auto w_input=weights.input_norm.tensor(device),w_post=weights.post_attention_norm.tensor(device),
             w_qnorm=weights.q_norm.tensor(device),w_knorm=weights.k_norm.tensor(device);

  const auto project = [&](const Tensor& x, const auto& weight, Tensor& y) {
   if constexpr (Batched && Format == CudaWeightMode::W4) cuda::decode_w4(blas, x, weight, y);
   else if constexpr (Batched && Format == CudaWeightMode::W8) cuda::decode_w8(blas, x, weight, y);
   else if constexpr (Batched) cuda::decode_projection(blas, x, weight.tensor(device), y);
   else project_default(x, weight, y);
  };
  cuda::rms_norm(input,w_input,config.rms_norm_eps,norm_tensor,blas.stream());
  const auto project_separately = [&] {
   if constexpr (Batched && direct && !quantized) {
    // Paged serial decode projects Q, K and V separately. Preserve its
    // reduction order while processing every active row in each launch.
    cuda::matmul(blas,norm_tensor,weights.q_proj.tensor(device),q_matrix);
    cuda::decode_projection(blas,norm_tensor,weights.k_proj.tensor(device),k_matrix,cuda::DecodeReduction::Warp);
    cuda::decode_projection(blas,norm_tensor,weights.v_proj.tensor(device),v_matrix,cuda::DecodeReduction::Warp);
   } else {
    project(norm_tensor,weights.q_proj,q_matrix);
    project(norm_tensor,weights.k_proj,k_matrix);
    project(norm_tensor,weights.v_proj,v_matrix);
   }
  };
  if constexpr(fast && !quantized){
   // Only one row is already in [Q | K | V] order. For M > 1 each row
   // would interleave the three tensors. Reuse the Q-through-V scratch span.
   if(count == 1 && packed.qkv_rows){
    const std::int64_t ws[]{packed.qkv_rows,config.hidden_size}, ys[]{1,packed.qkv_rows};
    const Tensor joined{weights.q_proj.data,DType::BF16,ws,norm_tensor.device};
    auto projected=scratch(q,ys);
    cuda::matmul(blas,norm_tensor,joined,projected);
    k_tensor.data=static_cast<std::uint16_t*>(q)+q_width;
    v_tensor.data=static_cast<std::uint16_t*>(q)+q_width+kv_width;
   }else project_separately();
  }else project_separately();
  cuda::rms_norm(q_tensor,w_qnorm,config.rms_norm_eps,q_tensor,blas.stream());
  cuda::rms_norm(k_tensor,w_knorm,config.rms_norm_eps,k_tensor,blas.stream());
  const auto scale=1.0F/std::sqrt(static_cast<float>(config.head_dim));
  if constexpr (Batched) {
   cuda::batch_detail::rope_append(*batch, layer_index, q_tensor, k_tensor, v_tensor,
                                   config.rope_theta, blas.stream());
   cuda::batch_detail::attention(*batch, layer_index, q_tensor, scale, attention_tensor, blas.stream());
  } else {
  const auto append_fixed = [&] {
   cuda::rope(q_tensor,position,config.rope_theta,q_tensor,blas.stream());
   cuda::rope(k_tensor,position,config.rope_theta,k_tensor,blas.stream());
   kv.append(seq_id,position,k_tensor,v_tensor);
  };
#ifdef LEAF_ENABLE_CUDA_GRAPH
  if constexpr(Recording){
   if (recording->step) {
    const auto* device_position = &recording->step->position;
    cuda::graph_detail::record_rope(*recording,q_tensor,device_position,config.rope_theta,blas.stream());
    cuda::graph_detail::record_rope(*recording,k_tensor,device_position,config.rope_theta,blas.stream());
    if constexpr(!direct)
     recording->dense->record_dynamic_append(*recording,layer_index,position,recording->step,k_tensor,v_tensor);
   } else append_fixed();
  }else
#endif
  append_fixed();
#ifdef LEAF_ENABLE_CUDA_GRAPH
  if constexpr(Recording){
   if constexpr(direct){
    const auto layout=recording->pages->record_decode_append(*recording,layer_index,recording->step,k_tensor,v_tensor);
    cuda::graph_detail::record_paged_decode(*recording,q_tensor,layout,scale,attention_tensor,recording->step);
   }else{
    const auto view=recording->dense->recorded_decode_prefix(*recording,layer_index,position);
    cuda::graph_detail::record_flash_decode(*recording,q_tensor,view,scale,attention_tensor,recording->step);
   }
  }else
#endif
  {
   (*bound_attention)(q_tensor,seq_id,static_cast<Pos>(kv_len),scale,true,attention_tensor);
  }
  }
  project(attention_matrix,weights.o_proj,attention_projection_tensor);
  if constexpr(Mode==ResidualNormMode::Fused){
   cuda::add_rms_norm(input,attention_projection_tensor,w_post,config.rms_norm_eps,
                      residual_tensor,norm_tensor,blas.stream());
  }else{
   cuda::add(input,attention_projection_tensor,residual_tensor,blas.stream());
   cuda::rms_norm(residual_tensor,w_post,config.rms_norm_eps,norm_tensor,blas.stream());
  }
  const auto project_mlp = [&] {
   project(norm_tensor,weights.gate_proj,gate_tensor);
   project(norm_tensor,weights.up_proj,up_tensor);
  };
  if constexpr(fast && !quantized){
   if(count == 1 && packed.gate_up_rows){
    // A single [gate | up] row fits the existing scratch; SwiGLU overwrites only gate.
    const std::int64_t ws[]{packed.gate_up_rows,config.hidden_size}, ys[]{1,packed.gate_up_rows};
    const Tensor joined{weights.gate_proj.data,DType::BF16,ws,norm_tensor.device};
    auto projected=scratch(gate,ys);
    cuda::matmul(blas,norm_tensor,joined,projected);
    up_tensor.data=static_cast<std::uint16_t*>(gate)+intermediate;
   }else project_mlp();
  }else project_mlp();
  cuda::swiglu(gate_tensor,up_tensor,gate_tensor,blas.stream());
  project(gate_tensor,weights.down_proj,mlp_output_tensor);
  cuda::add(residual_tensor,mlp_output_tensor,output,blas.stream());
 }
};

template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
void CudaQwen3LayerT<Mode, Attention, Format>::decode_rows(const DecodeLayout& layout,
    const Tensor& input, Tensor& output, const cuda::graph_detail::DecodeRecording* capture) requires supports_batch {
    impl_->template forward<false, true>(0, 0, input, output, capture, &layout);
}

template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
CudaQwen3LayerT<Mode, Attention, Format>::CudaQwen3LayerT(const Qwen3Config& config,const Weights& weights,
 std::size_t layer,KVCacheGroupCuda& kv,Context& blas,std::size_t max_tokens)
 :CudaQwen3LayerT(config,weights,layer,kv,blas,max_tokens,{}){}
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
CudaQwen3LayerT<Mode, Attention, Format>::CudaQwen3LayerT(const Qwen3Config& config,const Weights& weights,
        std::size_t layer,KVCacheGroupCuda& kv,Context& blas,std::size_t max_tokens,
        std::span<std::byte> scratch)
 :impl_(std::make_unique<Impl>(config,weights,layer,kv,blas,max_tokens,scratch)){}
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
std::size_t CudaQwen3LayerT<Mode, Attention, Format>::scratch_bytes(const Qwen3Config& config,std::size_t max_tokens){
 return LayerLayout(config,max_tokens,quantized).bytes;
}
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
CudaQwen3LayerT<Mode, Attention, Format>::~CudaQwen3LayerT()=default;
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
void CudaQwen3LayerT<Mode, Attention, Format>::forward(SeqId id,Pos pos,const Tensor& input,Tensor& output){
 impl_->forward(id,pos,input,output);
}

#ifdef LEAF_ENABLE_CUDA_GRAPH
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
void CudaQwen3LayerT<Mode, Attention, Format>::record_decode(const cuda::graph_detail::DecodeRecording& recording, Pos position,
    const Tensor& input, Tensor& output) requires (Attention == CudaAttentionMode::FlashFast || Attention == CudaAttentionMode::FlashPaged) {
    impl_->template forward<true>(0, position, input, output, &recording);
}
#endif

template class CudaQwen3LayerT<ResidualNormMode::Separate>;
template class CudaQwen3LayerT<ResidualNormMode::Fused>;
template class CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::Flash>;
template class CudaQwen3LayerT<ResidualNormMode::Fused, CudaAttentionMode::Flash>;
template class CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged>;
template class CudaQwen3LayerT<ResidualNormMode::Fused, CudaAttentionMode::FlashPaged>;
template class CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::FlashBorrowed>;
template class CudaQwen3LayerT<ResidualNormMode::Fused, CudaAttentionMode::FlashBorrowed>;
template class CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast>;
template class CudaQwen3LayerT<ResidualNormMode::Fused, CudaAttentionMode::FlashFast>;
template class CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast, CudaWeightMode::W8>;
template class CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast, CudaWeightMode::W4>;
template class CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged, CudaWeightMode::W8>;
template class CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged, CudaWeightMode::W4>;

} // namespace leaf
