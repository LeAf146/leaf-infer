#include "qwen3_executor_cuda.h"
#include "kv_cache_paged_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace leaf {
namespace {
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
bool overlaps(const void* a,std::size_t a_bytes,const void* b,std::size_t b_bytes){
    const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
    return x<=y?y-x<a_bytes:x-y<b_bytes;
}
}

// Keep writable pool addresses private to this translation unit. The
// by-value input packet is copied by CUDA, not borrowed from a future batch.
class cuda::batch_detail::DenseAccess {
public:
    static DenseKV plan(KVCacheCuda& cache, const Batch& batch, std::span<const Tensor> ids,
                        std::span<Tensor> outputs, Inputs& packet, Staged* staged) {
        auto layout = cache.decode_layout(staged->rows);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto id = batch.seq_ids[i];
            const auto pos = batch.token_positions[i];
            if (ids[i].rank != -1 || outputs[i].rank != -1 ||
                reinterpret_cast<std::uintptr_t>(outputs[i].data) % alignof(float))
                throw std::invalid_argument("invalid decode row storage");
            cache.check_decode_row(id, pos, ids[i], outputs[i]);
            packet.tokens[i] = static_cast<const TokenId*>(ids[i].data);
            packet.rows[i] = {pos, cache.slot_offset(id)};
            if (pos + 1 < flash_split_min_kv) layout.scalar = true;
            else layout.split = true;
        }
        return layout;
    }
    static DenseKV capture_layout(KVCacheCuda& cache, Staged* staged) {
        auto layout = cache.decode_layout(staged->rows);
        // CTAs select the reduction by the device position, not the capture position.
        layout.scalar = layout.split = true;
        return layout;
    }
    static void commit(KVCacheCuda& cache, const Batch& batch) {
        cache.commit_rows(batch.seq_ids, batch.token_positions);
    }
};

class cuda::batch_detail::PagedAccess {
public:
    static PagedRows plan(KVCachePagedCuda& cache, const Batch& batch, std::span<const Tensor> ids,
                          std::span<Tensor> outputs, Inputs& packet, Staged* staged) {
        auto layout = cache.decode_layout(staged->rows);
        std::size_t needed = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto pos = batch.token_positions[i];
            if (pos <= 0 || ids[i].rank != -1 || outputs[i].rank != -1 ||
                reinterpret_cast<std::uintptr_t>(outputs[i].data) % alignof(float))
                throw std::invalid_argument("invalid paged decode input");
            needed += cache.check_batch_row(batch.seq_ids[i], pos, 1, ids[i], &outputs[i]);
            packet.tokens[i] = static_cast<const TokenId*>(ids[i].data);
        }
        cache.check_batch_budget(needed);
        return layout;
    }
    static PagedRows capture_layout(KVCachePagedCuda& cache, Staged* staged) {
        return cache.decode_layout(staged->rows, true);
    }
    static void prepare(KVCachePagedCuda& cache, const Batch& batch, Inputs& packet) {
        for (std::size_t i = 0; i < batch.seq_ids.size(); ++i) {
            const auto pos = batch.token_positions[i];
            packet.rows[i] = {pos, cache.stage_table_row(batch.seq_ids[i], pos)};
        }
    }
    static void commit(KVCachePagedCuda& cache, const Batch& batch) {
        for (std::size_t i = 0; i < batch.seq_ids.size(); ++i)
            cache.commit_decode(batch.seq_ids[i], batch.token_positions[i]);
    }
    static void fail(KVCachePagedCuda& cache) { cache.fail_decode(); }
};

template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
struct CudaQwen3ExecutorT<Mode, Attention, Format>::Impl {
    using Layer = CudaQwen3LayerT<Mode, Attention, Format>;
    const Qwen3Config config;
    const Weights& weights;
    Context& blas;
    std::size_t max_tokens,hidden;
    int device;
    void* workspace=nullptr;
    std::vector<std::unique_ptr<Layer>> layers;
    std::size_t allocation_bytes=0,first_offset=0,second_offset=0,last_offset=0;
    DecodeCache* decode_cache = nullptr;
    std::size_t max_decode_rows = 1, scratch_offset = 0;
    bool decode_failed = false;

    Impl(const Qwen3Config& c,const Weights& w,KVCacheGroupCuda& cache,
         Context& context,std::size_t max_t, DecodeCache* owner = nullptr, std::size_t rows = 1)
        :config(c),weights(w),blas(context),max_tokens(max_t),
         hidden(static_cast<std::size_t>(c.hidden_size)),device(context.device()),
         decode_cache(owner),max_decode_rows(rows){
        if constexpr (Format == CudaWeightMode::W4) {
            if (owner && w.format != CudaQuantWeights::Format::W4LS3)
                throw std::invalid_argument("batched W4 decode requires calibrated W4-LS3 weights");
        }
        if (!rows || rows > cuda::batch_detail::max_rows || rows > max_t)
            throw std::invalid_argument("decode row capacity must be in 1..min(8, max_tokens)");
        if (rows > 1 && (c.num_attention_heads != 16 || c.num_key_value_heads != 8 || c.head_dim != 128 ||
                         !std::isfinite(c.rope_theta) || c.rope_theta <= 0))
            throw std::invalid_argument("batched decode requires Qwen3 16/8 heads of dimension 128");
        if(c.weight_dtype!=DType::BF16||w.layers.size()!=static_cast<std::size_t>(c.num_hidden_layers)||
           w.embedding.dtype!=DType::BF16||w.final_norm.dtype!=DType::BF16||
           !std::ranges::equal(w.embedding.shape,std::array<std::int64_t,2>{c.vocab_size,c.hidden_size})||
           !std::ranges::equal(w.final_norm.shape,std::array<std::int64_t,1>{c.hidden_size})||
           cache.layers()!=w.layers.size()||cache.device()!=device||cache.stream()!=context.stream()||
           cache.dtype()!=DType::BF16||max_tokens==0||max_tokens>Qwen3Config::context_limit||max_tokens>cache.max_tokens())
            throw std::invalid_argument("Qwen3 Executor configuration mismatch");
        int current=-1;check(cudaGetDevice(&current),"cudaGetDevice");
        if(current!=device)throw std::invalid_argument("Qwen3 Executor device is not current");
        const auto hidden_bytes=checked_multiply(checked_multiply(max_tokens,hidden),sizeof(std::uint16_t));
        auto cursor=std::size_t{0};
        const auto add_region=[&](std::size_t bytes){
            if(cursor>std::numeric_limits<std::size_t>::max()-255)
                throw std::overflow_error("Executor workspace alignment overflow");
            cursor=(cursor+255)&~std::size_t{255};const auto offset=cursor;
            if(bytes>std::numeric_limits<std::size_t>::max()-cursor)
                throw std::overflow_error("Executor workspace size overflow");
            cursor+=bytes;return offset;
        };
        first_offset=add_region(hidden_bytes);
        second_offset=add_region(hidden_bytes);
        const auto last_bytes = checked_multiply(hidden, sizeof(std::uint16_t));
        last_offset = add_region(rows > 1 ? std::max(last_bytes, sizeof(cuda::batch_detail::Staged)) : last_bytes);
        // The final-norm row of serial execution holds metadata for batched decode.
        // Layer scratch holds packed [B,vocab] logits after the final residual add.
        const auto scratch_bytes=Layer::scratch_bytes(c,max_tokens);
        const auto score_bytes = rows > 1 ? checked_multiply(rows, checked_multiply(c.vocab_size, sizeof(float))) : 0;
        scratch_offset = add_region(std::max(scratch_bytes, score_bytes));
        allocation_bytes=cursor;
        check(cudaMalloc(&workspace,allocation_bytes),"allocate Executor workspace");
        try{
            const std::span scratch(static_cast<std::byte*>(workspace)+scratch_offset,scratch_bytes);
            layers.reserve(w.layers.size());
            for(std::size_t i=0;i<w.layers.size();++i){
                auto layer=std::unique_ptr<Layer>(new Layer(c,w.layers[i],i,cache,context,max_tokens,scratch));
                layers.push_back(std::move(layer));
            }
        }catch(...){cudaFree(workspace);workspace=nullptr;throw;}
    }
    ~Impl(){
        if(workspace){
            cudaSetDevice(device);
            cudaStreamSynchronize(blas.stream());
            layers.clear();
            cudaFree(workspace);
        }
    }

    [[nodiscard]] std::size_t validate_input(Pos position,const Tensor& ids)const{
        if(ids.device!=Device{Backend::CUDA,device}||ids.dtype!=DType::I32||ids.quant||ids.shape.size()!=1||
           ids.shape[0]<=0||!ids.data||reinterpret_cast<std::uintptr_t>(ids.data)%alignof(TokenId)!=0)
            throw std::invalid_argument("Executor expects nonempty CUDA I32 token IDs");
        const auto count=static_cast<std::size_t>(ids.shape[0]);
        if(position<0||count>max_tokens||position>static_cast<Pos>(max_tokens)-static_cast<Pos>(count))
            throw std::length_error("Executor token range exceeds context capacity");
        return count;
    }
    void validate_logits(const Tensor& logits)const{
        const std::int64_t expected[]{1,config.vocab_size};
        if(logits.device!=Device{Backend::CUDA,device}||logits.dtype!=DType::F32||logits.quant||
           !std::ranges::equal(logits.shape,expected)||!logits.data)
            throw std::invalid_argument("Executor logits must be CUDA FP32 [1,vocab]");
    }
    cuda::batch_detail::ReplayBuffers buffers() const {
        auto* base = static_cast<std::byte*>(workspace);
        return {reinterpret_cast<cuda::batch_detail::Staged*>(base + last_offset),
                reinterpret_cast<float*>(base + scratch_offset)};
    }
    void batch_body(const typename Layer::DecodeLayout& layout, std::int64_t n,
                    const cuda::graph_detail::DecodeRecording* recording) requires supports_batch {
        const auto [staged, result] = buffers();
        const std::int64_t ts[]{n}, hs[]{n, config.hidden_size}, ys[]{n, config.vocab_size};
        const Device gpu{Backend::CUDA, device};
        auto* base = static_cast<std::byte*>(workspace);
        const Tensor tokens{staged->tokens, DType::I32, ts, gpu};
        Tensor current{base + first_offset, DType::BF16, hs, gpu};
        Tensor next{base + second_offset, DType::BF16, hs, gpu};
        Tensor scores{result, DType::F32, ys, gpu};
        const auto table = weights.embedding.tensor(device);
        cuda::embedding_lookup(table, tokens, current, blas.stream());
        for (auto& layer : layers) {
            layer->decode_rows(layout, current, next, recording);
            std::swap(current, next);
        }
        cuda::rms_norm(current, weights.final_norm.tensor(device), config.rms_norm_eps, next, blas.stream());
        if constexpr (Format == CudaWeightMode::BF16) cuda::matmul(blas, next, table, scores);
        else blas.project_logits(next, table, scores);
    }
    void decode_rows(const Batch& batch, std::span<const Tensor> ids, std::span<Tensor> outputs)
        requires supports_batch {
        static constexpr bool paged = Attention == CudaAttentionMode::FlashPaged;
        using Access = std::conditional_t<paged, cuda::batch_detail::PagedAccess, cuda::batch_detail::DenseAccess>;
        using namespace cuda::batch_detail;
        Inputs packet{};
        const auto [staged, scores] = buffers();
        const auto layout = Access::plan(*decode_cache, batch, ids, outputs, packet, staged);
        try {
            if constexpr (paged) Access::prepare(*decode_cache, batch, packet);
            stage(packet, staged, static_cast<int>(ids.size()), blas.stream());
            batch_body(layout, static_cast<std::int64_t>(ids.size()), nullptr);
            for (std::size_t i = 0; i < ids.size(); ++i)
                check(cudaMemcpyAsync(outputs[i].data, scores + i * config.vocab_size,
                                      config.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, blas.stream()),
                      "scatter decode logits");
            Access::commit(*decode_cache, batch);
        } catch (...) {
            if constexpr (paged) Access::fail(*decode_cache);
            decode_failed = true;
            throw;
        }
    }
    template<bool Recording = false>
    void forward(SeqId id,Pos position,const Tensor& ids,Tensor* logits,
                 [[maybe_unused]] const cuda::graph_detail::DecodeRecording* recording = nullptr){
        static_assert(!Recording || Attention == CudaAttentionMode::FlashFast || Attention == CudaAttentionMode::FlashPaged);
        const auto count=validate_input(position,ids);
        if(logits)validate_logits(*logits);
        auto* base=static_cast<std::byte*>(workspace);
        const std::int64_t input_shape[]{static_cast<std::int64_t>(count),static_cast<std::int64_t>(hidden)};
        Tensor first{base+first_offset,DType::BF16,input_shape,{Backend::CUDA,device}};
        Tensor second{base+second_offset,DType::BF16,input_shape,{Backend::CUDA,device}};
        const Tensor table=weights.embedding.tensor(device);
        cuda::embedding_lookup(table,ids,first,blas.stream());
        Tensor* current=&first;Tensor* next=&second;
        for(auto& layer:layers){
#ifdef LEAF_ENABLE_CUDA_GRAPH
            if constexpr(Recording) layer->record_decode(*recording,position,*current,*next);
            else
#endif
                layer->forward(id,position,*current,*next);
            std::swap(current,next);
        }
        if(!logits)return;
        const auto* final_input=static_cast<const std::byte*>(current->data)+(count-1)*hidden*sizeof(std::uint16_t);
        const std::int64_t last_shape[]{1,static_cast<std::int64_t>(hidden)};
        Tensor last_in{const_cast<std::byte*>(final_input),DType::BF16,last_shape,{Backend::CUDA,device}};
        Tensor last_out{base+last_offset,DType::BF16,last_shape,{Backend::CUDA,device}};
        const Tensor final_norm=weights.final_norm.tensor(device);
        cuda::rms_norm(last_in,final_norm,config.rms_norm_eps,last_out,blas.stream());
        if constexpr(Format == CudaWeightMode::BF16) cuda::matmul(blas,last_out,table,*logits);
        else blas.project_logits(last_out,table,*logits);
    }
};

template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
CudaQwen3ExecutorT<Mode, Attention, Format>::CudaQwen3ExecutorT(const Qwen3Config& config,const Weights& weights,
                                           KVCacheGroupCuda& kv,Context& blas,std::size_t max_tokens)
    :impl_(std::make_unique<Impl>(config,weights,kv,blas,max_tokens)){}
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
CudaQwen3ExecutorT<Mode, Attention, Format>::CudaQwen3ExecutorT(const Qwen3Config& config, const Weights& weights,
    DecodeCache& cache, Context& blas, std::size_t max_tokens, std::size_t max_decode_rows)
    requires (supports_batch)
    : impl_(std::make_unique<Impl>(config, weights, cache, blas, max_tokens, &cache, max_decode_rows)) {}
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
CudaQwen3ExecutorT<Mode, Attention, Format>::~CudaQwen3ExecutorT()=default;
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
void CudaQwen3ExecutorT<Mode, Attention, Format>::forward_tokens(SeqId id,Pos pos,const Tensor& ids,Tensor& logits){
    if (impl_->decode_failed) throw std::logic_error("batched decode failed; recreate the executor and KV");
    impl_->forward(id,pos,ids,&logits);
}
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
void CudaQwen3ExecutorT<Mode, Attention, Format>::forward_batch(const Batch& batch,std::span<const Tensor> token_ids,
                                           std::span<Tensor> logits_out){
    if (impl_->decode_failed) throw std::logic_error("batched decode failed; recreate the executor and KV");
    const auto count=batch.seq_ids.size();
    if(count==0||batch.token_positions.size()!=count||batch.is_prefill.size()!=count||
       batch.sample_logits.size()!=count||batch.scheduled_len.size()!=count||
       token_ids.size()!=count||logits_out.size()!=count||!batch.external_blocks.empty())
        throw std::invalid_argument("invalid CUDA executor Batch shape");
    for(std::size_t i=0;i<count;++i){
        for(std::size_t j=0;j<i;++j)
            if(batch.seq_ids[i]==batch.seq_ids[j])throw std::invalid_argument("duplicate sequence in CUDA Batch");
        if(batch.is_prefill[i]>1||batch.sample_logits[i]>1||batch.scheduled_len[i]<=0||
           (batch.is_prefill[i]==0&&(batch.scheduled_len[i]!=1||batch.sample_logits[i]!=1))||
           (batch.is_prefill[i]==1&&batch.sample_logits[i]==0&&batch.scheduled_len[i]<=0))
            throw std::invalid_argument("invalid CUDA Batch stage, sampling flag, or scheduled length");
        const auto input_count=impl_->validate_input(batch.token_positions[i],token_ids[i]);
        if(input_count!=static_cast<std::size_t>(batch.scheduled_len[i]))
            throw std::invalid_argument("CUDA Batch scheduled length differs from token IDs");
        if(batch.sample_logits[i])impl_->validate_logits(logits_out[i]);
    }
    for(std::size_t i=0;i<count;++i){
        if(!batch.sample_logits[i])continue;
        const auto output_bytes=tensor_byte_size(logits_out[i].dtype,logits_out[i].shape);
        for(std::size_t j=0;j<count;++j)
            if(overlaps(logits_out[i].data,output_bytes,token_ids[j].data,
                        tensor_byte_size(token_ids[j].dtype,token_ids[j].shape)))
                throw std::invalid_argument("CUDA Batch logits overlap a token input");
        for(std::size_t j=0;j<i;++j)
            if(batch.sample_logits[j]&&overlaps(logits_out[i].data,output_bytes,logits_out[j].data,
                tensor_byte_size(logits_out[j].dtype,logits_out[j].shape)))
                throw std::invalid_argument("CUDA Batch logits rows overlap");
    }
    if constexpr (supports_batch) {
        if (count > 1 && count <= impl_->max_decode_rows && std::ranges::none_of(batch.is_prefill, [](auto f){ return f != 0; })) {
            impl_->decode_rows(batch, token_ids, logits_out);
            return;
        }
    }
    for(std::size_t i=0;i<count;++i)
        impl_->forward(batch.seq_ids[i],batch.token_positions[i],token_ids[i],
                       batch.sample_logits[i]?&logits_out[i]:nullptr);
}

#ifdef LEAF_ENABLE_CUDA_GRAPH
template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
cuda::batch_detail::ReplayBuffers CudaQwen3ExecutorT<Mode, Attention, Format>::record_batch(
    const cuda::graph_detail::DecodeRecording& recording, std::size_t width)
    requires supports_batch {
    static constexpr bool paged = Attention == CudaAttentionMode::FlashPaged;
    using Access = std::conditional_t<paged, cuda::batch_detail::PagedAccess, cuda::batch_detail::DenseAccess>;
    auto* owner = [&] {
        if constexpr (paged) return recording.pages;
        else return recording.dense;
    }();
    if (width < 2 || width > impl_->max_decode_rows || !owner || owner != impl_->decode_cache)
        throw std::logic_error("invalid batch recording");
    const auto io = impl_->buffers();
    const auto layout = Access::capture_layout(*owner, io.staged);
    impl_->batch_body(layout, static_cast<std::int64_t>(width), &recording);
    return io;
}

template<ResidualNormMode Mode, CudaAttentionMode Attention, CudaWeightMode Format>
void CudaQwen3ExecutorT<Mode, Attention, Format>::record_decode(const cuda::graph_detail::DecodeRecording& recording, Pos position,
    const Tensor& ids, Tensor& logits) requires (Attention == CudaAttentionMode::FlashFast || Attention == CudaAttentionMode::FlashPaged) {
    impl_->template forward<true>(0, position, ids, &logits, &recording);
}
#endif

template class CudaQwen3ExecutorT<ResidualNormMode::Separate>;
template class CudaQwen3ExecutorT<ResidualNormMode::Fused>;
template class CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::Flash>;
template class CudaQwen3ExecutorT<ResidualNormMode::Fused, CudaAttentionMode::Flash>;
template class CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged>;
template class CudaQwen3ExecutorT<ResidualNormMode::Fused, CudaAttentionMode::FlashPaged>;
template class CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashBorrowed>;
template class CudaQwen3ExecutorT<ResidualNormMode::Fused, CudaAttentionMode::FlashBorrowed>;
template class CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast>;
template class CudaQwen3ExecutorT<ResidualNormMode::Fused, CudaAttentionMode::FlashFast>;
template class CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast, CudaWeightMode::W8>;
template class CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast, CudaWeightMode::W4>;
template class CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged, CudaWeightMode::W8>;
template class CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged, CudaWeightMode::W4>;

} // namespace leaf
