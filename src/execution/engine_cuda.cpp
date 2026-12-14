#include "engine_cuda.h"
#ifdef LEAF_ENABLE_CUDA_GRAPH
#include "executor_graph.h"
#endif

#include "kv_cache_cuda.h"
#include "kv_cache_paged_cuda.h"
#include "scheduler_fifo.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <deque>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace leaf {
namespace {
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
class DeviceBuffer{
public:
    explicit DeviceBuffer(std::size_t bytes){check(cudaMalloc(&data_,bytes),"cudaMalloc request buffer");}
    ~DeviceBuffer(){if(data_)cudaFree(data_);}
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    [[nodiscard]] void* data()const noexcept{return data_;}
private:
    void* data_=nullptr;
};

// All synchronous drivers use identical scheduler, sampling and I/O code.
// Only the executor and its KV owner differ, selected once at construction.
struct BatchRunner {
    const Qwen3Config& config;
    int device;
    std::size_t max_active_sequences,max_batch_tokens;
    bool chunked_prefill;
    cudaStream_t stream=nullptr;
    std::vector<std::vector<TokenId>> host_ids;
    std::vector<std::unique_ptr<DeviceBuffer>> device_ids;
    std::unique_ptr<DeviceBuffer> device_logits,device_sample;
    std::vector<std::array<std::int64_t,1>> batch_id_shapes;
    std::array<std::int64_t,2> batch_logit_shape{};
    std::vector<Tensor> batch_id_tensors,batch_logit_tensors;
    std::vector<TokenId> batch_sampled_ids;
    std::vector<std::optional<TokenId>> batch_samples;

    BatchRunner(const Qwen3Config& c, const auto& w, int ordinal,
                std::size_t max_active, std::size_t max_batch, bool chunked)
        :config(c),device(ordinal),max_active_sequences(max_active),
         max_batch_tokens(max_batch),chunked_prefill(chunked){
        if(device<0||w.layers.size()!=static_cast<std::size_t>(c.num_hidden_layers)||w.embedding.dtype!=DType::BF16||
           max_active_sequences==0||max_batch_tokens==0||max_batch_tokens>static_cast<std::size_t>(Qwen3Config::context_limit))
            throw std::invalid_argument("invalid CUDA Engine model or batch configuration");
        check(cudaSetDevice(device),"cudaSetDevice");
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create Engine stream");
    }
    BatchRunner(const BatchRunner&) = delete;
    ~BatchRunner(){
        if(stream){cudaSetDevice(device);cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}
    }
    void allocate_io(){
        const auto& c=config;
        host_ids.resize(max_active_sequences);
        device_ids.reserve(max_active_sequences);
        batch_id_shapes.resize(max_active_sequences);
        batch_id_tensors.resize(max_active_sequences);
        batch_logit_tensors.resize(max_active_sequences);
        batch_sampled_ids.resize(max_active_sequences);
        batch_samples.resize(max_active_sequences);
        for(std::size_t i=0;i<max_active_sequences;++i){
            host_ids[i].resize(Qwen3Config::context_limit);
            device_ids.push_back(std::make_unique<DeviceBuffer>(Qwen3Config::context_limit*sizeof(TokenId)));
            batch_id_tensors[i]={device_ids[i]->data(),DType::I32,batch_id_shapes[i],{Backend::CUDA,device}};
        }
        const auto logit_row_bytes=checked_multiply(static_cast<std::size_t>(c.vocab_size),sizeof(float));
        device_logits=std::make_unique<DeviceBuffer>(checked_multiply(max_active_sequences,logit_row_bytes));
        device_sample=std::make_unique<DeviceBuffer>(checked_multiply(max_active_sequences,sizeof(TokenId)));
        batch_logit_shape={1,c.vocab_size};
        for(std::size_t i=0;i<max_active_sequences;++i){
            auto* row=static_cast<std::byte*>(device_logits->data())+i*logit_row_bytes;
            batch_logit_tensors[i]={row,DType::F32,batch_logit_shape,{Backend::CUDA,device}};
        }
    }

    template<class Cache, class Submit, class Sync>
    std::vector<std::vector<TokenId>> run_batch(std::span<const Request> requests,
                                                Cache* kv, Submit submit, Sync sync){
        if(requests.empty())return {};
        SchedulerContinuous scheduler(config.eos_tokens,Qwen3Config::context_limit,
                                      max_active_sequences,max_active_sequences,max_batch_tokens,chunked_prefill);
        for(const auto& request:requests)scheduler.enqueue(request);
        std::vector<SeqId> prepared;
        prepared.reserve(requests.size());
        try{
            for(const auto& request:requests){
                if(scheduler.sequence(request.id).finished())continue;
                const auto capacity=static_cast<Pos>(scheduler.sequence(request.id).prompt_tokens().size())+
                                    request.max_new_tokens;
                kv->prepare_sequence(request.id,capacity);
                prepared.push_back(request.id);
            }

            while(scheduler.has_pending()){
                const auto batch=scheduler.next_batch();
                const auto count=batch.seq_ids.size();
                if(count==0||count>max_active_sequences||batch.token_positions.size()!=count||
                   batch.is_prefill.size()!=count||batch.sample_logits.size()!=count||batch.scheduled_len.size()!=count||
                   !batch.external_blocks.empty())
                    throw std::logic_error("continuous scheduler returned an invalid Batch");
                for(std::size_t row=0;row<count;++row){
                    const auto& sequence=scheduler.sequence(batch.seq_ids[row]);
                    std::span<const TokenId> tokens;
                    if(batch.is_prefill[row]){
                        const auto remaining=sequence.prefill_tokens();
                        const auto chunk=static_cast<std::size_t>(batch.scheduled_len[row]);
                        if(chunk>remaining.size())throw std::logic_error("scheduled prefill chunk exceeds remaining prompt");
                        tokens=remaining.first(chunk);
                    }else{
                        host_ids[row][0]=sequence.decode_input();
                        tokens=std::span<const TokenId>(host_ids[row].data(),1);
                    }
                    if(tokens.empty()||tokens.size()>Qwen3Config::context_limit||
                       batch.scheduled_len[row]!=static_cast<std::int32_t>(tokens.size()))
                        throw std::logic_error("continuous Batch token span differs from scheduled length");
                    for(std::size_t i=0;i<tokens.size();++i){
                        if(tokens[i]<0||tokens[i]>=config.vocab_size)
                            throw std::out_of_range("token ID outside model vocabulary");
                        host_ids[row][i]=tokens[i];
                    }
                    batch_id_shapes[row][0]=static_cast<std::int64_t>(tokens.size());
                    batch_id_tensors[row]={device_ids[row]->data(),DType::I32,batch_id_shapes[row],
                                           {Backend::CUDA,device},nullptr,-1};
                    check(cudaMemcpyAsync(device_ids[row]->data(),host_ids[row].data(),tokens.size_bytes(),
                                          cudaMemcpyHostToDevice,stream),"copy continuous batch token IDs");
                }
                submit(batch,
                    std::span<const Tensor>(batch_id_tensors.data(),count),
                    std::span<Tensor>(batch_logit_tensors.data(),count));
                const bool sample_every_row=std::ranges::all_of(batch.sample_logits,[](std::uint8_t flag){return flag!=0;});
                bool any_sample=false;
                if(sample_every_row){
                    const std::int64_t logits_shape[]{static_cast<std::int64_t>(count),config.vocab_size};
                    const std::int64_t samples_shape[]{static_cast<std::int64_t>(count)};
                    const Tensor logits{device_logits->data(),DType::F32,logits_shape,{Backend::CUDA,device}};
                    Tensor sampled{device_sample->data(),DType::I32,samples_shape,{Backend::CUDA,device}};
                    cuda::greedy(logits,sampled,stream);
                    check(cudaMemcpyAsync(batch_sampled_ids.data(),device_sample->data(),count*sizeof(TokenId),
                                          cudaMemcpyDeviceToHost,stream),"copy continuous batch samples");
                    any_sample=true;
                }else{
                    const std::int64_t sample_shape[]{1};
                    for(std::size_t row=0;row<count;++row){
                        batch_samples[row]=std::nullopt;
                        if(!batch.sample_logits[row])continue;
                        Tensor sampled{static_cast<std::byte*>(device_sample->data())+row*sizeof(TokenId),
                                       DType::I32,sample_shape,{Backend::CUDA,device}};
                        cuda::greedy(batch_logit_tensors[row],sampled,stream);
                        check(cudaMemcpyAsync(&batch_sampled_ids[row],sampled.data,sizeof(TokenId),
                                              cudaMemcpyDeviceToHost,stream),"copy chunk-final sample");
                        any_sample=true;
                    }
                }
                sync(any_sample?"complete continuous batch":"complete intermediate prefill chunks");
                for(std::size_t row=0;row<count;++row){
                    if(!batch.sample_logits[row]){batch_samples[row]=std::nullopt;continue;}
                    if(batch_sampled_ids[row]<0||batch_sampled_ids[row]>=config.vocab_size)
                        throw std::runtime_error("sampler returned token outside vocabulary");
                    batch_samples[row]=batch_sampled_ids[row];
                }
                scheduler.on_batch_done(batch,std::span<const std::optional<TokenId>>(batch_samples.data(),count));
            }
            sync("complete continuous request set before KV release");
            std::vector<std::vector<TokenId>> outputs;
            outputs.reserve(requests.size());
            for(const auto& request:requests)outputs.push_back(scheduler.take_finished(request.id));
            for(auto it=prepared.begin();it!=prepared.end();){
                kv->release_sequence(*it);
                it=prepared.erase(it);
            }
            return outputs;
        }catch(...){
            cudaStreamSynchronize(stream);
            for(const auto id:prepared){
                try{kv->release_sequence(id);}catch(...){}
            }
            throw;
        }
    }
};

// Same FIFO admission, ownership and sampling for eager and graph drivers.
// The owner supplies its cache and submission operation; the queue never
// inspects a weight format or changes an executor's mode.
struct OnlineRunner : BatchRunner {
    const std::size_t max_queued_requests;
    std::unique_ptr<SchedulerContinuous> online_scheduler;
    std::unordered_set<SeqId> online_ids,online_reserved,online_kv_prepared;
    std::unordered_map<SeqId,std::vector<TokenId>> online_results;
    std::deque<Request> admission_queue;
    bool online_failed=false;

    OnlineRunner(const Qwen3Config& c, const auto& weights, int ordinal, std::size_t active,
                 std::size_t batch, bool chunked, std::size_t queued)
        : BatchRunner(c, weights, ordinal, active, batch, chunked), max_queued_requests(queued) {}
    void require_no_online_requests()const{
        if(online_failed||!online_reserved.empty())
            throw std::logic_error("legacy generate APIs cannot run while an online session owns requests");
    }

    [[nodiscard]] std::size_t occupied_online_slots()const noexcept{
        return online_ids.size();
    }
    void activate_online_request(Request request, auto* kv){
        const auto id=request.id;
        const auto capacity=static_cast<Pos>(request.prompt_tokens.size())+request.max_new_tokens;
        bool scheduler_inserted=false,online_id_inserted=false,kv_prepared_now=false,prepared_set_inserted=false;
        try{
            online_scheduler->enqueue(std::move(request));scheduler_inserted=true;
            online_ids.insert(id);online_id_inserted=true;
            if(!online_scheduler->sequence(id).finished()){
                kv->prepare_sequence(id,capacity);kv_prepared_now=true;
                online_kv_prepared.insert(id);prepared_set_inserted=true;
            }
        }catch(...){
            if(prepared_set_inserted)online_kv_prepared.erase(id);
            if(kv_prepared_now){try{kv->release_sequence(id);}catch(...){}}
            if(online_id_inserted)online_ids.erase(id);
            if(scheduler_inserted){try{online_scheduler->cancel(id);}catch(...){}}
            throw;
        }
    }
    void activate_queued_requests(auto* kv){
        while(online_scheduler&&!admission_queue.empty()&&occupied_online_slots()<max_active_sequences){
            // Keep the original request in the queue until activation succeeds.
            activate_online_request(admission_queue.front(), kv);
            admission_queue.pop_front();
        }
    }
    void collect_online_finished(EnginePollResult& poll_result, auto* kv){
        if(!online_scheduler)return;
        for(;;){
            bool collected=false;
            for(auto it=online_ids.begin();it!=online_ids.end();){
                const auto id=*it;
                if(!online_scheduler->sequence(id).finished()){++it;continue;}
                auto tokens=online_scheduler->take_finished(id);
                if(online_kv_prepared.erase(id))kv->release_sequence(id);
                online_results.emplace(id,std::move(tokens));
                poll_result.completed.push_back(id);
                it=online_ids.erase(it);collected=true;
            }
            const auto queued_before=admission_queue.size();
            activate_queued_requests(kv);
            if(!collected&&queued_before==admission_queue.size())break;
        }
        std::ranges::sort(poll_result.completed);
    }

    void submit_request(Request request, auto* kv){
        if(online_failed)throw std::logic_error("online session failed; recreate the Engine");
        if(online_reserved.contains(request.id))throw std::invalid_argument("duplicate online request ID");
        const auto id=request.id;
        if(request.prompt_tokens.empty()||request.max_new_tokens<0)
            throw std::invalid_argument("online Request requires nonempty prompt and nonnegative budget");
        if(request.prompt_tokens.size()>static_cast<std::size_t>(Qwen3Config::context_limit)||
           request.max_new_tokens>Qwen3Config::context_limit-static_cast<Pos>(request.prompt_tokens.size()))
            throw std::length_error("online prompt plus generation budget exceeds context");
        if(request.max_new_tokens>0&&!chunked_prefill&&request.prompt_tokens.size()>max_batch_tokens)
            throw std::length_error("full prompt exceeds online per-batch token budget");
        for(const auto token:request.prompt_tokens)
            if(token<0||token>=config.vocab_size)throw std::out_of_range("online token ID outside vocabulary");
        if(!online_scheduler)
            online_scheduler=std::make_unique<SchedulerContinuous>(config.eos_tokens,Qwen3Config::context_limit,
                max_active_sequences,max_active_sequences,max_batch_tokens,chunked_prefill);
        const bool must_queue=!admission_queue.empty()||occupied_online_slots()>=max_active_sequences;
        if(must_queue&&admission_queue.size()>=max_queued_requests)
            throw std::length_error("online admission queue is full");
        online_reserved.insert(id);
        try{
            if(must_queue)admission_queue.push_back(std::move(request));
            else activate_online_request(std::move(request), kv);
        }catch(...){online_reserved.erase(id);throw;}
    }

    EnginePollResult poll(auto* kv, auto submit){
        if(online_failed)throw std::logic_error("online session failed; recreate the Engine");
        EnginePollResult result;
        if(!online_scheduler)return result;
        try{
            collect_online_finished(result, kv); // includes zero-budget requests
            if(!online_scheduler->has_pending())return result;
            const auto batch=online_scheduler->next_batch();
            const auto count=batch.seq_ids.size();
            if(count==0||count>max_active_sequences||batch.token_positions.size()!=count||
               batch.is_prefill.size()!=count||batch.sample_logits.size()!=count||
               batch.scheduled_len.size()!=count||!batch.external_blocks.empty())
                throw std::logic_error("online scheduler returned an invalid Batch");
            for(std::size_t row=0;row<count;++row){
                const auto& sequence=online_scheduler->sequence(batch.seq_ids[row]);
                std::span<const TokenId> tokens;
                if(batch.is_prefill[row]){
                    const auto remaining=sequence.prefill_tokens();
                    const auto length=static_cast<std::size_t>(batch.scheduled_len[row]);
                    if(length==0||length>remaining.size())throw std::logic_error("online prefill chunk exceeds cursor");
                    tokens=remaining.first(length);
                }else{
                    host_ids[row][0]=sequence.decode_input();
                    tokens=std::span<const TokenId>(host_ids[row].data(),1);
                }
                if(tokens.size()!=static_cast<std::size_t>(batch.scheduled_len[row]))
                    throw std::logic_error("online Batch input differs from scheduled length");
                for(std::size_t i=0;i<tokens.size();++i){
                    if(tokens[i]<0||tokens[i]>=config.vocab_size)
                        throw std::out_of_range("online sequence token ID outside vocabulary");
                    host_ids[row][i]=tokens[i];
                }
                batch_id_shapes[row][0]=static_cast<std::int64_t>(tokens.size());
                batch_id_tensors[row]={device_ids[row]->data(),DType::I32,batch_id_shapes[row],
                                       {Backend::CUDA,device},nullptr,-1};
                check(cudaMemcpyAsync(device_ids[row]->data(),host_ids[row].data(),tokens.size_bytes(),
                                      cudaMemcpyHostToDevice,stream),"copy online input IDs");
            }
            submit(batch,
                std::span<const Tensor>(batch_id_tensors.data(),count),
                std::span<Tensor>(batch_logit_tensors.data(),count));

            const bool all_sample=std::ranges::all_of(batch.sample_logits,[](std::uint8_t f){return f!=0;});
            bool any_sample=false;
            if(all_sample){
                const std::int64_t logits_shape[]{static_cast<std::int64_t>(count),config.vocab_size};
                const std::int64_t sampled_shape[]{static_cast<std::int64_t>(count)};
                const Tensor logits{device_logits->data(),DType::F32,logits_shape,{Backend::CUDA,device}};
                Tensor sampled{device_sample->data(),DType::I32,sampled_shape,{Backend::CUDA,device}};
                cuda::greedy(logits,sampled,stream);
                check(cudaMemcpyAsync(batch_sampled_ids.data(),device_sample->data(),count*sizeof(TokenId),
                                      cudaMemcpyDeviceToHost,stream),"copy online batch samples");
                any_sample=true;
            }else{
                const std::int64_t logits_shape[]{1,config.vocab_size},sample_shape[]{1};
                for(std::size_t row=0;row<count;++row){
                    batch_samples[row]=std::nullopt;
                    if(!batch.sample_logits[row])continue;
                    Tensor logits{batch_logit_tensors[row].data,DType::F32,logits_shape,{Backend::CUDA,device}};
                    Tensor sampled{static_cast<std::byte*>(device_sample->data())+row*sizeof(TokenId),
                                   DType::I32,sample_shape,{Backend::CUDA,device}};
                    cuda::greedy(logits,sampled,stream);
                    check(cudaMemcpyAsync(&batch_sampled_ids[row],sampled.data,sizeof(TokenId),
                                          cudaMemcpyDeviceToHost,stream),"copy online chunk sample");
                    any_sample=true;
                }
            }
            check(cudaStreamSynchronize(stream),any_sample?"complete online batch":"complete online intermediate chunks");
            for(std::size_t row=0;row<count;++row){
                if(!batch.sample_logits[row]){batch_samples[row]=std::nullopt;continue;}
                if(batch_sampled_ids[row]<0||batch_sampled_ids[row]>=config.vocab_size)
                    throw std::runtime_error("online sampler token outside vocabulary");
                batch_samples[row]=batch_sampled_ids[row];
            }
            online_scheduler->on_batch_done(batch,std::span<const std::optional<TokenId>>(batch_samples.data(),count));
            result.batch_executed=true;
            collect_online_finished(result, kv);
            return result;
        }catch(...){
            cudaStreamSynchronize(stream);
            online_failed=true; // partial device commit is fatal; do not retry this online session.
            throw;
        }
    }

    std::vector<TokenId> take_result(SeqId id){
        const auto found=online_results.find(id);
        if(found==online_results.end()){
            if(online_reserved.contains(id))throw std::logic_error("online request has not completed");
            throw std::out_of_range("unknown online request ID");
        }
        auto result=std::move(found->second);online_results.erase(found);online_reserved.erase(id);
        return result;
    }

    void cancel_request(SeqId id, auto* kv){
        if(online_failed)throw std::logic_error("online session failed; recreate the Engine");
        if(const auto completed=online_results.find(id);completed!=online_results.end()){
            online_results.erase(completed);online_reserved.erase(id);return;
        }
        const auto queued=std::ranges::find_if(admission_queue,[id](const Request& request){return request.id==id;});
        if(queued!=admission_queue.end()){
            admission_queue.erase(queued);online_reserved.erase(id);return;
        }
        if(!online_ids.contains(id))throw std::out_of_range("unknown online request ID");
        try{
            check(cudaStreamSynchronize(stream),"synchronize before online request cancel");
            online_scheduler->cancel(id);
            if(online_kv_prepared.contains(id)){
                kv->release_sequence(id);
                online_kv_prepared.erase(id);
            }
            online_ids.erase(id);online_reserved.erase(id);
        }catch(...){online_failed=true;throw;}
    }

    [[nodiscard]] bool has_online_requests()const noexcept{return !online_reserved.empty();}
};
} // namespace

template<CudaAttentionMode Attention>
struct CudaQwen3EngineT<Attention>::Impl : OnlineRunner {
    using Executor = CudaQwen3ExecutorT<ResidualNormMode::Separate, Attention>;
    const Tokenizer& tokenizer;
    std::unique_ptr<cuda::BlasContext> blas;
    static constexpr bool paged = Attention == CudaAttentionMode::FlashPaged;
    using Cache = std::conditional_t<paged, KVCachePagedCuda, KVCacheCuda>;
    std::unique_ptr<Cache> kv;
    std::unique_ptr<Executor> executor;

    Impl(const Qwen3Config& c,const DeviceModelWeights& w,const Tokenizer& t,int ordinal,
         std::size_t max_active,std::size_t max_batch,bool chunked,std::size_t max_queued)
        :OnlineRunner(c,w,ordinal,max_active,max_batch,chunked,max_queued),tokenizer(t){
        blas=std::make_unique<cuda::BlasContext>(stream);
        if constexpr (paged) {
            // The FIFO/continuous driver promises every admitted slot its full context.
            constexpr std::size_t block = 16;
            constexpr auto per_slot = (Qwen3Config::context_limit + block - 1) / block;
            kv = std::make_unique<Cache>(c.num_hidden_layers, c.num_key_value_heads, c.head_dim,
                max_active_sequences, Qwen3Config::context_limit, checked_multiply(max_active_sequences, per_slot),
                DType::BF16, device, stream, block);
        } else {
            kv = std::make_unique<Cache>(c.num_hidden_layers, c.num_key_value_heads, c.head_dim,
                max_active_sequences, Qwen3Config::context_limit, DType::BF16, device, stream);
        }
        executor=std::make_unique<Executor>(c,w,*kv,*blas,Qwen3Config::context_limit);
        allocate_io();
    }

    std::string generate(std::string_view prompt,Pos max_new_tokens){
        require_no_online_requests();
        auto prompt_tokens=tokenizer.encode(prompt);
        SchedulerFIFO scheduler(config.eos_tokens,Qwen3Config::context_limit);
        scheduler.enqueue(Request{1,std::move(prompt_tokens),max_new_tokens});
        if(!scheduler.has_pending())return tokenizer.decode(scheduler.take_finished(1));
        const auto capacity=static_cast<Pos>(scheduler.sequence(1).prompt_tokens().size())+max_new_tokens;
        kv->prepare_sequence(1,capacity);
        try{
            TokenId sampled=0;
            const auto run_forward=[&](SeqId seq_id,std::span<const TokenId> tokens,Pos position){
                if(tokens.empty()||tokens.size()>Qwen3Config::context_limit)
                    throw std::logic_error("invalid Engine batch");
                for(std::size_t i=0;i<tokens.size();++i){
                    if(tokens[i]<0||tokens[i]>=config.vocab_size)
                        throw std::out_of_range("token ID outside model vocabulary");
                    host_ids[0][i]=tokens[i];
                }
                check(cudaMemcpyAsync(device_ids[0]->data(),host_ids[0].data(),tokens.size_bytes(),
                                     cudaMemcpyHostToDevice,stream),"copy token IDs");
                const std::int64_t id_shape[]{static_cast<std::int64_t>(tokens.size())};
                const std::int64_t logits_shape[]{1,config.vocab_size};
                const std::int64_t sample_shape[]{1};
                const Tensor ids{device_ids[0]->data(),DType::I32,id_shape,{Backend::CUDA,device}};
                Tensor logits{device_logits->data(),DType::F32,logits_shape,{Backend::CUDA,device}};
                Tensor output_id{device_sample->data(),DType::I32,sample_shape,{Backend::CUDA,device}};
                executor->forward_tokens(seq_id,position,ids,logits);
                cuda::greedy(logits,output_id,stream);
                check(cudaMemcpyAsync(&sampled,device_sample->data(),sizeof(sampled),
                                     cudaMemcpyDeviceToHost,stream),"copy sampled token");
                check(cudaStreamSynchronize(stream),"complete Engine step");
                if(sampled<0||sampled>=config.vocab_size)
                    throw std::runtime_error("sampler returned token outside vocabulary");
            };

            while(scheduler.has_pending()){
                const auto batch=scheduler.next_batch();
                if(batch.seq_ids.size()!=1||batch.token_positions.size()!=1||batch.is_prefill.size()!=1||
                   batch.scheduled_len.size()!=1||batch.seq_ids.front()!=1||!batch.external_blocks.empty()||
                   batch.is_prefill.front()>1)
                    throw std::logic_error("unsupported FIFO batch shape");
                const auto& sequence=scheduler.sequence(batch.seq_ids.front());
                std::span<const TokenId> tokens;
                TokenId decode_token=0;
                if(batch.is_prefill.front())tokens=sequence.prefill_tokens();
                else{
                    decode_token=sequence.decode_input();
                    tokens=std::span<const TokenId>(&decode_token,1);
                }
                if(batch.scheduled_len.front()!=static_cast<std::int32_t>(tokens.size()))
                    throw std::logic_error("FIFO scheduled length differs from sequence input");
                run_forward(batch.seq_ids.front(),tokens,batch.token_positions.front());
                const std::array<std::optional<TokenId>,1> sampled_tokens{sampled};
                scheduler.on_batch_done(batch,sampled_tokens);
            }
            check(cudaStreamSynchronize(stream),"complete request before KV release");
            const auto generated=scheduler.take_finished(1);
            const auto result=tokenizer.decode(generated);
            kv->release_sequence(1);
            return result;
        }catch(...){
            cudaStreamSynchronize(stream);
            kv->release_sequence(1);
            throw;
        }
    }
    std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests){
        require_no_online_requests();
        return run_batch(requests,kv.get(),
            [this](const Batch& batch,std::span<const Tensor> ids,std::span<Tensor> logits){
                executor->forward_batch(batch,ids,logits);
            },
            [this](const char* action){check(cudaStreamSynchronize(stream),action);});
    }
    EnginePollResult poll() {
        return OnlineRunner::poll(kv.get(), [this](const Batch& batch, auto ids, auto logits) {
            executor->forward_batch(batch, ids, logits);
        });
    }
};

template<CudaAttentionMode Attention>
CudaQwen3EngineT<Attention>::CudaQwen3EngineT(const Qwen3Config& config,const DeviceModelWeights& weights,
                                 const Tokenizer& tokenizer,int device,
                                 std::size_t max_active_sequences,std::size_t max_batch_tokens,
                                 bool chunked_prefill,std::size_t max_queued_requests)
    :impl_(std::make_unique<Impl>(config,weights,tokenizer,device,max_active_sequences,max_batch_tokens,
                                  chunked_prefill,max_queued_requests)){}
template<CudaAttentionMode Attention>
CudaQwen3EngineT<Attention>::~CudaQwen3EngineT()=default;
template<CudaAttentionMode Attention>
std::string CudaQwen3EngineT<Attention>::generate(std::string_view prompt,Pos max_new_tokens){return impl_->generate(prompt,max_new_tokens);}
template<CudaAttentionMode Attention>
std::vector<std::vector<TokenId>> CudaQwen3EngineT<Attention>::generate_batch(std::span<const Request> requests){return impl_->generate_batch(requests);}
template<CudaAttentionMode Attention>
void CudaQwen3EngineT<Attention>::submit_request(Request request){impl_->submit_request(std::move(request), impl_->kv.get());}
template<CudaAttentionMode Attention>
EnginePollResult CudaQwen3EngineT<Attention>::poll(){return impl_->poll();}
template<CudaAttentionMode Attention>
std::vector<TokenId> CudaQwen3EngineT<Attention>::take_result(SeqId id){return impl_->take_result(id);}
template<CudaAttentionMode Attention>
void CudaQwen3EngineT<Attention>::cancel_request(SeqId id){impl_->cancel_request(id, impl_->kv.get());}
template<CudaAttentionMode Attention>
bool CudaQwen3EngineT<Attention>::has_online_requests()const noexcept{return impl_->has_online_requests();}

template class CudaQwen3EngineT<CudaAttentionMode::Naive>;
template class CudaQwen3EngineT<CudaAttentionMode::Flash>;
template class CudaQwen3EngineT<CudaAttentionMode::FlashBorrowed>;
template class CudaQwen3EngineT<CudaAttentionMode::FlashFast>;
template class CudaQwen3EngineT<CudaAttentionMode::FlashPaged>;

template<CudaWeightMode Format>
struct CudaQwen3QuantEngineT<Format>::Impl : BatchRunner {
    cuda::QuantBlasContext blas;
    KVCacheCuda kv;
    CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast, Format> executor;

    Impl(const Qwen3Config& c, const CudaQuantWeights& w, std::size_t active, std::size_t budget, bool chunked)
        : BatchRunner(c, w.weights(), w.device(), active, budget, chunked), blas(stream),
          kv(c.num_hidden_layers, c.num_key_value_heads, c.head_dim, active,
             Qwen3Config::context_limit, DType::BF16, device, stream),
          executor(c, w.weights(), kv, blas) {
        allocate_io();
    }
    std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests) {
        return run_batch(requests, &kv,
            [this](const Batch& batch, std::span<const Tensor> ids, std::span<Tensor> logits){
                executor.forward_batch(batch, ids, logits);
            },
            [this](const char* action){check(cudaStreamSynchronize(stream), action);});
    }
};

template<CudaWeightMode Format>
CudaQwen3QuantEngineT<Format>::CudaQwen3QuantEngineT(const Qwen3Config& config, const CudaQuantWeights& weights,
        std::size_t active, std::size_t budget, bool chunked)
    : impl_(std::make_unique<Impl>(config, weights, active, budget, chunked)) {}
template<CudaWeightMode Format>
CudaQwen3QuantEngineT<Format>::~CudaQwen3QuantEngineT() = default;
template<CudaWeightMode Format>
std::vector<std::vector<TokenId>> CudaQwen3QuantEngineT<Format>::generate_batch(std::span<const Request> requests) {
    return impl_->generate_batch(requests);
}
template class CudaQwen3QuantEngineT<CudaWeightMode::W8>;
template class CudaQwen3QuantEngineT<CudaWeightMode::W4>;

#ifdef LEAF_ENABLE_CUDA_GRAPH
struct CudaQwen3DynamicGraphEngine::Impl : OnlineRunner {
    using Graph = CudaQwen3GraphExecutor;
    // Only partition scheduler-owned rows: sequence IDs are unique, and I/O
    // has already been validated and bound to disjoint engine-owned buffers.
    struct Group {
        static constexpr std::size_t limit = cuda::batch_detail::max_rows;
        Batch batch;
        std::array<Tensor, limit> inputs{}, outputs{};
        Group() {
            batch.seq_ids.reserve(limit);
            batch.token_positions.reserve(limit);
            batch.scheduled_len.reserve(limit);
            batch.is_prefill.reserve(limit);
            batch.sample_logits.reserve(limit);
        }
        void clear() {
            batch.seq_ids.clear();
            batch.token_positions.clear();
            batch.scheduled_len.clear();
            batch.is_prefill.clear();
            batch.sample_logits.clear();
        }
        void add(const Batch& source, std::size_t i, const Tensor& input, const Tensor& output) {
            const auto j = batch.seq_ids.size();
            inputs[j] = input;
            outputs[j] = output;
            batch.seq_ids.push_back(source.seq_ids[i]);
            batch.token_positions.push_back(source.token_positions[i]);
            batch.scheduled_len.push_back(source.scheduled_len[i]);
            batch.is_prefill.push_back(source.is_prefill[i]);
            batch.sample_logits.push_back(source.sample_logits[i]);
        }
        Graph::Path submit(Graph& executor) {
            const auto n = batch.seq_ids.size();
            return executor.forward_batch(batch, {inputs.data(), n}, {outputs.data(), n});
        }
    };
    struct MixedPlan {
        Group prefill, decode;
        bool prepare(const Batch& batch, std::span<const Tensor> ids, std::span<Tensor> logits) {
            if (ids.size() < 3 || ids.size() > Group::limit) return false;
            const auto count = static_cast<std::size_t>(std::ranges::count(batch.is_prefill, 0));
            if (count < 2 || count == ids.size()) return false;
            prefill.clear();
            decode.clear();
            for (std::size_t i = 0; i < ids.size(); ++i)
                (batch.is_prefill[i] ? prefill : decode).add(batch, i, ids[i], logits[i]);
            return true;
        }
    };
    Graph graph;
    DynamicGraphStats last;
    std::unique_ptr<MixedPlan> mixed;
    static Graph::PositionMode mode(const DynamicGraphOptions& options) {
        if (options.group_mixed_decode && !options.batch_decode)
            throw std::invalid_argument("mixed grouping requires batched decode graphs");
        return options.batch_decode ? Graph::PositionMode::Batched : Graph::PositionMode::Dynamic;
    }

    Impl(const Qwen3Config& c, const DeviceModelWeights& w, DynamicGraphOptions options, int ordinal)
        : OnlineRunner(c, w, ordinal, options.max_active_sequences, options.max_batch_tokens,
                       options.chunked_prefill, options.max_queued_requests),
          graph(c, w, stream, max_active_sequences, Qwen3Config::context_limit, {},
                CudaAttentionMode::FlashFast, mode(options)),
          mixed(options.group_mixed_decode ? std::make_unique<MixedPlan>() : nullptr) {
        allocate_io();
        last.buckets = graph.graph_count();
    }
    Impl(const Qwen3Config& c, const CudaQuantWeights& w, DynamicGraphOptions options)
        : OnlineRunner(c, w.weights(), w.device(), options.max_active_sequences, options.max_batch_tokens,
                       options.chunked_prefill, options.max_queued_requests),
          graph(c, w, stream, max_active_sequences, Qwen3Config::context_limit, mode(options)),
          mixed(options.group_mixed_decode ? std::make_unique<MixedPlan>() : nullptr) {
        allocate_io();
        last.buckets = graph.graph_count();
    }
    void forward(const Batch& batch, std::span<const Tensor> ids, std::span<Tensor> logits, DynamicGraphStats& counts) {
        if (mixed && mixed->prepare(batch, ids, logits)) {
            // Both groups write the original logit rows. Sample once in the
            // scheduler's order after both submissions; never rerun the batch.
            (void)mixed->prefill.submit(graph);
            const auto rows = mixed->decode.batch.seq_ids.size();
            if (mixed->decode.submit(graph) == Graph::Path::Replay) {
                ++counts.replay_batches;
                counts.replay_rows += rows;
                ++counts.mixed_replay_batches;
                counts.mixed_replay_rows += rows;
            } else {
                counts.eager_decode_rows += rows;
            }
            return;
        }
        if (graph.forward_batch(batch, ids, logits) == Graph::Path::Replay) {
            ++counts.replay_batches;
            counts.replay_rows += ids.size();
        } else {
            counts.eager_decode_rows += std::ranges::count(batch.is_prefill, 0);
        }
    }
    std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests) {
        require_no_online_requests();
        DynamicGraphStats counts{graph.graph_count()};
        auto tokens = run_batch(requests, &graph,
            [&](const Batch& batch, std::span<const Tensor> ids, std::span<Tensor> logits) {
                forward(batch, ids, logits, counts);
            }, [this](const char*) { graph.synchronize(); });
        last = counts;
        return tokens;
    }
    void submit_request(Request request) {
        const bool first = !has_online_requests();
        OnlineRunner::submit_request(std::move(request), &graph);
        if (first) last = DynamicGraphStats{graph.graph_count()};
    }
    EnginePollResult poll() {
        auto counts = last;
        auto result = OnlineRunner::poll(&graph, [&](const Batch& batch, auto ids, auto logits) {
            forward(batch, ids, logits, counts);
        });
        last = counts;
        return result;
    }
};

CudaQwen3DynamicGraphEngine::CudaQwen3DynamicGraphEngine(const Qwen3Config& config, const DeviceModelWeights& weights,
                                                       DynamicGraphOptions options, int device)
    : impl_(std::make_unique<Impl>(config, weights, options, device)) {}
CudaQwen3DynamicGraphEngine::CudaQwen3DynamicGraphEngine(const Qwen3Config& config, const CudaQuantWeights& weights,
                                                       DynamicGraphOptions options)
    : impl_(std::make_unique<Impl>(config, weights, options)) {}
CudaQwen3DynamicGraphEngine::~CudaQwen3DynamicGraphEngine() = default;
std::vector<std::vector<TokenId>> CudaQwen3DynamicGraphEngine::generate_batch(std::span<const Request> requests) {
    return impl_->generate_batch(requests);
}
void CudaQwen3DynamicGraphEngine::submit_request(Request request) { impl_->submit_request(std::move(request)); }
EnginePollResult CudaQwen3DynamicGraphEngine::poll() { return impl_->poll(); }
std::vector<TokenId> CudaQwen3DynamicGraphEngine::take_result(SeqId id) { return impl_->take_result(id); }
void CudaQwen3DynamicGraphEngine::cancel_request(SeqId id) { impl_->cancel_request(id, &impl_->graph); }
bool CudaQwen3DynamicGraphEngine::has_online_requests() const noexcept { return impl_->has_online_requests(); }
DynamicGraphStats CudaQwen3DynamicGraphEngine::stats() const noexcept { return impl_->last; }

struct CudaQwen3FastGraphEngine::Impl : BatchRunner {
    CudaQwen3GraphExecutor graph;
    std::size_t replays = 0;

    Impl(const Qwen3Config& c, const DeviceModelWeights& w, std::span<const Pos> positions,
         int ordinal, std::size_t max_active, std::size_t max_batch, bool chunked)
        : BatchRunner(c,w,ordinal,max_active,max_batch,chunked),
          graph(c,w,stream,max_active,Qwen3Config::context_limit,positions,CudaAttentionMode::FlashFast) {
        allocate_io();
    }
    std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests) {
        replays = 0;
        return run_batch(requests,&graph,
            [this](const Batch& batch,std::span<const Tensor> ids,std::span<Tensor> logits){
                if (graph.forward_batch(batch,ids,logits) == CudaQwen3GraphExecutor::Path::Replay) ++replays;
            },
            [this](const char*){graph.synchronize();});
    }
};

CudaQwen3FastGraphEngine::CudaQwen3FastGraphEngine(const Qwen3Config& config, const DeviceModelWeights& weights,
        std::span<const Pos> positions, int device, std::size_t max_active, std::size_t max_batch, bool chunked)
    : impl_(std::make_unique<Impl>(config,weights,positions,device,max_active,max_batch,chunked)) {}
CudaQwen3FastGraphEngine::~CudaQwen3FastGraphEngine() = default;
std::vector<std::vector<TokenId>> CudaQwen3FastGraphEngine::generate_batch(std::span<const Request> requests) {
    return impl_->generate_batch(requests);
}
std::size_t CudaQwen3FastGraphEngine::last_replay_count() const noexcept { return impl_->replays; }
#endif
} // namespace leaf
