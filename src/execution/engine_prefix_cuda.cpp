#include "engine_prefix_cuda.h"

#include "kv_cache_prefix_cuda.h"
#include "kv_cache_paged_cuda.h"
#include "sampler_cuda.h"
#include "prefix_admission.h"
#ifdef LEAF_ENABLE_CUDA_GRAPH
#include "executor_graph.h"
#endif

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>

namespace leaf {
namespace {
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
const Qwen3Config& validate(const Qwen3Config& config,const auto& weights,
    const PrefixCacheOptions& options,int device,std::size_t active,std::size_t batch){
    if(device<0||active==0||batch==0||batch>static_cast<std::size_t>(Qwen3Config::context_limit)||
       weights.layers.size()!=static_cast<std::size_t>(config.num_hidden_layers)||weights.embedding.dtype!=DType::BF16||
       options.pool_blocks==0||options.max_cached_blocks==0||options.max_cached_blocks>options.pool_blocks||options.model_identity.empty())
        throw std::invalid_argument("invalid Prefix Engine configuration");
    switch (options.execution) {
        case PrefixExecution::Naive:
        case PrefixExecution::FlashPaged:
        case PrefixExecution::FlashPagedBatch: break;
        case PrefixExecution::FlashPagedGraph:
        case PrefixExecution::FlashPagedBatchGraph:
#ifndef LEAF_ENABLE_CUDA_GRAPH
            throw std::invalid_argument("Prefix graph requires ENABLE_CUDA_GRAPH=ON");
#else
            break;
#endif
        default: throw std::invalid_argument("unknown Prefix execution mode");
    }
    return config;
}
const Qwen3Config& validate(const Qwen3Config& config, const CudaQuantWeights& owner,
    const PrefixCacheOptions& options, int device, std::size_t active, std::size_t batch) {
    if (owner.device() != device) throw std::invalid_argument("Prefix weights and device differ");
    if (owner.format() != CudaQuantWeights::Format::W8 && owner.format() != CudaQuantWeights::Format::W4LS3)
        throw std::invalid_argument("quantized Prefix requires W8 or calibrated W4-LS3");
    if (options.execution == PrefixExecution::Naive)
        throw std::invalid_argument("quantized Prefix requires a paged FLASH mode");
    return validate(config, owner.weights(), options, device, active, batch);
}
class Stream {
public:
    explicit Stream(int ordinal):device_(ordinal){
        check(cudaSetDevice(device_),"select Prefix Engine device");
        check(cudaStreamCreateWithFlags(&value_,cudaStreamNonBlocking),"create Prefix Engine stream");
    }
    ~Stream(){if(value_){cudaSetDevice(device_);cudaStreamSynchronize(value_);cudaStreamDestroy(value_);}}
    Stream(const Stream&)=delete;Stream& operator=(const Stream&)=delete;
    cudaStream_t get()const noexcept{return value_;}
private:int device_;cudaStream_t value_=nullptr;
};
class Buffer {
public:
    Buffer(std::size_t bytes,cudaStream_t stream):stream_(stream){check(cudaMalloc(&data_,bytes),"allocate Prefix Engine staging");}
    ~Buffer(){if(data_){cudaStreamSynchronize(stream_);cudaFree(data_);}}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    void* data()const noexcept{return data_;}
private:void* data_=nullptr;cudaStream_t stream_;
};
}

struct CudaQwen3PrefixEngine::Impl {
    const Qwen3Config& config;
    const Tokenizer& tokenizer;
    int device;
    std::size_t max_active,max_batch,block=16;
    const std::size_t pool_blocks;
    bool chunked,failed=false;
    PrefixGenerationStats last;
    Stream stream;
    KVCachePagedWithPrefixCuda cache;
    // Construct exactly one executor. Its workspace and graph must be
    // destroyed before the borrowed page pool and stream.
    std::variant<std::monostate, cuda::BlasContext, cuda::QuantBlasContext> blas;
    std::variant<std::monostate, CudaQwen3Executor, CudaQwen3FlashPagedExecutor,
                 CudaQwen3W8PagedExecutor, CudaQwen3W4PagedExecutor> eager;
#ifdef LEAF_ENABLE_CUDA_GRAPH
    std::unique_ptr<CudaQwen3GraphExecutor> graph;
#endif
    std::vector<std::vector<TokenId>> host_ids;
    std::vector<std::unique_ptr<Buffer>> device_ids;
    Buffer logits,samples;
    std::vector<std::array<std::int64_t,1>> id_shapes;
    std::array<std::int64_t,2> logit_shape;
    std::vector<Tensor> input_rows,logit_rows;
    std::vector<TokenId> sampled_ids;
    std::vector<std::optional<TokenId>> results;
    SchedulerContinuous online;
    SchedulerCacheAware waiting;
    std::unordered_map<SeqId, std::size_t> active_pages;
    std::unordered_map<SeqId, std::vector<TokenId>> completed;

    template<class Model>
    Impl(const Qwen3Config& c,const Model& weights,const Tokenizer& t,PrefixCacheOptions options,
         int ordinal,std::size_t active,std::size_t batch,bool chunks)
        :config(validate(c,weights,options,ordinal,active,batch)),tokenizer(t),device(ordinal),
         max_active(active),max_batch(batch),pool_blocks(options.pool_blocks),chunked(chunks),stream(device),
         cache(c.num_hidden_layers,c.num_key_value_heads,c.head_dim,active,Qwen3Config::context_limit,
               options.pool_blocks,options.max_cached_blocks,std::move(options.model_identity),DType::BF16,device,stream.get(),block),
         host_ids(active),
         logits(checked_multiply(checked_multiply(active,static_cast<std::size_t>(c.vocab_size)),sizeof(float)),stream.get()),
         samples(checked_multiply(active,sizeof(TokenId)),stream.get()),id_shapes(active),logit_shape{1,c.vocab_size},
         input_rows(active),logit_rows(active),sampled_ids(active),results(active),
         online(c.eos_tokens,Qwen3Config::context_limit,active,active,batch,chunks),
         waiting(options.max_queued_requests,options.max_bypasses,batch){
#ifdef LEAF_ENABLE_CUDA_GRAPH
        if (options.execution == PrefixExecution::FlashPagedGraph ||
            options.execution == PrefixExecution::FlashPagedBatchGraph) {
            using Mode = CudaQwen3GraphExecutor::PositionMode;
            const auto mode = options.execution == PrefixExecution::FlashPagedBatchGraph ? Mode::Batched : Mode::Dynamic;
            graph = std::make_unique<CudaQwen3GraphExecutor>(c, weights, cache.execution_pool(), mode);
        } else
#endif
        if constexpr (std::is_same_v<Model, CudaQuantWeights>) {
            auto& context = blas.emplace<cuda::QuantBlasContext>(stream.get());
            const auto bind = [&]<class E>() {
                if (options.execution == PrefixExecution::FlashPagedBatch)
                    eager.emplace<E>(c, weights.weights(), cache.execution_pool(), context,
                        Qwen3Config::context_limit, std::min<std::size_t>(active, cuda::batch_detail::max_rows));
                else eager.emplace<E>(c, weights.weights(), cache, context);
            };
            if (weights.format() == CudaQuantWeights::Format::W8)
                bind.template operator()<CudaQwen3W8PagedExecutor>();
            else bind.template operator()<CudaQwen3W4PagedExecutor>();
        } else {
            auto& context = blas.emplace<cuda::BlasContext>(stream.get());
            if (options.execution == PrefixExecution::FlashPagedBatch)
                eager.emplace<CudaQwen3FlashPagedExecutor>(c, weights, cache.execution_pool(), context,
                    Qwen3Config::context_limit, std::min<std::size_t>(active, cuda::batch_detail::max_rows));
            else if (options.execution == PrefixExecution::FlashPaged)
                eager.emplace<CudaQwen3FlashPagedExecutor>(c, weights, cache, context);
            else
                eager.emplace<CudaQwen3Executor>(c, weights, cache, context);
        }
        device_ids.reserve(active);
        const auto row_bytes=static_cast<std::size_t>(c.vocab_size)*sizeof(float);
        for(std::size_t row=0;row<active;++row){
            host_ids[row].resize(Qwen3Config::context_limit);
            device_ids.push_back(std::make_unique<Buffer>(Qwen3Config::context_limit*sizeof(TokenId),stream.get()));
            input_rows[row]={device_ids[row]->data(),DType::I32,id_shapes[row],{Backend::CUDA,device}};
            logit_rows[row]={static_cast<std::byte*>(logits.data())+row*row_bytes,DType::F32,logit_shape,{Backend::CUDA,device}};
        }
    }
    void require_ready()const{
        if(failed)throw std::logic_error("Prefix Engine execution failed; recreate it");
        int current=-1;check(cudaGetDevice(&current),"query Prefix Engine device");
        if(current!=device)throw std::invalid_argument("Prefix Engine device is not current");
    }
    void preflight(std::span<const Request> requests)const{
        if(requests.size()>max_active)throw std::length_error("Prefix Engine finite request set exceeds active limit");
        std::unordered_set<SeqId> ids;ids.reserve(requests.size());
        for(const auto& request:requests){
            if(!ids.insert(request.id).second)throw std::invalid_argument("duplicate Prefix Engine request ID");
            const Sequence validation(request.id,request.prompt_tokens,request.max_new_tokens,config.eos_tokens,Qwen3Config::context_limit);
            for(const auto token:request.prompt_tokens)
                if(token<0||token>=config.vocab_size)throw std::out_of_range("Prefix Engine token outside vocabulary");
            (void)validation;
        }
    }
    bool has_online_requests() const noexcept {
        return !completed.empty() || (!failed && (!active_pages.empty() || !waiting.empty()));
    }
    void require_idle() const {
        require_ready();
        if (has_online_requests()) throw std::logic_error("online Prefix requests still owned");
    }
    using Admission = detail::PrefixAdmission<KVCachePagedWithPrefixCuda>;
    using Cost = SchedulerCacheAware::Cost;

    void fail_online() noexcept {
        failed = true;
        try { cache.synchronize(); } catch (...) {}
        for (const auto& [id, pages] : active_pages) {
            if (pages) { try { cache.release_sequence(id); } catch (...) {} }
        }
        active_pages.clear();
    }
    void activate(Admission& snapshot, const Request& r, Cost cost) {
        // Mark the owner immediately after prepare, before any fallible bind.
        auto [owner, inserted] = active_pages.emplace(r.id, 0);
        if (!inserted) throw std::logic_error("duplicate active prefix owner");
        if (r.max_new_tokens) {
            cache.prepare_sequence(r.id, static_cast<Pos>(r.prompt_tokens.size()) + r.max_new_tokens);
            owner->second = snapshot.pages(r);
            if (snapshot.bind(r, cost)) ++last.eviction_passes;
        }
        online.enqueue_cached(r, static_cast<Pos>(cost.reused_tokens), block);
        ++last.requests;
        last.cache_hits += cost.reused_tokens != 0;
        last.reused_tokens += cost.reused_tokens;
    }
    void submit(Request r) {
        require_ready();
        if (active_pages.contains(r.id) || completed.contains(r.id) || waiting.contains(r.id))
            throw std::invalid_argument("duplicate online Prefix ID");
        preflight(std::span<const Request>(&r, 1));
        Admission snapshot(cache, pool_blocks, active_pages);
        if (snapshot.pages(r) > pool_blocks) throw std::length_error("request exceeds Prefix block pool");
        const bool can_activate = waiting.empty() && active_pages.size() < max_active;
        const auto cost = can_activate ? snapshot.inspect(r) : Cost{};
        const bool now = can_activate && cost.additional_blocks <= snapshot.available();
        // A queued request cannot rely on an index entry surviving until promotion.
        if (r.max_new_tokens && !chunked && r.prompt_tokens.size() - (now ? cost.reused_tokens : 0) > max_batch)
            throw std::length_error("online Prefix prompt exceeds batch token budget");
        if (!now) {
            waiting.enqueue(std::move(r));
            return;
        }
        if (!has_online_requests()) last = {};
        try { activate(snapshot, r, cost); }
        catch (...) { fail_online(); throw; }
    }
    void collect_and_promote(EnginePollResult& result) {
        for (auto it = active_pages.begin(); it != active_pages.end();) {
            const auto id = it->first;
            if (!online.sequence(id).finished()) { ++it; continue; }
            auto tokens = online.take_finished(id);
            if (it->second) cache.release_sequence(id);
            it = active_pages.erase(it);
            completed.emplace(id, std::move(tokens));
            result.completed.push_back(id);
        }
        while (!waiting.empty() && active_pages.size() < max_active) {
            Admission snapshot(cache, pool_blocks, active_pages);
            const bool promoted = waiting.promote_one(snapshot.available(),
                [&](const Request& r) { return snapshot.inspect(r); },
                [&](const Request& r, Cost cost) {
                    activate(snapshot, r, cost);
                    if (!r.max_new_tokens) {
                        completed.emplace(r.id, online.take_finished(r.id));
                        active_pages.erase(r.id);
                        result.completed.push_back(r.id);
                    }
                });
            if (!promoted) {
                if (!online.has_pending()) throw std::logic_error("stalled online Prefix queue");
                break;
            }
        }
    }
    EnginePollResult poll() {
        require_ready();
        EnginePollResult result;
        try {
            collect_and_promote(result);
            if (online.has_pending()) {
                bool submitted = false;
                execute_batch(online, last, submitted);
                result.batch_executed = true;
                collect_and_promote(result);
            }
            std::ranges::sort(result.completed);
            return result;
        } catch (...) { fail_online(); throw; }
    }
    std::vector<TokenId> take(SeqId id) {
        auto it = completed.find(id);
        if (it == completed.end()) {
            require_ready();
            if (active_pages.contains(id) || waiting.contains(id))
                throw std::logic_error("online Prefix request is not complete");
            throw std::out_of_range("unknown online Prefix request");
        }
        auto tokens = std::move(it->second);
        completed.erase(it);
        return tokens;
    }
    void cancel(SeqId id) {
        if (completed.erase(id)) return;
        require_ready();
        if (waiting.cancel(id)) return;
        const auto it = active_pages.find(id);
        if (it == active_pages.end()) throw std::out_of_range("unknown online Prefix request");
        try {
            online.cancel(id);
            if (it->second) cache.release_sequence(id);
            active_pages.erase(it);
        } catch (...) { fail_online(); throw; }
    }

    std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests,
        std::span<FirstTokenTime> first_token_times={},std::chrono::steady_clock::time_point start={}){
        require_idle();preflight(requests); // Invalid inputs never mutate cache state.
        std::vector<FirstTokenTime> measured(first_token_times.size());
        SchedulerContinuous scheduler(config.eos_tokens,Qwen3Config::context_limit,max_active,max_active,max_batch,chunked);
        std::vector<std::vector<TokenId>> outputs(requests.size());
        std::vector<SeqId> prepared;prepared.reserve(requests.size());
        PrefixGenerationStats stats;stats.requests=requests.size();
        std::size_t reserved_unallocated=0;
        std::unordered_set<BlockId> bound_blocks;
        bool submitted=false;
        try{
            for(const auto& request:requests){
                if(request.max_new_tokens==0){scheduler.enqueue(request);continue;}
                const auto capacity=request.prompt_tokens.size()+static_cast<std::size_t>(request.max_new_tokens);
                cache.prepare_sequence(request.id,static_cast<Pos>(capacity));prepared.push_back(request.id);
                const auto hit=cache.layer(0).find_cached_blocks(request.prompt_tokens,block);
                bool caller_retained=false;
                try{
                    if(!hit.empty()){
                        cache.layer(0).retain_blocks(hit);caller_retained=true;
                        cache.bind_prefix(request.id,hit);caller_retained=false;
                    }
                    // Validate the logical suffix before changing index ownership.
                    scheduler.enqueue_cached(request,static_cast<Pos>(hit.size()*block),block);
                    const auto pages=capacity/block+(capacity%block!=0),needed=pages-hit.size();
                    bound_blocks.insert(hit.begin(),hit.end());
                    // Only this finite request set can own non-index pages here.
                    // Shared prefix pages count once; each writable tail needs its own pages.
                    const auto available=pool_blocks-bound_blocks.size();
                    if(reserved_unallocated>available||needed>available-reserved_unallocated)
                        throw std::length_error("Prefix Engine block pool cannot reserve request capacity");
                    reserved_unallocated+=needed;
                    if(!hit.empty()){++stats.cache_hits;stats.reused_tokens+=hit.size()*block;}
                }catch(...){
                    if(caller_retained){try{cache.layer(0).release_blocks(hit);}catch(...){failed=true;}}
                    throw;
                }
            }
            if(cache.free_blocks()<reserved_unallocated){
                ++stats.eviction_passes;
                if(!cache.reclaim_for(reserved_unallocated))
                    throw std::length_error("Prefix Engine block pool cannot reserve request capacity");
            }
            while(scheduler.has_pending()) execute_batch(scheduler,stats,submitted,requests,measured,start);
            cache.synchronize();
            for(std::size_t i=0;i<requests.size();++i)outputs[i]=scheduler.take_finished(requests[i].id);
            while(!prepared.empty()){cache.release_sequence(prepared.back());prepared.pop_back();}
            std::ranges::copy(measured,first_token_times.begin());
            last=stats;
            return outputs;
        }catch(...){
            if(submitted)failed=true;
            try{cache.synchronize();}catch(...){failed=true;}
            while(!prepared.empty()){
                try{cache.release_sequence(prepared.back());}catch(...){failed=true;}
                prepared.pop_back();
            }
            throw;
        }
    }

    bool forward(const Batch& batch, std::span<const Tensor> ids, std::span<Tensor> out) {
#ifdef LEAF_ENABLE_CUDA_GRAPH
        if (graph) return graph->forward_batch(batch, ids, out) == CudaQwen3GraphExecutor::Path::Replay;
#endif
        std::visit([&](auto& bound) {
            if constexpr (std::is_same_v<std::decay_t<decltype(bound)>, std::monostate>)
                throw std::logic_error("missing Prefix executor");
            else bound.forward_batch(batch, ids, out);
        }, eager);
        return false;
    }

    void execute_batch(SchedulerContinuous& scheduler, PrefixGenerationStats& stats, bool& submitted,
                       std::span<const Request> requests = {}, std::span<FirstTokenTime> measured = {},
                       std::chrono::steady_clock::time_point start = {}) {
        const auto batch=scheduler.next_batch();const auto count=batch.seq_ids.size();
        if(count==0||count>max_active)throw std::logic_error("Prefix scheduler returned invalid row count");
        for(std::size_t row=0;row<count;++row){
            const auto& sequence=scheduler.sequence(batch.seq_ids[row]);
            std::span<const TokenId> tokens;
            if(batch.is_prefill[row]){
                const auto remaining=sequence.prefill_tokens();const auto length=static_cast<std::size_t>(batch.scheduled_len[row]);
                if(length==0||length>remaining.size())throw std::logic_error("Prefix prefill chunk exceeds remaining prompt");
                tokens=remaining.first(length);
            }else{host_ids[row][0]=sequence.decode_input();tokens=std::span<const TokenId>(host_ids[row].data(),1);}
            if(tokens.empty()||tokens.size()!=static_cast<std::size_t>(batch.scheduled_len[row]))
                throw std::logic_error("Prefix batch input differs from scheduled length");
            for(std::size_t i=0;i<tokens.size();++i)host_ids[row][i]=tokens[i];
            id_shapes[row][0]=static_cast<std::int64_t>(tokens.size());
            submitted=true; // Includes staging copies; every subsequent execution failure is fatal.
            check(cudaMemcpyAsync(device_ids[row]->data(),host_ids[row].data(),tokens.size_bytes(),
                                  cudaMemcpyHostToDevice,stream.get()),"stage Prefix batch token IDs");
            results[row]=std::nullopt;
        }
        const bool replay = forward(batch, std::span(input_rows).first(count), std::span(logit_rows).first(count));
        const bool sample_all=std::ranges::all_of(batch.sample_logits,[](std::uint8_t flag){return flag!=0;});
        if(sample_all){
            const std::int64_t ls[]{static_cast<std::int64_t>(count),config.vocab_size},ss[]{static_cast<std::int64_t>(count)};
            const Tensor all_logits{logits.data(),DType::F32,ls,{Backend::CUDA,device}};
            Tensor all_samples{samples.data(),DType::I32,ss,{Backend::CUDA,device}};
            cuda::greedy(all_logits,all_samples,stream.get());
            check(cudaMemcpyAsync(sampled_ids.data(),samples.data(),count*sizeof(TokenId),cudaMemcpyDeviceToHost,stream.get()),"read Prefix batch samples");
        }else{
            const std::int64_t ss[]{1};
            for(std::size_t row=0;row<count;++row){
                if(!batch.sample_logits[row])continue;
                Tensor sample{static_cast<std::byte*>(samples.data())+row*sizeof(TokenId),DType::I32,ss,{Backend::CUDA,device}};
                cuda::greedy(logit_rows[row],sample,stream.get());
                check(cudaMemcpyAsync(&sampled_ids[row],sample.data,sizeof(TokenId),cudaMemcpyDeviceToHost,stream.get()),"read Prefix final-chunk sample");
            }
        }
        cache.synchronize();
        const auto first_sample_elapsed=!measured.empty() && [&]{
            for(std::size_t row=0;row<count;++row)
                if(batch.is_prefill[row]&&batch.sample_logits[row])return true;
            return false;
        }() ? std::chrono::steady_clock::now()-start : std::chrono::steady_clock::duration{};
        for(std::size_t row=0;row<count;++row){
            if(batch.sample_logits[row]){
                if(sampled_ids[row]<0||sampled_ids[row]>=config.vocab_size)throw std::runtime_error("Prefix sampler token outside vocabulary");
                results[row]=sampled_ids[row];
            }
            if(batch.is_prefill[row]&&batch.sample_logits[row]){
                if(!measured.empty()){
                    const auto request=std::ranges::find(requests,batch.seq_ids[row],&Request::id);
                    if(request==requests.end())throw std::logic_error("Prefix batch ID not found in requests");
                    measured[static_cast<std::size_t>(request-requests.begin())]=first_sample_elapsed;
                }
                const auto prompt=scheduler.sequence(batch.seq_ids[row]).prompt_tokens();
                cache.publish_prefix(batch.seq_ids[row],prompt,static_cast<Pos>(prompt.size()));++stats.published_requests;
            }
        }
        scheduler.on_batch_done(batch,std::span<const std::optional<TokenId>>(results.data(),count));
        for (std::size_t row = 0; row < count; ++row) {
            if (batch.is_prefill[row]) stats.prefill_tokens += batch.scheduled_len[row];
            else ++stats.decode_tokens;
        }
        if (replay) {
            ++stats.replay_batches;
            stats.replay_rows += count;
        } else {
            stats.eager_decode_rows += std::ranges::count(batch.is_prefill, 0);
        }
    }
};

CudaQwen3PrefixEngine::CudaQwen3PrefixEngine(const Qwen3Config& config,const DeviceModelWeights& weights,
    const Tokenizer& tokenizer,PrefixCacheOptions options,int device,std::size_t active,std::size_t batch,bool chunked)
    :impl_(std::make_unique<Impl>(config,weights,tokenizer,std::move(options),device,active,batch,chunked)){}
CudaQwen3PrefixEngine::CudaQwen3PrefixEngine(const Qwen3Config& config, const CudaQuantWeights& weights,
    const Tokenizer& tokenizer, PrefixCacheOptions options, int device, std::size_t active, std::size_t batch, bool chunked)
    : impl_(std::make_unique<Impl>(config, weights, tokenizer, std::move(options), device, active, batch, chunked)) {}
CudaQwen3PrefixEngine::~CudaQwen3PrefixEngine()=default;
std::vector<std::vector<TokenId>> CudaQwen3PrefixEngine::generate_batch(std::span<const Request> requests){return impl_->generate_batch(requests);}
std::vector<std::vector<TokenId>> CudaQwen3PrefixEngine::generate_batch(
    std::span<const Request> requests,std::span<FirstTokenTime> first_token_times){
    const auto start=std::chrono::steady_clock::now();
    if(first_token_times.size()!=requests.size())throw std::invalid_argument("first-token times must match request count");
    return impl_->generate_batch(requests,first_token_times,start);
}
std::string CudaQwen3PrefixEngine::generate(std::string_view prompt,Pos max_new_tokens){
    const std::array<Request,1> requests{Request{1,impl_->tokenizer.encode(prompt),max_new_tokens}};
    return impl_->tokenizer.decode(impl_->generate_batch(requests).front());
}
void CudaQwen3PrefixEngine::submit_request(Request request){impl_->submit(std::move(request));}
EnginePollResult CudaQwen3PrefixEngine::poll(){return impl_->poll();}
std::vector<TokenId> CudaQwen3PrefixEngine::take_result(SeqId id){return impl_->take(id);}
void CudaQwen3PrefixEngine::cancel_request(SeqId id){impl_->cancel(id);}
bool CudaQwen3PrefixEngine::has_online_requests()const noexcept{return impl_->has_online_requests();}
void CudaQwen3PrefixEngine::clear_prefix_cache(){
    impl_->require_idle();
    try{impl_->cache.evict_prefixes(0);}catch(...){impl_->failed=true;throw;}
}
PrefixGenerationStats CudaQwen3PrefixEngine::stats()const noexcept{
    auto stats=impl_->last;stats.cached_blocks=impl_->cache.cached_blocks();stats.free_blocks=impl_->cache.free_blocks();stats.failed=impl_->failed;return stats;
}

} // namespace leaf
