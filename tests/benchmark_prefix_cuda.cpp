#include "engine_prefix_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <span>
#include <utility>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace leaf;
constexpr std::size_t pool_blocks=96,cache_budget=64;
constexpr std::size_t passes=3;
constexpr double mib=1024.0*1024.0;
void check(cudaError_t status){
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
std::size_t device_used(){
    std::size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));return total-free;
}
struct Run {
    double ms;
    PrefixGenerationStats stats;
    std::size_t used_bytes;
    std::vector<std::vector<TokenId>> outputs;
    std::vector<CudaQwen3PrefixEngine::FirstTokenTime> first;
};
Run measure(CudaQwen3PrefixEngine& engine,std::span<const Request> requests){
    std::vector<CudaQwen3PrefixEngine::FirstTokenTime> first(requests.size());
    const auto start=std::chrono::steady_clock::now();
    auto outputs=engine.generate_batch(requests,first);
    const auto end=std::chrono::steady_clock::now();
    return {std::chrono::duration<double,std::milli>(end-start).count(),engine.stats(),device_used(),std::move(outputs),std::move(first)};
}
void print(const char* scenario,std::size_t pass,const char* phase,const Run& run){
    const auto& s=run.stats;
    std::size_t output_tokens=0;
    for(const auto& tokens:run.outputs)output_tokens+=tokens.size();
    std::cout<<scenario<<','<<pass<<','<<phase<<','<<run.ms<<',';
    for(std::size_t i=0;i<run.first.size();++i){
        if(i)std::cout<<';';
        std::cout<<std::chrono::duration<double,std::milli>(*run.first[i]).count();
    }
    std::cout<<','<<s.cache_hits<<','<<s.reused_tokens<<','
             <<s.prefill_tokens<<','<<s.decode_tokens<<','<<output_tokens<<','<<s.eviction_passes<<','
             <<s.cached_blocks<<','<<s.free_blocks<<','<<run.used_bytes/mib<<'\n';
}
void benchmark(CudaQwen3PrefixEngine& engine,const char* name,std::span<const Request> requests){
    std::size_t prompt_tokens=0;
    for(const auto& request:requests)prompt_tokens+=request.prompt_tokens.size();
    // Exactly one reusable long prefix; short prompts are all less than a page.
    const auto reused=(requests.front().prompt_tokens.size()-1)/16*16;
    const auto verify=[&](const Run& cold,const Run& hot){
        for(const auto* run:{&cold,&hot}){
            if(run->first.size()!=requests.size()||std::ranges::any_of(run->first,[&](const auto& time){
                return !time||*time<=std::chrono::steady_clock::duration::zero()||
                       std::chrono::duration<double,std::milli>(*time).count()>run->ms;
            }))throw std::runtime_error("missing or out-of-range first-token observation");
        }
        if(cold.outputs.size()!=requests.size()||cold.outputs!=hot.outputs||
           std::ranges::any_of(hot.outputs,[](const auto& ids){return ids.empty();})||
           cold.stats.cache_hits!=0||cold.stats.reused_tokens!=0||cold.stats.prefill_tokens!=prompt_tokens||
           hot.stats.cache_hits!=1||hot.stats.reused_tokens!=reused||hot.stats.prefill_tokens!=prompt_tokens-reused||
           cold.stats.decode_tokens!=hot.stats.decode_tokens||cold.stats.eviction_passes!=0||hot.stats.eviction_passes!=0||
           cold.stats.free_blocks!=pool_blocks-reused/16||hot.stats.free_blocks!=cold.stats.free_blocks||
           cold.stats.cached_blocks!=reused/16||hot.stats.cached_blocks!=cold.stats.cached_blocks)
            throw std::runtime_error(std::string(name)+": unexpected output, reuse or block accounting");
    };
    engine.clear_prefix_cache();
    const auto warmup_cold=measure(engine,requests),warmup_hot=measure(engine,requests);
    verify(warmup_cold,warmup_hot);
    std::array<double,passes> cold_ms{},hot_ms{};
    for(std::size_t pass=0;pass<passes;++pass){
        engine.clear_prefix_cache(); // Not part of the cold request's latency.
        const auto cold=measure(engine,requests),hot=measure(engine,requests);
        verify(cold,hot);
        print(name,pass+1,"cold",cold);print(name,pass+1,"hot",hot);
        cold_ms[pass]=cold.ms;hot_ms[pass]=hot.ms;
    }
    std::ranges::sort(cold_ms);std::ranges::sort(hot_ms);
    std::cout<<"# median "<<name<<" cold_ms="<<cold_ms[passes/2]<<" hot_ms="<<hot_ms[passes/2]<<'\n';
    engine.clear_prefix_cache();
    if(engine.stats().free_blocks!=pool_blocks||engine.stats().cached_blocks!=0)
        throw std::runtime_error("benchmark leaked KV blocks after clearing the index");
}
// A and B each leave 32 indexed pages and need 33 pages when cold.
// With 64 physical pages a cold switch must evict the other prefix; with 66,
// both prefixes and the active tail fit without eviction.
using PressureOutputs=std::array<std::vector<TokenId>,2>;
PressureOutputs benchmark_pressure(const Qwen3Config& config,const DeviceModelWeights& weights,
                                  const Tokenizer& tokenizer,std::size_t pool,
                                  const std::array<Request,2>& requests){
    constexpr std::size_t prefix_pages=32,page_tokens=16;
    const char* name=pool==64?"pressure64":"pressure66";
    CudaQwen3PrefixEngine engine(config,weights,tokenizer,{pool,64,"Qwen3-0.6B-pressure"},0,1,128,true);
    PressureOutputs baseline;
    std::array<std::array<double,passes>,4> first_ms{},total_ms{};
    for(std::size_t pass=0;pass<=passes;++pass){
        engine.clear_prefix_cache();
        for(std::size_t step=0;step<4;++step){
            const auto which=step%2;
            const auto& request=requests[which];
            const auto run=measure(engine,std::span(&request,1));
            const auto& stats=run.stats;
            const bool hit=pool==66&&step>=2;
            const std::size_t evictions=pool==64&&step!=0?1:0;
            const auto cached=prefix_pages*(pool==66&&step!=0?2:1);
            const auto reused=hit?prefix_pages*page_tokens:0;
            if(run.outputs.size()!=1||run.outputs.front().empty()||run.first.size()!=1||!run.first.front()||stats.failed||
               stats.cache_hits!=static_cast<std::size_t>(hit)||stats.reused_tokens!=reused||
               stats.prefill_tokens!=request.prompt_tokens.size()-reused||stats.eviction_passes!=evictions||
               stats.cached_blocks!=cached||stats.free_blocks!=pool-cached)
                throw std::runtime_error(std::string(name)+": unexpected hit, eviction or block accounting");
            const auto ttft=std::chrono::duration<double,std::milli>(*run.first.front()).count();
            if(ttft<=0||ttft>run.ms||stats.decode_tokens+1!=run.outputs.front().size())
                throw std::runtime_error(std::string(name)+": invalid first-token time or decode count");
            if(pass==0&&step<2)baseline[which]=run.outputs.front();
            if(run.outputs.front()!=baseline[which])throw std::runtime_error(std::string(name)+": pressure changed output tokens");
            if(pass!=0){
                const char* phase=step==0?"A1":step==1?"B1":step==2?"A2":"B2";
                print(name,pass,phase,run);
                first_ms[step][pass-1]=ttft;total_ms[step][pass-1]=run.ms;
            }
        }
    }
    engine.clear_prefix_cache();
    if(engine.stats().free_blocks!=pool||engine.stats().cached_blocks!=0)
        throw std::runtime_error(std::string(name)+": KV pool did not recover after clearing the index");
    for(std::size_t step=0;step<4;++step){
        std::ranges::sort(first_ms[step]);std::ranges::sort(total_ms[step]);
        std::cout<<"# median "<<name<<" step="<<step+1<<" host_first_token_ms="<<first_ms[step][passes/2]
                 <<" total_ms="<<total_ms[step][passes/2]<<'\n';
    }
    return baseline;
}

// Four requests arrive together. One active slot makes each completion poll
// observable; no wall-clock threshold is used to test the bypass bound.
using Polls = std::array<int, 4>;
struct Trace {
    const char* name;
    std::string_view prompts;
    std::size_t pages;
    Polls fifo, aware; // Completion poll by original request ID, not service order.
};
struct OnlineRun {
    PrefixGenerationStats stats;
    Polls polls{};
    std::array<double, 4> latency{};
    double total = 0;
};
using Prompts = std::array<std::vector<TokenId>, 2>;

OnlineRun online_run(CudaQwen3PrefixEngine& engine, const Trace& trace, bool aware,
                     const std::array<Request, 4>& requests, const Prompts& reference) {
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    engine.clear_prefix_cache();
    if (engine.stats().free_blocks != trace.pages || engine.has_online_requests())
        throw std::runtime_error("online trace did not start with an empty pool");
    OnlineRun run;
    std::array<Clock::time_point, 4> submitted;
    std::array<std::vector<TokenId>, 4> outputs;
    int polls = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        submitted[i] = Clock::now();
        engine.submit_request(requests[i]);
    }
    while (engine.has_online_requests()) {
        const auto event = engine.poll();
        if (!event.batch_executed || ++polls > 24) throw std::runtime_error("stalled online trace");
        for (const auto id : event.completed) {
            const auto i = static_cast<std::size_t>(id - 1);
            if (run.polls.at(i)) throw std::runtime_error("duplicate completion");
            outputs[i] = engine.take_result(id);
            run.latency[i] = Milliseconds(Clock::now() - submitted[i]).count();
            run.polls[i] = polls;
        }
    }
    run.total = Milliseconds(Clock::now() - submitted.front()).count();
    run.stats = engine.stats();
    for (std::size_t i = 0; i < requests.size(); ++i) {
        if (outputs[i] != reference[trace.prompts[i] == 'B'] || !(run.latency[i] > 0 && run.latency[i] <= run.total))
            throw std::runtime_error("online result or latency mismatch");
    }
    const auto& expected = aware ? trace.aware : trace.fifo;
    // A cold request needs 3 prompt chunks + 3 decode steps, a hit takes 1 + 3.
    const auto hits = static_cast<std::size_t>((24 - *std::ranges::max_element(expected)) / 2);
    const auto& s = run.stats;
    const bool roomy = trace.pages == 17;
    if (run.polls != expected || s.failed || s.requests != 4 || s.published_requests != 4 ||
        s.cache_hits != hits || s.reused_tokens != hits * 128 || s.prefill_tokens != 516 - hits * 128 ||
        s.decode_tokens != 12 || s.eviction_passes != (roomy ? 0 : 3 - hits) ||
        s.cached_blocks != trace.pages - 1 || s.free_blocks != 1)
        throw std::runtime_error(std::string(trace.name) + ": incorrect service order, reuse or reservation");
    engine.clear_prefix_cache();
    if (engine.stats().free_blocks != trace.pages) throw std::runtime_error("leaked online KV pages");
    return run;
}

void online_benchmark(const Qwen3Config& config, const DeviceModelWeights& weights,
                      const Tokenizer& tokenizer, bool verify_only) {
    Prompts prompts, reference;
    {
        CudaQwen3Engine plain(config, weights, tokenizer, 0, 1, 64, true);
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            const auto seed = tokenizer.encode(i ? "Hi." : "Hello.");
            if (seed.empty()) throw std::runtime_error("empty trace seed");
            for (int j = 0; j < 129; ++j) prompts[i].push_back(seed[j % seed.size()]);
            const std::array<Request, 1> request{{{1, prompts[i], 4}}};
            reference[i] = plain.generate_batch(request).at(0);
            if (reference[i].size() != 4) throw std::runtime_error("unexpected early EOS in trace");
        }
    }
    constexpr Trace traces[]{
        {"pressure", "ABAB", 9,  {6,12,18,24}, {6,16,10,20}},
        {"roomy",    "ABAB", 17, {6,12,16,20}, {6,16,10,20}},
        {"same",     "AAAA", 9,  {6,10,14,18}, {6,10,14,18}},
        {"guard",    "ABAA", 9,  {6,12,18,22}, {6,16,10,22}},
    };
    if (!verify_only)
        std::cout << "scenario,pair,first,mode,batches,hits,reused,prefill,evictions,total_ms,q1_ms,q2_ms,q3_ms,q4_ms,output_tok_s\n";
    for (const auto& trace : traces) {
        std::array<Request, 4> requests;
        for (std::size_t i = 0; i < requests.size(); ++i)
            requests[i] = {static_cast<SeqId>(i + 1), prompts[trace.prompts[i] == 'B'], 4};
        const PrefixCacheOptions options{trace.pages, trace.pages - 1, "Qwen3-0.6B-online", 3, 0};
        CudaQwen3PrefixEngine fifo(config, weights, tokenizer, options, 0, 1, 64, true);
        auto priority = options;
        priority.max_bypasses = 1;
        CudaQwen3PrefixEngine aware(config, weights, tokenizer, priority, 0, 1, 64, true);
        for (int pair = verify_only ? 0 : -2; pair < (verify_only ? 1 : 12); ++pair) {
            const int first = (pair + 2) % 2;
            for (int mode : {first, 1 - first}) {
                const auto run = online_run(mode ? aware : fifo, trace, mode != 0, requests, reference);
                if (pair < 0) continue;
                const auto& s = run.stats;
                if (verify_only) {
                    std::cout << trace.name << " bypass=" << mode << " completion_polls=";
                    for (auto p : run.polls) std::cout << ' ' << p;
                    std::cout << " reused=" << s.reused_tokens << " prefill=" << s.prefill_tokens << '\n';
                    continue;
                }
                std::cout << trace.name << ',' << pair << ',' << first << ',' << mode << ','
                          << *std::ranges::max_element(run.polls) << ',' << s.cache_hits << ',' << s.reused_tokens
                          << ',' << s.prefill_tokens << ',' << s.eviction_passes << ',' << run.total;
                for (auto ms : run.latency) std::cout << ',' << ms;
                std::cout << ',' << 16000.0 / run.total << '\n';
            }
        }
    }
}

void print_header(){
    std::cout<<"scenario,pass,phase,total_ms,host_first_token_ms_by_request,hits,reused_tokens,prefill_tokens,decode_tokens,output_tokens,evictions,cached_blocks,free_blocks,device_used_after_call_MiB\n";
}
}

int main(int argc,char** argv){
    const bool pressure=argc==3&&std::string_view(argv[2])=="pressure";
    const bool online = argc >= 3 && std::string_view(argv[2]) == "online";
    const bool verify_only = online && argc == 4 && std::string_view(argv[3]) == "--verify-only";
    if (argc != 2 && !pressure && !(online && argc == 3) && !verify_only) {
        std::cerr << "usage: benchmark_prefix_cuda MODEL_DIR [pressure | online [--verify-only]]\n";
        return 2;
    }
    try{
        check(cudaSetDevice(0));
        const std::filesystem::path directory(argv[1]);
        const auto config=load_qwen3_config(directory);
        const auto tokenizer=Tokenizer::load(directory/"tokenizer.json",config.vocab_size);
        const auto seed=tokenizer.encode("Hello.");
        if(seed.empty())throw std::runtime_error("empty tokenizer seed");
        const auto repeated=[&](std::size_t length){
            std::vector<TokenId> ids(length);
            for(std::size_t i=0;i<length;++i)ids[i]=seed[i%seed.size()];
            return ids;
        };
        const MappedModelWeights host(directory/"model.safetensors",config);
        const CudaModelWeights weights(host.weights(),0,cudaStreamPerThread);
        if (online) {
            online_benchmark(config, weights.weights(), tokenizer, verify_only);
            return 0;
        }
        if(pressure){
            auto alternate=repeated(513);
            alternate.front()=seed.front()==0?1:0; // No common first block with A.
            const std::array<Request,2> requests{{{1,repeated(513),8},{2,std::move(alternate),8}}};
            print_header();
            const auto tight=benchmark_pressure(config,weights.weights(),tokenizer,64,requests);
            const auto roomy=benchmark_pressure(config,weights.weights(),tokenizer,66,requests);
            if(tight!=roomy)throw std::runtime_error("pool size changed output tokens");
            return 0;
        }
        const auto before=device_used();
        CudaQwen3PrefixEngine engine(config,weights.weights(),tokenizer,{pool_blocks,cache_budget,"Qwen3-0.6B-benchmark"},0,4,128,true);
        const auto initial=device_used();
        const auto page_bytes=static_cast<std::size_t>(config.num_hidden_layers)*2*16*config.num_key_value_heads*config.head_dim*2;
        std::cout<<"# device_used_before_engine_MiB="<<before/mib<<" after_engine_MiB="<<initial/mib
                 <<" fixed_KV_pool_MiB="<<pool_blocks*page_bytes/mib<<" logical_page_MiB="<<page_bytes/mib<<'\n';
        std::cout<<"scenario,pass,phase,total_ms,host_first_token_ms_by_request,hits,reused_tokens,prefill_tokens,decode_tokens,output_tokens,evictions,cached_blocks,free_blocks,device_used_after_call_MiB\n";
        const std::array<Request,1> single{{{1,repeated(513),8}}};
        const std::array<Request,4> mixed{{{1,repeated(1025),8},{2,tokenizer.encode("Hi."),1},
                                           {3,tokenizer.encode("Good morning."),1},{4,tokenizer.encode("Qwen."),1}}};
        for(std::size_t i=1;i<mixed.size();++i)
            if(mixed[i].prompt_tokens.empty()||mixed[i].prompt_tokens.size()>=16)
                throw std::runtime_error("short prompt fixture crossed a KV page");
        const std::array<Request,1> zero{{{5,seed,0}}};
        const auto sentinel=std::chrono::seconds(1);
        std::array<CudaQwen3PrefixEngine::FirstTokenTime,1> observation{sentinel};
        bool rejected=false;
        try{(void)engine.generate_batch(zero,std::span(observation).first(0));}
        catch(const std::invalid_argument&){rejected=true;}
        if(!rejected||observation[0]!=sentinel)throw std::runtime_error("invalid timing shape was not rejected");
        const std::array<Request,1> invalid{{{5,{},1}}};
        rejected=false;
        try{(void)engine.generate_batch(invalid,observation);}
        catch(const std::invalid_argument&){rejected=true;}
        if(!rejected||observation[0]!=sentinel)throw std::runtime_error("failed call changed timing output");
        const auto zero_output=engine.generate_batch(zero,observation);
        if(observation[0]||zero_output.size()!=1||!zero_output[0].empty())
            throw std::runtime_error("zero-budget request reported a first token");
        benchmark(engine,"single513",single);
        benchmark(engine,"mixed1025",mixed);
    }catch(const std::exception& error){std::cerr<<"Prefix benchmark failed: "<<error.what()<<'\n';return 1;}
}
