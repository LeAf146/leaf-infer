#include "engine_cuda.h"
#include "engine_prefix_cuda.h"

#include <cuda_runtime_api.h>

#include <array>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef LEAF_TEST_PREFIX_FAILURE
// Simulate a rejected sample readback after the executor has appended KV.
// Do not corrupt the device context or change the library's error paths.
static bool fail_readback = false;
#ifdef LEAF_ENABLE_CUDA_GRAPH
static std::size_t launches = 0;
static cudaGraphExec_t first_graph = nullptr;
static bool graph_changed = false;
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    const auto rc = __real_cudaGraphLaunch(graph, stream);
    if (rc == cudaSuccess) {
        if (!first_graph) first_graph = graph;
        graph_changed |= first_graph != graph;
        ++launches;
    }
    return rc;
}
#endif
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                                              cudaMemcpyKind kind, cudaStream_t stream) {
    if (fail_readback && kind == cudaMemcpyDeviceToHost && bytes == sizeof(leaf::TokenId)) {
        fail_readback = false;
        return cudaErrorUnknown;
    }
    return __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
}
#endif

namespace {
using namespace leaf;
void check(cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));}
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class Error,class F>void expect_error(F&& operation,const char* message){
    try{std::forward<F>(operation)();}catch(const Error&){return;}
    throw std::runtime_error(message);
}
std::vector<TokenId> repeat(std::span<const TokenId> seed,std::size_t length){
    require(!seed.empty(),"empty tokenizer seed");std::vector<TokenId> result(length);
    for(std::size_t i=0;i<length;++i)result[i]=seed[i%seed.size()];
    return result;
}
template<class Engine>std::vector<TokenId> run(Engine& engine,SeqId id,const std::vector<TokenId>& prompt,Pos budget){
    const std::array<Request,1> requests{{{id,prompt,budget}}};
    const auto result=engine.generate_batch(requests);require(result.size()==1,"single request result shape mismatch");return result.front();
}
void counters(const PrefixGenerationStats& stats,std::size_t requests,std::size_t hits,std::size_t reused,
              std::size_t prefill,std::size_t decode,std::size_t published,std::size_t evictions){
    require(!stats.failed&&stats.requests==requests&&stats.cache_hits==hits&&stats.reused_tokens==reused&&
            stats.prefill_tokens==prefill&&stats.decode_tokens==decode&&stats.published_requests==published&&
            stats.eviction_passes==evictions,"Prefix last-success counters differ from executed workload");
}
bool same_counters(const PrefixGenerationStats& a,const PrefixGenerationStats& b){
    return a.requests==b.requests&&a.cache_hits==b.cache_hits&&a.reused_tokens==b.reused_tokens&&
           a.prefill_tokens==b.prefill_tokens&&a.decode_tokens==b.decode_tokens&&
           a.published_requests==b.published_requests&&a.eviction_passes==b.eviction_passes;
}
void unchanged(const PrefixGenerationStats& actual,const PrefixGenerationStats& before){
    require(!actual.failed&&same_counters(actual,before)&&actual.cached_blocks==before.cached_blocks&&
            actual.free_blocks==before.free_blocks,"input rejection changed cache, successful counters or healthy state");
}
void print(const char* label,const PrefixGenerationStats& stats,const std::vector<TokenId>& ids){
    std::cout<<label<<" hits="<<stats.cache_hits<<" reused="<<stats.reused_tokens<<" prefill="<<stats.prefill_tokens
             <<" decode="<<stats.decode_tokens<<" published="<<stats.published_requests<<" evictions="<<stats.eviction_passes
             <<" cached/free="<<stats.cached_blocks<<'/'<<stats.free_blocks<<" ids=";
    for(const auto id:ids)std::cout<<id<<',';
    std::cout<<'\n';
}

// Two 128-page reservations share exactly 125 full pages. Only the donor
// fits cold. Publishing its prefix admits the waiter without evicting a live page.
void quantized_prefix(const Qwen3Config& config, const CudaQuantWeights& weights, const Tokenizer& tokenizer) {
    using Mode = PrefixExecution;
    PrefixCacheOptions options{131, 125, "quantized-long", 1, 1, Mode::FlashPaged};
    const std::array<TokenId, 2> seed{9707, 13};
    const auto prompt = repeat(seed, 2016), expected = repeat(seed, 32);
    for (const auto mode : {Mode::FlashPaged, Mode::FlashPagedGraph, Mode::FlashPagedBatch, Mode::FlashPagedBatchGraph}) {
        options.execution = mode;
        const bool batched = mode == Mode::FlashPagedBatch || mode == Mode::FlashPagedBatchGraph;
        const bool graph = mode == Mode::FlashPagedGraph || mode == Mode::FlashPagedBatchGraph;
        if (weights.format() == CudaQuantWeights::Format::W4) {
            expect_error<std::invalid_argument>([&]{ CudaQwen3PrefixEngine bad(config, weights, tokenizer, options); },
                                                "uncalibrated W4 accepted");
            continue;
        }
#ifndef LEAF_ENABLE_CUDA_GRAPH
        if (graph) {
            expect_error<std::invalid_argument>([&]{ CudaQwen3PrefixEngine bad(config, weights, tokenizer, options); },
                                                "disabled build accepted quantized Prefix graph");
            continue;
        }
#endif
#if defined(LEAF_TEST_PREFIX_FAILURE) && defined(LEAF_ENABLE_CUDA_GRAPH)
        first_graph = nullptr;
        graph_changed = false;
#endif
        CudaQwen3PrefixEngine engine(config, weights, tokenizer, options, 0, 2, 256, true);
        for (const bool hot : {false, true}) {
#if defined(LEAF_TEST_PREFIX_FAILURE) && defined(LEAF_ENABLE_CUDA_GRAPH)
            const auto before = launches;
#endif
            engine.submit_request({1, prompt, 32});
            engine.submit_request({2, prompt, 32});
            require(engine.stats().requests == (hot ? 2U : 1U), "wrong initial page reservation");
            std::size_t polls = 0, done = 0;
            while (engine.has_online_requests()) {
#if defined(LEAF_TEST_PREFIX_FAILURE) && defined(LEAF_ENABLE_CUDA_GRAPH)
                const auto prior = engine.stats();
                const auto submitted = launches;
#endif
                const auto event = engine.poll();
#if defined(LEAF_TEST_PREFIX_FAILURE) && defined(LEAF_ENABLE_CUDA_GRAPH)
                const auto current = engine.stats();
                require(launches - submitted == (batched ? current.replay_batches - prior.replay_batches
                                                        : current.replay_rows - prior.replay_rows),
                        "online SDK launch count differs from replay accounting");
#endif
                require(event.batch_executed && ++polls <= 40, "stalled long Prefix queue");
                for (auto id : event.completed) {
                    require(engine.take_result(id) == expected, "long Prefix greedy drift");
                    ++done;
                }
            }
            const auto stats = engine.stats();
            require(done == 2 && polls == (hot ? 32U : 40U), "wrong long request lifetime");
            counters(stats, 2, hot ? 2 : 1, hot ? 4000 : 2000, hot ? 32 : 2032, 62, 2, 0);
            const std::size_t rows = graph ? (hot ? 62 : 61) : 0;
            require(stats.replay_rows == rows && stats.replay_batches == (graph ? 31U : 0U) &&
                    stats.eager_decode_rows == 62 - rows && stats.cached_blocks == 125 && stats.free_blocks == 6,
                    "mixed fallback, cached blocks or replay count changed");
#if defined(LEAF_TEST_PREFIX_FAILURE) && defined(LEAF_ENABLE_CUDA_GRAPH)
            require(launches == before + (batched ? stats.replay_batches : rows) &&
                    (!graph_changed || (graph && batched)), "missing replay or unexpected graph handle");
#endif
            std::cout << (batched ? "batch-" : "") << (graph ? "graph" : "eager")
                      << (hot ? " hot" : " cold") << " polls=" << polls
                      << " hits=" << stats.cache_hits << " prefill=" << stats.prefill_tokens
                      << " replay_rows=" << stats.replay_rows << " eager_decode=" << stats.eager_decode_rows << '\n';
        }
        if (batched) {
            const Request pair[]{{7, prompt, 32}, {3, prompt, 32}};
            require(engine.generate_batch(pair) == std::vector<std::vector<TokenId>>{expected, expected},
                    "quantized finite Prefix drift");
            const auto stats = engine.stats();
            counters(stats, 2, 2, 4000, 32, 62, 2, 0);
            require(stats.replay_rows == (graph ? 62U : 0U) && stats.replay_batches == (graph ? 31U : 0U),
                    "quantized finite replay mismatch");
        }
        engine.clear_prefix_cache();
        require(engine.stats().free_blocks == 131 && !engine.stats().cached_blocks, "long Prefix page leak");
    }
}
}

int main(int argc,char** argv){
    if(argc!=2 && argc!=4)return 2;
    try{
        using namespace leaf;check(cudaSetDevice(0));
        const std::filesystem::path directory(argv[1]);const auto config=load_qwen3_config(directory);
        const auto tokenizer=Tokenizer::load(directory/"tokenizer.json",config.vocab_size);
        if (argc == 4) {
            const auto run_quantized = [&]<class Host>(CudaQuantWeights::Format expected) {
                const Host source(argv[3], config);
                const CudaQuantWeights owner(source.weights(), 0, cudaStreamPerThread);
                require(owner.format() == expected, "unexpected calibration marker");
                quantized_prefix(config, owner, tokenizer);
            };
            const std::string_view mode(argv[2]);
            using Format = CudaQuantWeights::Format;
            if (mode == "--w8") run_quantized.operator()<MappedW8ModelWeights>(Format::W8);
            else if (mode == "--w4") run_quantized.operator()<MappedW4ModelWeights>(Format::W4LS3);
            else if (mode == "--reject-w4") run_quantized.operator()<MappedW4ModelWeights>(Format::W4);
            else return 2;
            return 0;
        }
        const auto hello=tokenizer.encode("Hello."),hi=tokenizer.encode("Hi.");
        require(hello.size()==2&&hi.size()==2,"test prompt tokenizer shapes changed");
        const auto prompt33=repeat(hello,33),other33=repeat(hi,33),prompt17=repeat(hello,17),prompt16=repeat(hello,16);
        const MappedModelWeights host(directory/"model.safetensors",config);
        const CudaModelWeights weights(host.weights(),0,cudaStreamPerThread);
        std::vector<TokenId> baseline33,baseline_other33,baseline_hi,baseline17,baseline16;
        std::string baseline_text;
        {
            // Destroy the complete baseline workspace before any Prefix Engine is constructed.
            CudaQwen3Engine baseline(config,weights.weights(),tokenizer,0,2,16,true);
            baseline33=run(baseline,1,prompt33,5);baseline_other33=run(baseline,2,other33,5);
            baseline_hi=run(baseline,3,hi,1);baseline17=run(baseline,4,prompt17,1);baseline16=run(baseline,5,prompt16,1);
            baseline_text=baseline.generate("Hi.",1);
            require(baseline33.size()==5&&baseline_other33.size()==5&&baseline_hi.size()==1&&
                    baseline17.size()==1&&baseline16.size()==1,"reference workload terminated before its expected budget");
        }
        {
            CudaQwen3PrefixEngine engine(config,weights.weights(),tokenizer,{8,2,"Qwen3-0.6B-test"},0,2,16,true);
            const auto cold=run(engine,10,prompt33,5);require(cold==baseline33,"cold Prefix output differs from matched chunked baseline");
            counters(engine.stats(),1,0,0,33,4,1,0);require(engine.stats().cached_blocks==2&&engine.stats().free_blocks==6,"cold call leaked active KV or failed to retain prefix");
            print("cold",engine.stats(),cold);
            const auto hot=run(engine,10,prompt33,5);require(hot==baseline33,"hot Prefix output differs from exact baseline IDs");
            counters(engine.stats(),1,1,32,1,4,1,0);require(engine.stats().cached_blocks==2&&engine.stats().free_blocks==6,"hot call leaked shared prefix/tail references");
            print("hot same ID",engine.stats(),hot);

            const auto pool_before_zero=engine.stats();
            require(run(engine,11,prompt33,0).empty(),"zero budget produced tokens");
            counters(engine.stats(),1,0,0,0,0,0,0);
            require(engine.stats().cached_blocks==pool_before_zero.cached_blocks&&engine.stats().free_blocks==pool_before_zero.free_blocks,
                    "zero budget changed cache ownership");
            require(engine.generate_batch(std::span<const Request>{}).empty(),"empty request set produced results");
            counters(engine.stats(),0,0,0,0,0,0,0);
            require(engine.stats().cached_blocks==2&&engine.stats().free_blocks==6,"empty request set changed persistent cache");

            const std::array<Request,2> mixed{{{13,hi,1},{12,prompt33,5}}};
            const auto outputs=engine.generate_batch(mixed);
            require(outputs==std::vector<std::vector<TokenId>>{baseline_hi,baseline33},"mixed Prefix results do not preserve request order");
            counters(engine.stats(),2,1,32,1+hi.size(),4,2,0);
            const auto good=engine.stats();require(good.cached_blocks==2&&good.free_blocks==6,"mixed call retained an active sequence");
            const std::array<Request,1> bad_vocab{{{20,{config.vocab_size},1}}};
            expect_error<std::out_of_range>([&]{(void)engine.generate_batch(bad_vocab);},"out-of-vocabulary request accepted");unchanged(engine.stats(),good);
            const std::array<Request,2> duplicate{{{21,prompt33,5},{21,hi,1}}};
            expect_error<std::invalid_argument>([&]{(void)engine.generate_batch(duplicate);},"duplicate request IDs accepted");unchanged(engine.stats(),good);
            const std::array<Request,1> too_long{{{22,repeat(hello,2048),1}}};
            expect_error<std::length_error>([&]{(void)engine.generate_batch(too_long);},"over-context request accepted");unchanged(engine.stats(),good);
            const std::array<Request,3> too_many{{{23,hi,1},{24,hi,1},{25,hi,1}}};
            expect_error<std::length_error>([&]{(void)engine.generate_batch(too_many);},"above-active-cap request set accepted");unchanged(engine.stats(),good);
            require(run(engine,20,prompt33,5)==baseline33,"input rejection retained a rejected ID or poisoned Engine");
            counters(engine.stats(),1,1,32,1,4,1,0);
            engine.clear_prefix_cache();require(!engine.stats().failed&&engine.stats().cached_blocks==0&&engine.stats().free_blocks==8,"clear did not recover all index pages");
            require(run(engine,10,prompt33,5)==baseline33,"post-clear cold generation changed output");counters(engine.stats(),1,0,0,33,4,1,0);
            require(engine.generate("Hi.",1)==baseline_text,"raw-text Prefix generation differs from default baseline");
            counters(engine.stats(),1,0,0,hi.size(),0,1,0);
            std::cout<<"ordered finite batches, zero/empty inputs, preflight rejection, clear and raw text passed\n";
        }
        {
            CudaQwen3PrefixEngine engine(config,weights.weights(),tokenizer,{4,2,"Qwen3-0.6B-pressure"},0,1,16,true);
            require(run(engine,30,prompt33,5)==baseline33,"pressure warmup output differs");
            counters(engine.stats(),1,0,0,33,4,1,0);
            const auto other=run(engine,31,other33,5);require(other==baseline_other33,"eviction changed different-history output");
            counters(engine.stats(),1,0,0,33,4,1,1);print("pool pressure",engine.stats(),other);
            require(engine.stats().cached_blocks==2&&engine.stats().free_blocks==2,"pressure eviction leaked pages");
            const auto last_success=engine.stats();const std::array<Request,1> impossible{{{32,repeat(hello,65),1}}};
            expect_error<std::length_error>([&]{(void)engine.generate_batch(impossible);},"more-than-pool reservation accepted");
            unchanged(engine.stats(),last_success);
            engine.clear_prefix_cache();require(engine.stats().free_blocks==4&&engine.stats().cached_blocks==0,"capacity rejection retained prepared KV");
            require(run(engine,32,hi,1)==baseline_hi,"Engine did not recover after capacity rejection");counters(engine.stats(),1,0,0,hi.size(),0,1,0);
        }
        {
            CudaQwen3PrefixEngine engine(config,weights.weights(),tokenizer,{4,2,"Qwen3-0.6B-batch-reservation"},0,2,16,true);
            const std::array<Request,2> too_much_together{{{35,prompt33,5},{36,other33,5}}};
            expect_error<std::length_error>([&]{(void)engine.generate_batch(too_much_together);},
                                           "finite batch ignored previously admitted unallocated pages");
            const auto rejected=engine.stats();
            counters(rejected,0,0,0,0,0,0,0);
            require(rejected.cached_blocks==0&&rejected.free_blocks==4,"failed batch reservation retained prepared owners");
            require(run(engine,35,hi,1)==baseline_hi,"batch capacity rollback retained ID or failed state");
            counters(engine.stats(),1,0,0,hi.size(),0,1,0);
            std::cout<<"finite-batch unallocated page reservations are cumulative and roll back before forward\n";
        }
        {
            // Cached 16-token source is bound first; the remaining 17-token suffix
            // must then fail nonchunked admission and roll back the target only.
            CudaQwen3PrefixEngine engine(config,weights.weights(),tokenizer,{4,1,"Qwen3-0.6B-bind-rollback"},0,2,16,false);
            require(run(engine,40,prompt16,1)==baseline16,"nonchunked source warmup differs");
            counters(engine.stats(),1,0,0,16,0,1,0);const auto source=engine.stats();
            require(source.cached_blocks==1&&source.free_blocks==3,"source prefix was not retained");
            const std::array<Request,1> suffix_too_long{{{41,prompt33,1}}};
            expect_error<std::length_error>([&]{(void)engine.generate_batch(suffix_too_long);},"nonchunked oversized bound suffix accepted");
            unchanged(engine.stats(),source);
            // The first request alone needs all four pages: the old admission
            // order would evict the source before validating the second suffix.
            const std::array<Request,2> rejected_group{{{42,hi,48},{41,prompt33,1}}};
            expect_error<std::length_error>([&]{(void)engine.generate_batch(rejected_group);},"invalid later suffix accepted");
            unchanged(engine.stats(),source);
            require(run(engine,41,prompt17,1)==baseline17,"logical-admission rollback left stale ID, cursor or KV ownership");
            counters(engine.stats(),1,1,16,1,0,1,0);
            require(engine.stats().cached_blocks==1&&engine.stats().free_blocks==3,"successful recovery leaked target owner");
            engine.clear_prefix_cache();require(engine.stats().free_blocks==4&&!engine.stats().failed,"final clear did not recover source prefix");
            std::cout<<"post-bind logical-admission failure rolled back KV and preserved reusable cache\n";
        }
        {
            // A and B retain two pages each. C needs three pages, but only two
            // are free. Eviction must stop after dropping A, not remove B too.
            auto third33=prompt33;
            third33.front()=hello.front()!=0&&hi.front()!=0?0:1;
            require(third33.front()!=hello.front()&&third33.front()!=hi.front(),"pressure fixture histories overlap");
            CudaQwen3PrefixEngine engine(config,weights.weights(),tokenizer,{6,4,"Qwen3-0.6B-selective-reclaim"},0,1,16,true);
            require(run(engine,50,prompt33,5)==baseline33,"selective reclaim A output differs");
            require(run(engine,51,other33,5)==baseline_other33,"selective reclaim B output differs");
            require(engine.stats().cached_blocks==4&&engine.stats().free_blocks==2,"selective reclaim fixture did not retain A and B");
            require(run(engine,52,third33,1).size()==1,"selective reclaim C failed to sample");
            counters(engine.stats(),1,0,0,33,0,1,1);
            require(engine.stats().cached_blocks==4&&engine.stats().free_blocks==2,"pressure discarded more prefixes than necessary");
            require(run(engine,53,other33,5)==baseline_other33,"surviving B output differs");
            counters(engine.stats(),1,1,32,1,4,1,0);
            require(run(engine,54,prompt33,5)==baseline33,"evicted A recomputation differs");
            counters(engine.stats(),1,0,0,33,4,1,1);
            engine.clear_prefix_cache();
            require(engine.stats().cached_blocks==0&&engine.stats().free_blocks==6,"selective reclaim leaked physical pages");
            std::cout<<"capacity pressure evicts only the oldest entry needed to make room\n";
        }
        {
            auto third33=prompt33;
            third33.front()=hello.front()!=0&&hi.front()!=0?0:1;
            require(third33.front()!=hello.front()&&third33.front()!=hi.front(),"pressure fixture histories overlap");
            CudaQwen3PrefixEngine engine(config,weights.weights(),tokenizer,{6,4,"Qwen3-0.6B-group-reclaim"},0,2,16,true);
            require(run(engine,60,prompt33,5)==baseline33&&run(engine,61,other33,5)==baseline_other33,"group warmup differs");
            const std::array<Request,2> mixed{{{62,third33,1},{63,prompt33,5}}};
            const auto outputs=engine.generate_batch(mixed);
            require(outputs.size()==2&&outputs[0].size()==1&&outputs[1]==baseline33,"group reclaim lost a later request's prefix");
            counters(engine.stats(),2,1,32,34,4,2,1);
            require(engine.stats().cached_blocks==4&&engine.stats().free_blocks==2,"group reclaim page accounting differs");
        }
        {
            CudaQwen3PrefixEngine engine(config,weights.weights(),tokenizer,{4,2,"Qwen3-0.6B-shared-reservation"},0,2,16,true);
            require(run(engine,70,prompt33,5)==baseline33,"shared reservation warmup differs");
            const std::array<Request,2> shared{{{71,prompt33,5},{72,prompt33,5}}};
            require(engine.generate_batch(shared)==std::vector<std::vector<TokenId>>{baseline33,baseline33},"shared prefix was counted twice");
            counters(engine.stats(),2,2,64,2,8,2,0);
            require(engine.stats().cached_blocks==2&&engine.stats().free_blocks==2,"shared reservation leaked pages");
        }
        {
            CudaQwen3PrefixEngine online(config,weights.weights(),tokenizer,{4,2,"online",2,1},0,1,16,true);
            online.submit_request({1,prompt33,5});
            online.submit_request({2,other33,5});
            online.submit_request({3,prompt33,5});
            expect_error<std::length_error>([&]{online.submit_request({4,hi,1});},"no backpressure");
            expect_error<std::invalid_argument>([&]{online.submit_request({3,hi,1});},"duplicate waiter");
            expect_error<std::logic_error>([&]{(void)online.take_result(2);},"collected waiter");
            expect_error<std::logic_error>([&]{(void)run(online,9,hi,1);},"finite mixed with online");
            expect_error<std::logic_error>([&]{online.clear_prefix_cache();},"cleared online cache");
            std::vector<SeqId> order;
            for(int step=0;step<32 && order.size()<4;++step){
                const auto event=online.poll();
                require(event.batch_executed,"online work stalled");
                for(auto id:event.completed){
                    order.push_back(id);
                    expect_error<std::invalid_argument>([&]{online.submit_request({id,hi,1});},"uncollected ID reused");
                    require(online.take_result(id)==(id==2?baseline_other33:baseline33),"online greedy drift");
                    if(id==1) online.submit_request({4,prompt33,5});
                }
            }
            require(order==std::vector<SeqId>{1,3,2,4},"cache priority or bounded waiting changed");
            require(!online.has_online_requests() && !online.poll().batch_executed,"online completion leaked");
            counters(online.stats(),4,1,32,100,16,4,2);
            online.clear_prefix_cache();
            require(online.stats().free_blocks==4,"online eviction leaked a page");
            require(run(online,1,hi,1)==baseline_hi,"finite call after draining failed");
            std::cout<<"Prefix queue: completion 1,3,2,4; cold head protected after one bypass\n";
        }
        {
            CudaQwen3PrefixEngine online(config,weights.weights(),tokenizer,{4,2,"shared-online",2,2},0,2,16,true);
            online.submit_request({1,prompt33,5});
            online.submit_request({2,prompt33,5}); // Fits only after 1 publishes its first two pages.
            require(online.stats().requests==1,"unallocated tail omitted from reservation");
            for(int step=0;step<3;++step) require(online.poll().completed.empty(),"early completion");
            require(online.stats().requests==2 && online.stats().reused_tokens==32,"newly published hit not admitted");
            online.cancel_request(1);
            require(online.stats().free_blocks==2,"cancelled donor leaked a tail");
            for(int step=0;step<5;++step) require(online.poll().batch_executed,"shared active work stalled");
            require(online.take_result(2)==baseline33,"donor cancellation invalidated active KV");
            online.submit_request({1,prompt33,5});
            online.submit_request({2,other33,5});
            online.cancel_request(2);
            online.cancel_request(1);
            require(!online.has_online_requests(),"cancelled IDs held");
            online.submit_request({2,hi,0});
            const auto event=online.poll();
            require(!event.batch_executed && event.completed==std::vector<SeqId>{2},"zero-budget work launched");
            online.cancel_request(2);
            expect_error<std::out_of_range>([&]{(void)online.take_result(2);},"cancelled result survived");
            expect_error<std::length_error>([&]{online.submit_request({2,repeat(hello,65),1});},"oversized pool request");
            expect_error<std::out_of_range>([&]{online.submit_request({2,{config.vocab_size},1});},"bad ID in prompt");
            online.clear_prefix_cache();
            require(online.stats().free_blocks==4 && !online.stats().failed,"cancel cleanup");
            std::cout<<"Online admission after publication and shared-owner cancellation passed\n";
        }
        {
            CudaQwen3PrefixEngine online(config,weights.weights(),tokenizer,{4,1,"online-suffix",1,0},0,1,16,false);
            require(run(online,1,prompt16,1)==baseline16,"finite donor failed");
            online.submit_request({2,prompt17,1});
            expect_error<std::length_error>([&]{online.submit_request({3,prompt17,1});},"waiter relied on transient hit");
            online.submit_request({3,hi,0});
            const auto event=online.poll();
            require(event.completed==std::vector<SeqId>{2,3} && online.take_result(3).empty() &&
                    online.take_result(2)==baseline17,"nonchunked suffix or zero completion failed");
            counters(online.stats(),2,1,16,1,0,1,0);
        }
        {
            auto stop=config;
            stop.eos_tokens={baseline33.front()};
            CudaQwen3PrefixEngine online(stop,weights.weights(),tokenizer,{3,2,"early-stop",0,0},0,1,16,true);
            online.submit_request({7,prompt33,5});
            expect_error<std::length_error>([&]{online.submit_request({9,hi,1});},"disabled queue accepted work");
            require(online.poll().completed.empty(),"sampled partial chunk");
            online.cancel_request(7);
            require(online.stats().cached_blocks==0 && online.stats().free_blocks==3,"partial prompt published or leaked");
            online.submit_request({7,prompt33,5});
            for(int step=0;step<2;++step) require(online.poll().completed.empty(),"partial prefill produced EOS");
            require(online.poll().completed==std::vector<SeqId>{7},"EOS did not finish prompt");
            require(online.has_online_requests() && !online.poll().batch_executed,"completed result consumed a slot");
            online.submit_request({9,prompt33,5});
            require(online.poll().completed==std::vector<SeqId>{9},"hot EOS did not complete immediately");
            const std::vector<TokenId> eos{baseline33.front()};
            require(online.take_result(9)==eos && online.take_result(7)==eos,"EOS not retained in result");
            counters(online.stats(),2,1,32,34,0,2,0);
            online.clear_prefix_cache();
            require(online.stats().free_blocks==3,"EOS leaked physical pages");
        }
        for (const std::size_t skips : {0U, 1U}) {
            CudaQwen3PrefixEngine online(config, weights.weights(), tokenizer, {4,2,"trace",3,skips}, 0,1,16,true);
            for (SeqId id : {1,2,3,4}) online.submit_request({id,id%2 ? prompt33 : other33,5});
            std::vector<SeqId> order;
            int batches = 0;
            while (online.has_online_requests()) {
                const auto event = online.poll();
                require(event.batch_executed && ++batches <= 28, "trace stalled");
                for (const auto id : event.completed) {
                    order.push_back(id);
                    require(online.take_result(id) == (id%2 ? baseline33 : baseline_other33), "trace greedy mismatch");
                }
            }
            const auto stats = online.stats();
            require(order == (skips ? std::vector<SeqId>{1,3,2,4} : std::vector<SeqId>{1,2,3,4}), "wrong trace order");
            require(batches == (skips ? 24 : 28) && stats.reused_tokens == (skips ? 64U : 0U) &&
                    stats.prefill_tokens == (skips ? 68U : 132U) && stats.decode_tokens == 16, "trace work mismatch");
            std::cout << "online trace max_bypasses=" << skips << " batches=" << batches
                      << " reused=" << stats.reused_tokens << " prefill=" << stats.prefill_tokens << '\n';
        }
#ifdef LEAF_TEST_PREFIX_FAILURE
        {
            CudaQwen3PrefixEngine online(config, weights.weights(), tokenizer, {4,2,"readback-failure"}, 0,1,16,true);
            online.submit_request({1,hi,1});
            require(online.poll().completed == std::vector<SeqId>{1}, "missing prior result");
            online.submit_request({2,prompt33,5});
            online.submit_request({3,other33,5});
            for (int i=0; i<2; ++i) require(online.poll().completed.empty(), "unexpected partial result");
            fail_readback = true;
            expect_error<std::runtime_error>([&]{(void)online.poll();}, "failed readback not propagated");
            require(!fail_readback && online.stats().failed && online.stats().free_blocks == 4 &&
                    online.stats().cached_blocks == 0, "failed batch leaked pages or published partial work");
            require(online.take_result(1) == baseline_hi, "lost prior result");
            expect_error<std::logic_error>([&]{(void)online.poll();}, "retried a failed batch");
            expect_error<std::logic_error>([&]{online.submit_request({4,hi,1});}, "submit after failure");
            expect_error<std::logic_error>([&]{(void)run(online,5,hi,1);}, "finite call after failure");
            std::cout << "Failed online readback released all pages and preserved the prior result\n";
        }
#endif
        {
            PrefixCacheOptions options{4,2,"prefix-mode"};
            options.execution = static_cast<PrefixExecution>(99);
            expect_error<std::invalid_argument>([&]{CudaQwen3PrefixEngine bad(config,weights.weights(),tokenizer,options);},
                                                "invalid Prefix execution mode accepted");
#ifndef LEAF_ENABLE_CUDA_GRAPH
            options.execution = PrefixExecution::FlashPagedGraph;
            expect_error<std::invalid_argument>([&]{CudaQwen3PrefixEngine bad(config,weights.weights(),tokenizer,options);},
                                                "disabled graph build accepted Prefix graph");
#endif
            options.execution = PrefixExecution::FlashPaged;
            CudaQwen3PrefixEngine paged(config,weights.weights(),tokenizer,options,0,1,16,true);
            require(run(paged,1,prompt33,5)==baseline33 && run(paged,1,prompt33,5)==baseline33,
                    "paged eager prefix generation mismatch");
            const auto stats = paged.stats();
            require(stats.replay_batches==0 && stats.replay_rows==0 && stats.eager_decode_rows==4 &&
                    stats.reused_tokens==32, "paged eager marked as replay");
        }
        for (auto mode : {PrefixExecution::FlashPagedBatch, PrefixExecution::FlashPagedBatchGraph}) {
            PrefixCacheOptions options{6, 2, "paged-batch", 1, 1, mode};
            const bool replay = mode == PrefixExecution::FlashPagedBatchGraph;
#ifndef LEAF_ENABLE_CUDA_GRAPH
            if (replay) {
                expect_error<std::invalid_argument>([&]{CudaQwen3PrefixEngine bad(config,weights.weights(),tokenizer,options);},
                                                    "disabled build accepted paged batch graphs");
                continue;
            }
#endif
            CudaQwen3PrefixEngine engine(config, weights.weights(), tokenizer, options, 0, 2, 64, true);
            const Request pair[]{{73, prompt33, 5}, {19, prompt33, 5}};
            const std::vector<std::vector<TokenId>> expected{baseline33, baseline33};
            for (bool hot : {false, true}) {
#if defined(LEAF_TEST_PREFIX_FAILURE) && defined(LEAF_ENABLE_CUDA_GRAPH)
                const auto before = launches;
#endif
                require(engine.generate_batch(pair) == expected, "batched Prefix continuation changed");
                const auto stats = engine.stats();
                const auto replayed = replay ? (hot ? 8U : 7U) : 0U;
                require(!stats.failed && stats.cache_hits == (hot ? 2U : 0U) &&
                        stats.prefill_tokens == (hot ? 2U : 66U) && stats.eager_decode_rows == 8 - replayed &&
                        stats.replay_rows == replayed && stats.replay_batches == (replay ? 4U : 0U) &&
                        stats.cached_blocks == 2 && stats.free_blocks == 4, "batched Prefix accounting mismatch");
#if defined(LEAF_TEST_PREFIX_FAILURE) && defined(LEAF_ENABLE_CUDA_GRAPH)
                require(launches - before == stats.replay_batches, "finite Prefix graph launch count");
#endif
            }
#if defined(LEAF_TEST_PREFIX_FAILURE) && defined(LEAF_ENABLE_CUDA_GRAPH)
            const auto online_before = launches;
#endif
            engine.submit_request(pair[1]);
            engine.submit_request(pair[0]);
            require(engine.poll().completed.empty() && engine.poll().completed.empty(), "early batched completion");
            engine.cancel_request(73);
            engine.submit_request({73, prompt33, 5});
            std::vector<SeqId> done;
            for (int steps = 0; engine.has_online_requests(); ++steps) {
                const auto event = engine.poll();
                require(steps < 8 && event.batch_executed, "batched Prefix queue stalled");
                for (auto id : event.completed) {
                    require(engine.take_result(id) == baseline33, "cancel/reuse changed continuation");
                    done.push_back(id);
                }
            }
            require(done == std::vector<SeqId>{19, 73}, "batched Prefix completion order");
            const auto online_stats = engine.stats();
            require(online_stats.requests == 3 && online_stats.cache_hits == 3 && online_stats.decode_tokens == 9 &&
                    online_stats.replay_rows == (replay ? 8U : 0U) && online_stats.replay_batches == (replay ? 5U : 0U) &&
                    online_stats.eager_decode_rows == (replay ? 1U : 9U), "online Prefix graph accounting");
#if defined(LEAF_TEST_PREFIX_FAILURE) && defined(LEAF_ENABLE_CUDA_GRAPH)
            require(launches - online_before == online_stats.replay_batches, "online Prefix graph launch count");
#endif
            engine.clear_prefix_cache();
            require(engine.stats().free_blocks == 6 && !engine.stats().cached_blocks,
                    "queued Prefix request leaked a private tail");
            std::cout << "BF16 paged batch " << (replay ? "graph" : "eager")
                      << ": cold, hot, online cancel and ID reuse passed\n";
        }
        std::cout<<"Explicit Prefix Engine CUDA tests passed\n";
    }catch(const std::exception& error){std::cerr<<"Prefix Engine CUDA test failed: "<<error.what()<<'\n';return 1;}
}
