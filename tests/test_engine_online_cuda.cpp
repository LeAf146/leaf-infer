#include "engine_cuda.h"

#include <cuda_runtime_api.h>

#include <array>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#ifdef LEAF_TRACE_ONLINE_GRAPH
namespace trace {
std::size_t launches = 0, reject_nth = 0, allocations = 0;
}
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t handle, cudaStream_t stream) {
    if (trace::reject_nth && --trace::reject_nth == 0) return cudaErrorUnknown;
    const auto status = __real_cudaGraphLaunch(handle, stream);
    if (status == cudaSuccess) ++trace::launches;
    return status;
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** p, std::size_t size) {
    const auto status = __real_cudaMalloc(p, size);
    if (status == cudaSuccess) ++trace::allocations;
    return status;
}
#endif

namespace {
void check(cudaError_t status){
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool condition,const char* message){
    if(!condition)throw std::runtime_error(message);
}
template<class Error,class F>
void expect_error(F&& action,const char* message){
    try{std::forward<F>(action)();}catch(const Error&){return;}
    throw std::runtime_error(message);
}
void expect_poll(leaf::CudaQwen3Engine& engine,bool executed,std::vector<leaf::SeqId> completed){
    const auto result=engine.poll();
    require(result.batch_executed==executed&&result.completed==completed,"online poll batch/completion mismatch");
}
#ifdef LEAF_ENABLE_CUDA_GRAPH
void dynamic_queue(const leaf::Qwen3Config& config, const auto& model, auto& eager, bool batched) {
    using namespace leaf;
    const auto prompt = [](int size, TokenId seed = 9707) {
        std::vector<TokenId> tokens;
        for (int i = 0; i < size; ++i) tokens.push_back(i % 2 ? 13 : seed);
        return tokens;
    };
    const Request short_row{3, prompt(6), 6}, long_row{1, prompt(254, 21018), 5};
    const std::array<Request, 2> initial{short_row, long_row};
    const auto reference = eager.generate_batch(initial);
    require(reference.at(0).size() == 6 && reference.at(1).size() == 5, "unexpected EOS in graph fixture");
    require(reference[0][0] != reference[1][0], "slot checks need distinct histories");
    // Treat the second eager sample as EOS. The first graph row must finish
    // the request, preserve the EOS token and release the slot immediately.
    {
        auto stop = config;
        require(reference[0][0] != reference[0][1], "EOS fixture is ambiguous");
        stop.eos_tokens = {reference[0][1]};
        DynamicGraphOptions single{1, 256, false, 0};
        single.batch_decode = batched;
        CudaQwen3DynamicGraphEngine early(stop, model, single);
        early.submit_request(short_row);
        require(early.poll().completed.empty(), "EOS before decode");
        require(early.poll().completed == std::vector<SeqId>{3} && early.stats().replay_rows == 1,
                "EOS didn't stop replay");
        early.submit_request({1, prompt(6), 1});
        require(early.poll().completed == std::vector<SeqId>{1}, "uncollected EOS retained a slot");
        require(early.take_result(3) == std::vector<TokenId>(reference[0].begin(), reference[0].begin()+2) &&
                early.take_result(1) == std::vector<TokenId>{reference[0][0]}, "EOS output drift");
    }
    DynamicGraphOptions options{2, 256, true, 1};
    require(!options.batch_decode, "default changed to whole-batch replay");
    options.batch_decode = batched;
    CudaQwen3DynamicGraphEngine engine(config, model, options);
#ifdef LEAF_TRACE_ONLINE_GRAPH
    const auto allocated = trace::allocations;
#endif
    const auto tick = [&](std::size_t rows, std::vector<SeqId> done = {}) {
        const auto prior = engine.stats();
#ifdef LEAF_TRACE_ONLINE_GRAPH
        const auto before = trace::launches;
#endif
        const auto result = engine.poll();
        require(result.batch_executed && result.completed == done, "dynamic poll completion");
        const auto after = engine.stats();
        require(after.buckets == (batched ? 3U : 2U) && after.replay_rows == prior.replay_rows + rows &&
                after.replay_batches == prior.replay_batches + (rows != 0), "wrong committed graph count");
#ifdef LEAF_TRACE_ONLINE_GRAPH
        require(trace::launches == before + (batched ? (rows != 0) : rows) && trace::allocations == allocated,
                "unexpected launches or allocation");
#endif
    };
    engine.submit_request(short_row);
    engine.submit_request(long_row);
    engine.submit_request({9, prompt(6), 1});
    expect_error<std::length_error>([&]{engine.submit_request({7, prompt(6), 1});}, "queue overflow");
    expect_error<std::invalid_argument>([&]{engine.submit_request(short_row);}, "duplicate ID");
    expect_error<std::logic_error>([&]{(void)engine.generate_batch(initial);}, "finite during online");
    engine.cancel_request(9);
    tick(0); // short prompt and 250 tokens of the long one
    tick(0); // short decode shares an eager batch with the remaining four tokens
    tick(2); // long row at 254
    tick(2); // long row at 255 crosses the split threshold
    tick(2);
    tick(2, {1,3});
    require(engine.stats().eager_decode_rows == 1 && engine.stats().replay_rows == 8, "mixed batch replay");
    expect_error<std::invalid_argument>([&]{engine.submit_request(long_row);}, "uncollected ID reused");
    require(engine.take_result(3) == reference[0] && engine.take_result(1) == reference[1], "online token drift");
    require(!engine.has_online_requests() && !engine.poll().batch_executed, "queue not drained");
    // Releasing slot zero must not move slot one. A waiter gets the freed slot.
    engine.submit_request(short_row);
    engine.submit_request({7, prompt(6), 3});
    engine.submit_request({1, prompt(6), 2});
    tick(0);
    engine.cancel_request(3);
    tick(0);
    tick(2, {1,7});
    require(engine.take_result(1) == std::vector<TokenId>(reference[0].begin(), reference[0].begin()+2) &&
            engine.take_result(7) == std::vector<TokenId>(reference[0].begin(), reference[0].begin()+3), "recycled slot drift");
    require(engine.stats().replay_rows == 2 && engine.stats().eager_decode_rows == 1, "session counters leaked");
#ifdef LEAF_TRACE_ONLINE_GRAPH
    const auto before_finite = trace::launches;
#endif
    require(engine.generate_batch(initial) == reference && engine.stats().replay_rows == 8 &&
            engine.stats().replay_batches == 4 && engine.stats().eager_decode_rows == 1, "finite after drain");
#ifdef LEAF_TRACE_ONLINE_GRAPH
    require(trace::launches - before_finite == (batched ? 4U : 8U) && trace::allocations == allocated,
            "finite graph launch count or forward allocation");
#endif
    engine.submit_request({42, prompt(1), 0});
    const auto idle = engine.poll();
    require(!idle.batch_executed && idle.completed == std::vector<SeqId>{42} && !engine.stats().replay_rows,
            "zero budget replayed");
#ifdef LEAF_TRACE_ONLINE_GRAPH
    engine.submit_request(short_row);
    engine.submit_request({7, prompt(6), 3});
    tick(0);
    const auto successes = trace::launches;
    trace::reject_nth = batched ? 1 : 2;
    expect_error<std::runtime_error>([&]{(void)engine.poll();}, "graph launch didn't fail");
    require(!trace::reject_nth && trace::launches == successes + !batched && !engine.stats().replay_rows,
            "partial batch committed or retried");
    expect_error<std::logic_error>([&]{(void)engine.poll();}, "poll after failure");
    expect_error<std::logic_error>([&]{engine.submit_request({8, prompt(6), 1});}, "submit after failure");
#endif
    require(engine.take_result(42).empty(), "lost completed result");
    std::cout << (batched ? "batch" : "row") << " graph: mixed fallback, 8+2 online and 8 finite rows, stable KV reuse\n";
}

void changing_widths(const leaf::Qwen3Config& config, const auto& model, auto& eager, bool group) {
    using namespace leaf;
    const std::vector<TokenId> prompt{9707, 13, 9707, 13, 9707, 13};
    const Request longest{81, prompt, 7};
    const auto expected = eager.generate_batch(std::span(&longest, 1)).front();
    require(expected.size() == 7, "unexpected EOS in shrinking batch");
    DynamicGraphOptions options{4, 256, true, 0, true};
    require(!options.group_mixed_decode, "mixed grouping must be opt-in");
    options.group_mixed_decode = group;
    CudaQwen3DynamicGraphEngine engine(config, model, options);
    require(engine.stats().buckets == 4, "missing single-row or multirow bucket");
    const Request requests[]{{13, prompt, 5}, {7, prompt, 6}, longest, {5, prompt, 2}};
#ifdef LEAF_TRACE_ONLINE_GRAPH
    const auto allocated = trace::allocations;
    const auto before = trace::launches;
#endif
    for (int i = 0; i < 3; ++i) engine.submit_request(requests[i]);
    const int widths[]{0, 3, group ? 3 : 0, 4, 3, 2, 1};
    const SeqId done[]{5, 13, 7, 81};
    for (int step = 0; step < 7; ++step) {
        if (step == 2) engine.submit_request(requests[3]);
        const auto prior = engine.stats();
        const auto event = engine.poll();
        const auto now = engine.stats();
        require(event.batch_executed && now.replay_rows == prior.replay_rows + widths[step] &&
                now.replay_batches == prior.replay_batches + (widths[step] != 0) &&
                now.eager_decode_rows == (group || step < 2 ? 0U : 3U) &&
                now.mixed_replay_rows == (group && step >= 2 ? 3U : 0U) &&
                now.mixed_replay_batches == (group && step >= 2 ? 1U : 0U),
                "wrong late-arrival fallback or batch width");
        if (step < 3) require(event.completed.empty(), "premature completion");
        else require(event.completed == std::vector<SeqId>{done[step - 3]}, "shrinking completion order");
#ifdef LEAF_TRACE_ONLINE_GRAPH
        require(trace::launches == before + now.replay_batches && trace::allocations == allocated,
                "unexpected SDK launch count per poll");
#endif
    }
    for (const auto& r : requests) {
        require(engine.take_result(r.id) == std::vector<TokenId>(expected.begin(), expected.begin() + r.max_new_tokens),
                "late arrival or shrinking batch changed tokens");
    }
    require(!engine.has_online_requests() && engine.stats().replay_rows == (group ? 16U : 13U) &&
            engine.stats().replay_batches == (group ? 6U : 5U), "online session did not drain");
    std::cout << "late arrival: pure widths=3,4,3,2,1 grouped=" << group
              << " graph_batches=" << engine.stats().replay_batches << " rows=" << engine.stats().replay_rows << '\n';
    if (!group) return;

    // With two short prompts the third row spans three chunks. The first
    // mixed step has no sample for that row and the second one does.
    auto long_prompt = prompt;
    while (long_prompt.size() < 512) long_prompt.push_back(long_prompt.size() % 2 ? 13 : 9707);
    const Request set[]{{6, prompt, 6}, {5, prompt, 5}, {1, long_prompt, 3}};
    const auto result = engine.generate_batch(set);
    require(result.size() == 3 && result[0] == std::vector<TokenId>(expected.begin(), expected.begin() + 6) &&
            result[1] == std::vector<TokenId>(expected.begin(), expected.begin() + 5) &&
            result[2] == std::vector<TokenId>{9707, 13, 9707}, "partial/final prefill output order changed");
    const auto counts = engine.stats();
    require(counts.mixed_replay_batches == 2 && counts.mixed_replay_rows == 4 &&
            !counts.eager_decode_rows && counts.replay_rows == 11 && counts.replay_batches == 5,
            "finite mixed subgroup accounting");
#ifdef LEAF_TRACE_ONLINE_GRAPH
    require(trace::launches == before + 11 && trace::allocations == allocated, "unexpected finite work");
    engine.submit_request(requests[0]);
    engine.submit_request(requests[1]);
    require(engine.poll().completed.empty(), "unexpected short prompt completion");
    engine.submit_request(set[2]);
    const auto successes = trace::launches;
    trace::reject_nth = 1;
    expect_error<std::runtime_error>([&]{(void)engine.poll();}, "mixed launch failure not propagated");
    expect_error<std::logic_error>([&]{(void)engine.poll();}, "failed mixed batch retried");
    require(!trace::reject_nth && trace::launches == successes && !engine.stats().replay_rows &&
            !engine.stats().mixed_replay_batches, "failed mixed submission counted as completed");
#endif
}

void check_graph_engines(const leaf::Qwen3Config& config, const auto& model, auto& eager) {
    dynamic_queue(config, model, eager, false);
    dynamic_queue(config, model, eager, true);
    changing_widths(config, model, eager, false);
    changing_widths(config, model, eager, true);
    expect_error<std::invalid_argument>([&]{
        leaf::CudaQwen3DynamicGraphEngine invalid(config, model, {4, 256, true, 0, false, true});
    }, "mixed grouping accepted without batch graphs");
}
#endif
}
int main(int argc,char** argv){
#ifdef LEAF_ENABLE_CUDA_GRAPH
    if (argc != 2 && argc != 4) return 2;
#else
    if (argc != 2) return 2;
#endif
    try{
        using namespace leaf;
        check(cudaSetDevice(0));
        const std::filesystem::path model_dir(argv[1]);
        const auto config=load_qwen3_config(model_dir);
#ifdef LEAF_ENABLE_CUDA_GRAPH
        // Optional local quantized checkpoints are not required by CTest.
        if (argc == 4) {
            const auto run = [&]<class Host, class Engine>() {
                const Host mapped(argv[3], config);
                const CudaQuantWeights weights(mapped.weights(), 0, cudaStreamPerThread);
                Engine eager(config, weights, 2, 256, true);
                check_graph_engines(config, weights, eager);
            };
            const std::string_view mode(argv[2]);
            if (mode == "--w8") run.operator()<MappedW8ModelWeights, CudaQwen3W8Engine>();
            else if (mode == "--w4") run.operator()<MappedW4ModelWeights, CudaQwen3W4Engine>();
            else return 2;
            return 0;
        }
#endif
        const auto tokenizer=Tokenizer::load(model_dir/"tokenizer.json",config.vocab_size);
        const auto prompt_a=tokenizer.encode("Hello."),prompt_b=tokenizer.encode("Hi.");
        const auto long_prompt=tokenizer.encode("Hello. Hi. Hello.");
        require(prompt_a.size()==2&&prompt_b.size()==2&&long_prompt.size()>2,"online test prompt lengths changed");
        const MappedModelWeights host(model_dir/"model.safetensors",config);
        CudaModelWeights weights(host.weights(),0,cudaStreamPerThread);
        {
            CudaQwen3Engine engine(config,weights.weights(),tokenizer,0,1,2,false,2);
            const auto reference=[&](SeqId id,const std::vector<TokenId>& prompt,Pos budget){
                const std::array<Request,1> request{{{id,prompt,budget}}};
                return engine.generate_batch(request).front();
            };
            const auto a_two=reference(100,prompt_a,2);
            const auto a_one=reference(101,prompt_a,1);
            const auto b_one=reference(102,prompt_b,1);
            require(a_two.size()==2&&a_one.size()==1&&b_one.size()==1,"online test reference budgets changed");

            engine.submit_request({1,prompt_a,2});
            // Invalid waiters must be rejected now, not later during promotion.
            expect_error<std::invalid_argument>([&]{engine.submit_request({90,{},1});},"empty waiter accepted");
            expect_error<std::invalid_argument>([&]{engine.submit_request({90,prompt_a,-1});},"negative budget accepted");
            expect_error<std::length_error>([&]{engine.submit_request({90,prompt_a,std::numeric_limits<Pos>::max()});},"overflow budget accepted");
            expect_error<std::length_error>([&]{engine.submit_request({90,std::vector<TokenId>(2049,prompt_a[0]),0});},"overlong prompt accepted");
            expect_error<std::out_of_range>([&]{engine.submit_request({90,{config.vocab_size},1});},"invalid token accepted");
            expect_error<std::length_error>([&]{engine.submit_request({90,long_prompt,1});},"unchunked over-budget waiter accepted");
            engine.submit_request({2,prompt_b,1});
            engine.submit_request({3,prompt_a,1});
            expect_error<std::length_error>([&]{engine.submit_request({4,prompt_a,1});},"admission queue accepted overflow");
            expect_error<std::invalid_argument>([&]{engine.submit_request({2,prompt_a,1});},"duplicate queued ID accepted");
            expect_error<std::logic_error>([&]{(void)engine.generate("Hi.",1);},"legacy generate accepted live online ownership");
            expect_error<std::logic_error>([&]{(void)engine.take_result(2);},"queued result available prematurely");
            expect_poll(engine,true,{}); // first token, request 1 remains active
            expect_poll(engine,true,{1}); // free its KV slot and promote request 2
            // Keep result 1 uncollected: it must not prevent GPU slot reuse.
            expect_poll(engine,true,{2}); // request 3 is now active
            expect_error<std::invalid_argument>([&]{engine.submit_request({1,prompt_a,1});},"completed ID reused before take");
            expect_poll(engine,true,{3});
            require(engine.take_result(1)==a_two&&engine.take_result(2)==b_one&&engine.take_result(3)==a_one,
                    "queued token vectors differ from exact finite-batch references");
            expect_error<std::out_of_range>([&]{(void)engine.take_result(1);},"result could be taken twice");
            // Overflow was rejected without retaining request ID 4.
            engine.submit_request({4,prompt_a,1});
            expect_poll(engine,true,{4});
            require(engine.take_result(4)==a_one,"overflow rollback or ID reuse failed");
            require(!engine.has_online_requests(),"drained online session retains ownership");
            expect_poll(engine,false,{});

            // Cancel after actual prefill, cancel the queue head, then preserve FIFO.
            engine.submit_request({10,prompt_a,2});
            expect_poll(engine,true,{});
            engine.submit_request({11,prompt_a,1});
            engine.submit_request({12,prompt_b,1});
            engine.cancel_request(11);
            engine.submit_request({13,prompt_a,1});
            engine.cancel_request(10);
            expect_poll(engine,true,{12});
            expect_poll(engine,true,{13});
            require(engine.take_result(12)==b_one&&engine.take_result(13)==a_one,"cancel changed FIFO or contaminated reused KV");
            expect_error<std::out_of_range>([&]{(void)engine.take_result(10);},"cancel retained active result");
            expect_error<std::out_of_range>([&]{engine.cancel_request(11);},"cancelled waiter still present");
            engine.submit_request({11,prompt_b,1});
            expect_poll(engine,true,{11});
            engine.cancel_request(11); // discard a completed result and release its ID
            expect_error<std::out_of_range>([&]{(void)engine.take_result(11);},"completed cancellation retained result");

            // Zero-budget sequences still occupy a logical slot until poll collects them.
            engine.submit_request({20,prompt_a,0});
            engine.submit_request({21,long_prompt,0}); // no per-batch work, so length > budget is valid
            engine.submit_request({22,prompt_b,0});
            expect_poll(engine,false,{20,21,22});
            require(engine.take_result(20).empty()&&engine.take_result(21).empty()&&engine.take_result(22).empty(),
                    "queued zero-budget results are not empty");
            require(!engine.has_online_requests(),"zero-budget chain failed to drain");
            expect_poll(engine,false,{});

            // Mixed zero and nonzero waiters finish logically while executing at most one batch.
            engine.submit_request({30,prompt_a,0});
            engine.submit_request({31,prompt_b,1});
            engine.submit_request({32,prompt_a,0});
            expect_poll(engine,true,{30,31,32});
            require(engine.take_result(30).empty()&&engine.take_result(31)==b_one&&engine.take_result(32).empty(),
                    "mixed zero/nonzero waiters failed");
            require(reference(103,prompt_a,1)==a_one,"legacy generation failed after online drain");
            std::cout<<"bounded FIFO: overflow rollback, validation, exact tokens, result ownership, partial cancel and zero budgets passed\n";
        }
        {
            CudaQwen3Engine no_queue(config,weights.weights(),tokenizer,0,1,2,false,0);
            no_queue.submit_request({40,prompt_a,2});
            expect_error<std::length_error>([&]{no_queue.submit_request({41,prompt_b,1});},"zero-capacity queue accepted waiter");
            no_queue.cancel_request(40);
            no_queue.submit_request({41,prompt_b,1});
            expect_poll(no_queue,true,{41});
            require(no_queue.take_result(41).size()==1&&!no_queue.has_online_requests(),"disabled queue could not recover after rejection");
            std::cout<<"queue capacity zero preserves immediate rejection and recovery\n";
        }
#ifdef LEAF_ENABLE_CUDA_GRAPH
        CudaQwen3FastFlashEngine eager(config, weights.weights(), tokenizer, 0, 2, 256, true);
        check_graph_engines(config, weights.weights(), eager);
#endif
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
