#include "engine_prefix_cuda.h"

#include <cuda_runtime_api.h>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace leaf;
using Clock = std::chrono::steady_clock;
int number(std::string_view text, int limit) {
    int n = 0;
    const auto [p, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
    if (ec != std::errc{} || p != text.data() + text.size() || n < 1 || n > limit)
        throw std::invalid_argument("invalid benchmark integer");
    return n;
}
void device_sync() {
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA synchronization failed");
}
template<class Engine>
void serve(Engine& engine, std::string_view mode) {
    std::cout << "ready " << mode << std::endl;
    int count = 0;
    while (std::cin >> count) {
        if (count < 1 || count > 8) throw std::invalid_argument("batch must be 1..8");
        std::vector<Request> requests;
        for (int i = 0; i < count; ++i) {
            int length = 0, budget = 0;
            if (!(std::cin >> length >> budget) || length < 1 || budget < 1 || length + budget > 2048)
                throw std::invalid_argument("invalid request length or budget");
            Request request{static_cast<SeqId>(i + 1), std::vector<TokenId>(length), budget};
            for (auto& token : request.prompt_tokens)
                if (!(std::cin >> token) || token < 0 || token >= 151936)
                    throw std::invalid_argument("invalid input token");
            requests.push_back(std::move(request));
        }
        // Each window starts without reusable prefixes. Cache cleanup and the
        // preceding fence are excluded on both sides of the framework comparison.
        if constexpr (std::is_same_v<Engine, CudaQwen3PrefixEngine>) engine.clear_prefix_cache();
        device_sync();
        const auto start = Clock::now();
        const auto output = engine.generate_batch(requests);
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        device_sync(); // Confirm generate_batch returned host-visible, completed results.
        const auto stats = engine.stats();
        if (output.size() != requests.size()) throw std::runtime_error("missing result");
        if constexpr (std::is_same_v<Engine, CudaQwen3PrefixEngine>) {
            if (stats.cache_hits || stats.reused_tokens) throw std::runtime_error("unexpected prefix reuse");
        }
        std::cout << ns << ' ' << stats.replay_batches << ' ' << stats.replay_rows << ' '
                  << stats.eager_decode_rows;
        for (const auto& row : output) {
            if (row.empty()) throw std::runtime_error("empty generation");
            std::cout << ' ' << row.size();
            for (auto token : row) std::cout << ' ' << token;
        }
        std::cout << std::endl;
    }
}
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    try {
        const std::filesystem::path model(argv[1]);
        const std::string_view mode(argv[2]);
        const auto max_batch_tokens = number(argv[3], 2048);
        if (mode != "dense" && mode != "paged") throw std::invalid_argument("expected dense or paged");
        if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("cannot select device");
        const auto config = load_qwen3_config(model);
        const auto tokenizer = Tokenizer::load(model / "tokenizer.json", config.vocab_size);
        const MappedModelWeights host(model / "model.safetensors", config);
        const CudaModelWeights weights(host.weights(), 0, cudaStreamPerThread);
        const auto start = Clock::now();
        if (mode == "dense") {
            CudaQwen3DynamicGraphEngine engine(config, weights.weights(),
                {8, static_cast<std::size_t>(max_batch_tokens), true, 0, true, false});
            device_sync();
            std::cerr << "setup_ns=" << std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count() << '\n';
            serve(engine, mode);
        } else {
            PrefixCacheOptions options{1024, 1024, "vllm-batch-bf16", 0, 0, PrefixExecution::FlashPagedBatchGraph};
            CudaQwen3PrefixEngine engine(config, weights.weights(), tokenizer, options, 0, 8, max_batch_tokens, true);
            device_sync();
            std::cerr << "setup_ns=" << std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count() << '\n';
            serve(engine, mode);
        }
    } catch (const std::exception& e) {
        std::cerr << "batch comparison: " << e.what() << '\n';
        return 1;
    }
}
