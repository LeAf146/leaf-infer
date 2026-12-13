#include "engine_cuda.h"

#include <cuda_runtime_api.h>

#include <array>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#ifdef LEAF_ENABLE_CUDA_GRAPH
// Each argument is an exact decode window START:COUNT, not an inferred prompt length.
static bool parse_window(std::string_view arg, std::vector<leaf::Pos>& positions) {
    const auto* end = arg.data() + arg.size();
    leaf::Pos start = 0, count = 0;
    const auto [colon, a] = std::from_chars(arg.data(), end, start);
    if (a != std::errc{} || colon == end || *colon != ':') return false;
    const auto [last, b] = std::from_chars(colon + 1, end, count);
    constexpr auto limit = leaf::Qwen3Config::context_limit;
    if (b != std::errc{} || last != end || start <= 0 || start >= limit || count <= 0 ||
        count > limit - start || positions.size() + count >= static_cast<std::size_t>(limit)) return false;
    for (leaf::Pos i = 0; i < count; ++i) positions.push_back(start + i);
    return true;
}
#endif

// Read the pre-tokenized schedule from stdin. Only the synchronous engine
// call is timed; model setup, input parsing and reporting stay outside it.
template<class Engine>
int run(const char* model_path, [[maybe_unused]] std::span<const leaf::Pos> positions = {},
        const char* checkpoint = nullptr) {
    try {
        using namespace leaf;
        using Clock = std::chrono::steady_clock;
        if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("cannot select CUDA device 0");
        const std::filesystem::path model(model_path);
        const auto config = load_qwen3_config(model);
        const auto tokenizer = Tokenizer::load(model / "tokenizer.json", config.vocab_size);
        constexpr bool w8 = std::is_same_v<Engine, CudaQwen3W8Engine>;
        constexpr bool w4 = std::is_same_v<Engine, CudaQwen3W4Engine>;
        using Packed = std::conditional_t<w4, MappedW4ModelWeights, MappedW8ModelWeights>;
        using Host = std::conditional_t<w8 || w4, Packed, MappedModelWeights>;
        using DeviceWeights = std::conditional_t<w8 || w4, CudaQuantWeights, CudaModelWeights>;
        const Host host(checkpoint ? std::filesystem::path(checkpoint) : model / "model.safetensors", config);
        if constexpr (w4) {
            // The max/7 archive remains a format and kernel reference only.
            if (!host.uses_ls3())
                throw std::invalid_argument("--w4 requires LS3 weights; convert from BF16 with --ls3");
        }
        const DeviceWeights weights(host.weights(), 0, cudaStreamPerThread);
        const char* mode = nullptr;
        const auto setup = Clock::now();
        auto engine = [&]() -> Engine {
#ifdef LEAF_ENABLE_CUDA_GRAPH
            if constexpr (std::is_same_v<Engine, CudaQwen3FastGraphEngine>) {
                mode = "FLASH_FAST_GRAPH";
                return Engine(config, weights.weights(), positions);
            } else
#endif
            if constexpr (w8 || w4) {
                mode = w4 ? "FLASH_FAST_W4" : "FLASH_FAST_W8";
                return Engine(config, weights);
            } else {
                mode = Engine::attention_mode == CudaAttentionMode::FlashFast ? "FLASH_FAST" :
                       Engine::attention_mode == CudaAttentionMode::FlashBorrowed ? "FLASH_BORROWED" :
                       Engine::attention_mode == CudaAttentionMode::Flash ? "FLASH" : "NAIVE";
                return Engine(config, weights.weights(), tokenizer, 0, 1, 2048, false);
            }
        }();
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("model setup failed");
        std::cerr << "engine_setup_us="
                  << std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - setup).count() << '\n';
        std::cout << "attention=" << mode << '\n';
        std::size_t calls = 0;
        if (!(std::cin >> calls) || !calls || calls > 10000) return 2;
        for (SeqId id = 1; id <= calls; ++id) {
            Pos length = 0, budget = 0;
            if (!(std::cin >> length >> budget) || length <= 0 || length > Qwen3Config::context_limit ||
                budget <= 0 || budget > Qwen3Config::context_limit - length) return 2;
            std::array<Request, 1> requests{{{id, std::vector<TokenId>(static_cast<std::size_t>(length)), budget}}};
            for (auto& token : requests[0].prompt_tokens)
                if (!(std::cin >> token) || token < 0 || token >= config.vocab_size) return 2;
            const auto start = Clock::now();
            const auto generated = engine.generate_batch(requests);
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            if (generated.size() != 1 || generated.front().empty()) throw std::runtime_error("missing output");
#ifdef LEAF_ENABLE_CUDA_GRAPH
            if constexpr (std::is_same_v<Engine, CudaQwen3FastGraphEngine>)
                std::cerr << "replays=" << engine.last_replay_count() << '\n';
#endif
            std::cout << ns;
            for (const auto token : generated.front()) std::cout << ' ' << token;
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "leaf benchmark: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2) return run<leaf::CudaQwen3Engine>(argv[1]);
    if (argc == 3 && std::string_view(argv[2]) == "--flash") return run<leaf::CudaQwen3FlashEngine>(argv[1]);
    if (argc == 3 && std::string_view(argv[2]) == "--flash-borrowed") return run<leaf::CudaQwen3BorrowedFlashEngine>(argv[1]);
    if (argc == 3 && std::string_view(argv[2]) == "--flash-fast") return run<leaf::CudaQwen3FastFlashEngine>(argv[1]);
    if (argc == 4 && std::string_view(argv[2]) == "--w8") return run<leaf::CudaQwen3W8Engine>(argv[1], {}, argv[3]);
    if (argc == 4 && std::string_view(argv[2]) == "--w4") return run<leaf::CudaQwen3W4Engine>(argv[1], {}, argv[3]);
#ifdef LEAF_ENABLE_CUDA_GRAPH
    if (argc >= 3 && std::string_view(argv[2]) == "--flash-fast-graph") {
        std::vector<leaf::Pos> positions;
        for (int i = 3; i < argc; ++i)
            if (!parse_window(argv[i], positions)) return 2;
        return run<leaf::CudaQwen3FastGraphEngine>(argv[1], positions);
    }
#endif
    return 2;
}
