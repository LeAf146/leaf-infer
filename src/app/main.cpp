#include "engine_cuda.h"
#ifdef LEAF_ENABLE_CUDA_GRAPH
#include "engine_prefix_cuda.h"
#endif

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using Algo = leaf::AttentionAlgo;
using Format = leaf::CudaWeightMode;
struct Choice { std::string_view name; Algo algorithm; };
constexpr Choice choices[]{
    {"naive", Algo::Naive}, {"flash", Algo::Flash}, {"flash-paged", Algo::FlashPaged},
    {"flash-borrowed", Algo::FlashBorrowed}, {"flash-fast", Algo::FlashFast}
};
constexpr leaf::Pos max_graph_steps = 31;
struct Options {
    std::filesystem::path model;
    std::vector<std::string_view> prompts;
    leaf::Pos max_new_tokens = 32;
    Choice attention = choices[0];
    Format format = Format::BF16;
    std::filesystem::path checkpoint;
    bool graph = false;
    bool dynamic = false;
    bool batch = false;
    leaf::Pos graph_steps = max_graph_steps;
    bool diagnostics = false;
    bool help = false;
};

void usage(std::ostream& out) {
    out << "Usage: leaf-infer --model DIR --prompt TEXT [--max-new-tokens N] [options]\n"
           "  --model DIR          Qwen3-0.6B model directory\n"
           "  --prompt TEXT        raw UTF-8 prompt\n"
           "  --max-new-tokens N   greedy generation budget (default: 32)\n"
           "  --attention MODE     naive (default), flash, flash-borrowed, flash-fast, flash-paged\n"
           "                       flash-paged selects paged KV; other modes use contiguous KV\n"
           "  --w8 FILE | --w4 FILE  local W8 or W4-LS3 checkpoint; defaults to flash-fast\n"
#ifdef LEAF_ENABLE_CUDA_GRAPH
           "  --graph              BF16 flash-fast only; capture the first decode positions\n"
           "  --graph-steps N      cap captured positions at 1..31 (default: 31); rest eager\n"
           "  --graph-dynamic      flash-fast decode graphs for BF16, W8 or W4-LS3; excludes --graph\n"
           "  --graph-batch        1..8 --prompt TEXT arguments; --max-new-tokens applies to each\n"
           "                       flash-fast (default) or flash-paged; returns an ordered JSON array\n"
           "                       exclusive with --graph, --graph-dynamic and --graph-steps\n"
#else
           "  --graph, --graph-dynamic, --graph-batch  unavailable: rebuild with ENABLE_CUDA_GRAPH=ON\n"
#endif
           "  --diagnostics        write selected path and graph counts to stderr\n"
           "  --help               show this help\n";
}

leaf::Pos parse_count(std::string_view arg, std::string_view text) {
    leaf::Pos value = -1;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < 0) {
        throw std::invalid_argument(std::string(arg) + " must be a nonnegative integer");
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    Options result;
    bool have_model = false, have_budget = false, have_steps = false;
    std::optional<Choice> attention;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto once = [&](bool& seen) {
            if (seen) throw std::invalid_argument(std::string(arg) + " may only be specified once");
            seen = true;
        };
        const auto value = [&]() -> std::string_view {
            if (++i >= argc || (arg != "--prompt" && std::string_view(argv[i]).starts_with("--")))
                throw std::invalid_argument("missing value after " + std::string(arg));
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") result.help = true;
        else if (arg == "--diagnostics") once(result.diagnostics);
        else if (arg == "--graph") once(result.graph);
        else if (arg == "--graph-dynamic") once(result.dynamic);
        else if (arg == "--graph-batch") once(result.batch);
        else if (arg == "--model") {
            once(have_model);
            result.model = value();
        } else if (arg == "--prompt") {
            if (result.prompts.size() == 8) throw std::invalid_argument("at most 8 prompts per batch");
            result.prompts.push_back(value());
        } else if (arg == "--max-new-tokens") {
            once(have_budget);
            result.max_new_tokens = parse_count(arg, value());
        } else if (arg == "--attention") {
            if (attention) throw std::invalid_argument("--attention may only be specified once");
            const auto name = value();
            const auto it = std::ranges::find(choices, name, &Choice::name);
            if (it == std::end(choices)) throw std::invalid_argument("unknown attention mode: " + std::string(name));
            attention = *it;
        } else if (arg == "--w8" || arg == "--w4") {
            if (result.format != Format::BF16) throw std::invalid_argument("specify only one of --w8 and --w4");
            result.format = arg == "--w8" ? Format::W8 : Format::W4;
            result.checkpoint = value();
            if (result.checkpoint.empty()) throw std::invalid_argument("empty quantized checkpoint path");
        } else if (arg == "--graph-steps") {
            once(have_steps);
            result.graph_steps = parse_count(arg, value());
            if (!result.graph_steps || result.graph_steps > max_graph_steps)
                throw std::invalid_argument("--graph-steps must be in 1..31");
        } else throw std::invalid_argument("unknown option: " + std::string(arg));
    }
    if (result.help) return result;
    if (!have_model || result.model.empty() || result.prompts.empty())
        throw std::invalid_argument("--model and --prompt are required");
    if (!result.batch && result.prompts.size() > 1)
        throw std::invalid_argument("--prompt may only be specified once without --graph-batch");
    if (result.graph + result.dynamic + result.batch > 1)
        throw std::invalid_argument("choose only one of --graph, --graph-dynamic and --graph-batch");
    if (have_steps && !result.graph) throw std::invalid_argument("--graph-steps requires --graph");
#ifndef LEAF_ENABLE_CUDA_GRAPH
    if (result.graph || result.dynamic || result.batch)
        throw std::invalid_argument("graph execution requires a build with ENABLE_CUDA_GRAPH=ON");
#endif
    if (result.graph && result.format != Format::BF16)
        throw std::invalid_argument("--graph requires BF16 weights; use --graph-dynamic for quantized decode");
    if (result.batch) {
        if (attention && attention->algorithm != Algo::FlashFast && attention->algorithm != Algo::FlashPaged)
            throw std::invalid_argument("--graph-batch requires --attention flash-fast or flash-paged");
        if (!attention) attention = Choice{"flash-fast", Algo::FlashFast};
    } else if (result.graph || result.dynamic || result.format != Format::BF16) {
        if (attention && attention->algorithm != Algo::FlashFast)
            throw std::invalid_argument("quantization and graph modes require --attention flash-fast");
        attention = Choice{"flash-fast", Algo::FlashFast};
    }
    if (attention) result.attention = *attention;
    return result;
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class Stream {
public:
    Stream() { check(cudaStreamCreateWithFlags(&value_, cudaStreamNonBlocking), "create upload stream"); }
    ~Stream() { if (value_) cudaStreamDestroy(value_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    [[nodiscard]] cudaStream_t get() const noexcept { return value_; }
    void close() { if (value_) { check(cudaStreamDestroy(value_), "destroy upload stream"); value_ = nullptr; } }
private:
    cudaStream_t value_ = nullptr;
};

struct Result {
    std::string text;
    std::size_t buckets = 0, replays = 0, eager_decode = 0, replay_batches = 0;
};

#ifdef LEAF_ENABLE_CUDA_GRAPH
// Tokenizer::decode returns valid UTF-8, including for truncated byte sequences.
void append_json_text(std::string& out, std::string_view text) {
    constexpr char hex[] = "0123456789abcdef";
    out += '"';
    for (const unsigned char ch : text) {
        if (ch < 0x20) {
            out += "\\u00";
            out += hex[ch >> 4];
            out += hex[ch & 15];
        } else {
            if (ch == '"' || ch == '\\') out += '\\';
            out += static_cast<char>(ch);
        }
    }
    out += '"';
}

std::string batch_json(const leaf::Tokenizer& tokenizer, std::span<const leaf::Request> requests,
                       const std::vector<std::vector<leaf::TokenId>>& outputs) {
    if (outputs.size() != requests.size()) throw std::logic_error("incomplete batch output");
    std::string result = "[";
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (i) result += ',';
        result += "{\"id\":" + std::to_string(requests[i].id) + ",\"text\":";
        append_json_text(result, tokenizer.decode(outputs[i]));
        result += ",\"token_ids\":[";
        for (std::size_t j = 0; j < outputs[i].size(); ++j) {
            if (j) result += ',';
            result += std::to_string(outputs[i][j]);
        }
        result += "]}";
    }
    result += ']';
    return result;
}
#endif

Result generate(const Options& options, const leaf::Qwen3Config& config, const leaf::Tokenizer& tokenizer,
                const std::filesystem::path& model, std::span<const leaf::Request> requests) {
    using namespace leaf;
#ifdef LEAF_ENABLE_CUDA_GRAPH
    const auto dynamic = [&](const auto& weights) -> Result {
        if (options.attention.algorithm == Algo::FlashPaged) {
            // The one-shot CLI starts cold. Reserve each prompt and its full
            // generation budget; duplicate prompts do not reduce admission cost.
            std::size_t pages = 0;
            for (const auto& r : requests) {
                const auto tokens = r.prompt_tokens.size() + static_cast<std::size_t>(r.max_new_tokens);
                pages += (tokens + 15) / 16;
            }
            PrefixCacheOptions cache{pages, pages, "cli-batch", 0, 0, PrefixExecution::FlashPagedBatchGraph};
            CudaQwen3PrefixEngine engine(config, weights, tokenizer, cache, 0, requests.size(), 256, true);
            const auto outputs = engine.generate_batch(requests);
            const auto counts = engine.stats();
            return {batch_json(tokenizer, requests, outputs), 0, counts.replay_rows,
                    counts.eager_decode_rows, counts.replay_batches};
        }
        DynamicGraphOptions graph;
        if (options.batch) {
            graph.max_active_sequences = requests.size();
            graph.max_batch_tokens = 256;
            graph.chunked_prefill = true;
            graph.batch_decode = true;
        }
        CudaQwen3DynamicGraphEngine engine(config, weights, graph);
        const auto outputs = engine.generate_batch(requests);
        const auto counts = engine.stats();
        return {options.batch ? batch_json(tokenizer, requests, outputs) : tokenizer.decode(outputs.at(0)),
                counts.buckets, counts.replay_rows, counts.eager_decode_rows, counts.replay_batches};
    };
#endif
    const auto quantized = [&]<class Host, class Engine>() -> Result {
        const Host host(options.checkpoint, config);
        if constexpr (std::is_same_v<Host, MappedW4ModelWeights>) {
            if (!host.uses_ls3()) throw std::invalid_argument("--w4 requires a checkpoint converted with --ls3");
        }
        Stream stream;
        const CudaQuantWeights weights(host.weights(), 0, stream.get());
        stream.close();
#ifdef LEAF_ENABLE_CUDA_GRAPH
        if (options.dynamic || options.batch) return dynamic(weights);
#endif
        Engine engine(config, weights);
        return {tokenizer.decode(engine.generate_batch(requests).at(0))};
    };
    if (options.format == Format::W8) return quantized.operator()<MappedW8ModelWeights, CudaQwen3W8Engine>();
    if (options.format == Format::W4) return quantized.operator()<MappedW4ModelWeights, CudaQwen3W4Engine>();

    const MappedModelWeights host(model / "model.safetensors", config);
    Stream stream;
    const CudaModelWeights weights(host.weights(), 0, stream.get());
    stream.close();
#ifdef LEAF_ENABLE_CUDA_GRAPH
    if (options.dynamic || options.batch) return dynamic(weights.weights());
    if (options.graph) {
        const auto& request = requests.front();
        // The prompt produces the first token. Only subsequent positions can replay.
        std::vector<Pos> positions;
        for (Pos i = 0; i < options.graph_steps && i + 1 < request.max_new_tokens; ++i)
            positions.push_back(static_cast<Pos>(request.prompt_tokens.size()) + i);
        CudaQwen3FastGraphEngine engine(config, weights.weights(), positions);
        const auto outputs = engine.generate_batch(requests);
        const auto& tokens = outputs.at(0);
        const auto decode = tokens.empty() ? 0 : tokens.size() - 1;
        const auto hits = engine.last_replay_count();
        if (hits > decode) throw std::logic_error("invalid Graph replay count");
        return {tokenizer.decode(tokens), positions.size(), hits, decode - hits};
    }
#endif
    const auto eager = [&]<class Engine>() -> Result {
        Engine engine(config, weights.weights(), tokenizer, 0);
        return {engine.generate(options.prompts.front(), options.max_new_tokens)};
    };
    switch (options.attention.algorithm) {
        case Algo::Naive: return eager.operator()<CudaQwen3Engine>();
        case Algo::Flash: return eager.operator()<CudaQwen3FlashEngine>();
        case Algo::FlashBorrowed: return eager.operator()<CudaQwen3BorrowedFlashEngine>();
        case Algo::FlashFast: return eager.operator()<CudaQwen3FastFlashEngine>();
        case Algo::FlashPaged: return eager.operator()<CudaQwen3FlashPagedEngine>();
    }
    throw std::logic_error("unresolved attention mode");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_options(argc, argv);
        if (options.help) { usage(std::cout); return 0; }
        check(cudaSetDevice(0), "select CUDA device 0");
        const auto model = std::filesystem::canonical(options.model);
        const auto config = leaf::load_qwen3_config(model);
        const auto tokenizer = leaf::Tokenizer::load(model / "tokenizer.json", config.vocab_size);
        std::vector<leaf::Request> requests;
        requests.reserve(options.prompts.size());
        for (const auto prompt : options.prompts) {
            const auto id = static_cast<leaf::SeqId>(requests.size() + 1);
            requests.push_back({id, tokenizer.encode(prompt), options.max_new_tokens});
            const leaf::Sequence validated(id, requests.back().prompt_tokens, options.max_new_tokens,
                                           config.eos_tokens, leaf::Qwen3Config::context_limit);
            (void)validated;
        }
        const auto result = generate(options, config, tokenizer, model, requests);
        if (options.diagnostics) {
            const char* format = options.format == Format::W8 ? "w8" : options.format == Format::W4 ? "w4-ls3" : "bf16";
            std::cerr << "attention=" << options.attention.name
                      << " kv=" << (options.attention.algorithm == Algo::FlashPaged ? "paged" : "contiguous")
                      << " weights=" << format << " execution="
                       << (options.batch ? "batch-graph" : options.dynamic ? "dynamic" : options.graph ? "graph" : "eager");
            if (options.batch)
                std::cerr << " requests=" << requests.size() << " replay_batches=" << result.replay_batches
                          << " replay_rows=" << result.replays << " eager_decode=" << result.eager_decode;
            else if (options.graph || options.dynamic)
                std::cerr << " buckets=" << result.buckets << " replays=" << result.replays
                          << " eager_decode=" << result.eager_decode;
            std::cerr << '\n';
        }
        const auto& generated = result.text;
        std::cout << generated;
        if (generated.empty() || generated.back() != '\n') std::cout << '\n';
        return 0;
    } catch (const std::invalid_argument& error) {
        std::cerr << "leaf-infer: " << error.what() << '\n';
        usage(std::cerr);
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "leaf-infer: " << error.what() << '\n';
        return 1;
    }
}
