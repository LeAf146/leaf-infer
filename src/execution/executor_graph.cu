#include "executor_graph.h"
#include "kv_cache_paged_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace leaf {
namespace {
void check(cudaError_t status, const char* action) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}

void require_idle_capture(cudaStream_t stream) {
    cudaStreamCaptureStatus status{};
    check(cudaStreamIsCapturing(stream, &status), "query stream capture");
    if (status != cudaStreamCaptureStatusNone) throw std::logic_error("cannot nest decode graph capture");
}

// The first long-history step sees 256 keys, including its own append.
constexpr Pos split_position = cuda::flash_split_min_kv - 1;

constexpr std::size_t batch_width(std::size_t rows) {
    if (rows < 2 || rows > cuda::batch_detail::max_rows) return 0;
    return rows <= 2 ? 2 : rows <= 4 ? 4 : 8;
}

// Kernel arguments are copied by value at submission. Unlike an asynchronous
// host copy, this cannot observe the next request's position before its turn.
using Step = cuda::graph_detail::DecodeStep;
__global__ void stage_decode(const TokenId* src, TokenId* token, Step value, Step* step) {
    *token = *src;
    *step = value;
}

struct Allocation {
    void* data = nullptr;
    explicit Allocation(std::size_t bytes) { check(cudaMalloc(&data, bytes), "allocate graph storage"); }
    Allocation(const Allocation&) = delete;
    ~Allocation() { cudaFree(data); }
};

struct Recording {
    cudaStream_t stream;
    cudaGraph_t graph = nullptr;
    bool capturing = true;

    explicit Recording(cudaStream_t s) : stream(s) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin decode capture");
    }
    Recording(const Recording&) = delete;
    void end() {
        const auto status = cudaStreamEndCapture(stream, &graph);
        capturing = false;
        check(status, "end decode capture");
    }
    ~Recording() {
        if (capturing) cudaStreamEndCapture(stream, &graph);
        if (graph) cudaGraphDestroy(graph);
    }
};

struct Bucket {
    cudaGraphExec_t executable = nullptr;
    std::size_t nodes = 0;

    explicit Bucket(cudaGraph_t graph) {
        check(cudaGraphGetNodes(graph, nullptr, &nodes), "count decode nodes");
        if (!nodes) throw std::runtime_error("empty decode graph");
        std::vector<cudaGraphNode_t> list(nodes);
        check(cudaGraphGetNodes(graph, list.data(), &nodes), "inspect decode graph");
        for (auto node : list) {
            cudaGraphNodeType type{};
            check(cudaGraphNodeGetType(node, &type), "inspect decode node type");
            // Reject memory allocation/free, host callbacks and nested graphs.
            if (type != cudaGraphNodeTypeKernel && type != cudaGraphNodeTypeMemcpy &&
                type != cudaGraphNodeTypeMemset && type != cudaGraphNodeTypeEmpty)
                throw std::runtime_error("unsupported decode node type " + std::to_string(static_cast<int>(type)));
        }
        check(cudaGraphInstantiate(&executable, graph, 0), "instantiate decode graph");
    }
    Bucket(const Bucket&) = delete;
    ~Bucket() { if (executable) cudaGraphExecDestroy(executable); }
};
} // namespace

struct CudaQwen3GraphExecutor::Impl {
    static constexpr std::size_t workspace_bytes = 4U << 20;
    const cudaStream_t stream;
    const std::int64_t vocab;
    const std::size_t logits_bytes;
    Allocation workspace{workspace_bytes};
    Allocation tokens, scores;
    std::unique_ptr<Allocation> step;
    struct Row {
        const Bucket* bucket;
        std::size_t slot;
        Step coordinates;
    };
    std::vector<Row> plan;
    const int device;
    using Context = std::variant<cuda::BlasContext, cuda::QuantBlasContext>;
    Context context;
    std::unique_ptr<KVCacheCuda> dense;
    KVCachePagedCuda* pages;
    KVCacheGroupCuda& cache;
    // One executor owns all layer scratch. Select it once at construction;
    // replay only uses the immutable graph, never this dispatch table.
    std::variant<std::monostate, CudaQwen3Executor, CudaQwen3FastFlashExecutor,
                 CudaQwen3FlashPagedExecutor, CudaQwen3W8Executor, CudaQwen3W4Executor,
                 CudaQwen3W8PagedExecutor, CudaQwen3W4PagedExecutor> executor;
    std::vector<std::unique_ptr<Bucket>> buckets;
    const bool batched;
    cuda::batch_detail::ReplayBuffers io{};
    std::array<std::unique_ptr<Bucket>, cuda::batch_detail::max_rows + 1> row_buckets{};
    bool failed = false;

    template<class Model>
    Impl(const Qwen3Config& config, const Model& weights, cudaStream_t s,
         std::size_t slots, std::size_t capacity, std::span<const Pos> positions,
         CudaAttentionMode attention, PositionMode mode, KVCachePagedCuda* borrowed = nullptr)
        : stream(s), vocab(config.vocab_size), logits_bytes(checked_multiply(vocab, sizeof(float))),
          tokens(capacity * sizeof(TokenId)), scores(logits_bytes),
          plan(mode == PositionMode::Exact ? 1 : slots), device(current_device()),
          context(std::in_place_type<cuda::BlasContext>, s, workspace.data, workspace_bytes),
          dense(borrowed ? nullptr : std::make_unique<KVCacheCuda>(config.num_hidden_layers,
                config.num_key_value_heads, config.head_dim, slots, capacity, DType::BF16, device, s)),
          pages(borrowed), cache(pages ? static_cast<KVCacheGroupCuda&>(*pages) : *dense), buckets(capacity),
          batched(mode == PositionMode::Batched) {
        auto& blas = std::get<cuda::BlasContext>(context);
        if constexpr (std::is_same_v<Model, CudaQuantWeights>) {
            // Move out before replacing the variant's active alternative.
            auto handle = std::move(blas);
            auto& quant = context.emplace<cuda::QuantBlasContext>(std::move(handle));
            const bool w8 = weights.format() == CudaQuantWeights::Format::W8;
            if (pages) {
                if (w8) bind_paged<CudaQwen3W8PagedExecutor>(config, weights.weights(), quant, capacity);
                else bind_paged<CudaQwen3W4PagedExecutor>(config, weights.weights(), quant, capacity);
            } else if (w8) {
                bind<CudaQwen3W8Executor>(config, weights.weights(), quant, capacity, positions, mode);
            } else {
                bind<CudaQwen3W4Executor>(config, weights.weights(), quant, capacity, positions, mode);
            }
        } else if (pages) {
            bind_paged<CudaQwen3FlashPagedExecutor>(config, weights, blas, capacity);
        } else if (attention == CudaAttentionMode::FlashFast) {
            bind<CudaQwen3FastFlashExecutor>(config, weights, blas, capacity, positions, mode);
        } else {
            bind<CudaQwen3Executor>(config, weights, blas, capacity, positions, mode);
        }
    }
    static int current_device() {
        int ordinal = -1;
        check(cudaGetDevice(&ordinal), "query graph device");
        return ordinal;
    }
    std::size_t batch_capacity(std::size_t capacity) const {
        if (!batched) return 0;
        const auto rows = std::min<std::size_t>(plan.size(), cuda::batch_detail::max_rows);
        return std::min(capacity, batch_width(rows));
    }
    template<class E, class Model, class Blas, class Pool>
    E& bind_executor(const Qwen3Config& config, const Model& weights, Blas& blas,
                     std::size_t capacity, Pool& pool) {
        if constexpr (E::supports_batch) {
            if (const auto width = batch_capacity(capacity))
                return executor.emplace<E>(config, weights, pool, blas, capacity, width);
        }
        return executor.emplace<E>(config, weights, cache, blas, capacity);
    }
    template<class E>
    void capture_batches(E& bound, std::size_t capacity, const cuda::graph_detail::DecodeRecording& owner) {
        if constexpr (E::supports_batch) {
            // Bind the pool and table bases, never a request, page ID or live cursor.
            const auto limit = batch_capacity(capacity);
            for (std::size_t width = 2; width <= limit; width *= 2) {
                Recording recording(stream);
                const auto addresses = bound.record_batch(owner, width);
                recording.end();
                if (io.staged && (io.staged != addresses.staged || io.scores != addresses.scores))
                    throw std::logic_error("batch graph workspace changed during capture");
                io = addresses;
                row_buckets[width] = std::make_unique<Bucket>(recording.graph);
            }
        }
    }
    template<class E, class Model, class Blas>
    void bind(const Qwen3Config& config, const Model& weights, Blas& blas, std::size_t capacity,
              std::span<const Pos> positions, PositionMode mode) {
        auto& bound = bind_executor<E>(config, weights, blas, capacity, *dense);
        const std::array<Pos, 2> representatives{1, split_position};
        if (mode != PositionMode::Exact) {
            step = std::make_unique<Allocation>(sizeof(Step));
            positions = std::span(representatives).first(capacity > split_position ? 2 : 1);
        }
        if (positions.empty()) return;
        const Device gpu{Backend::CUDA, blas.device()};
        const std::int64_t one[]{1}, output_shape[]{1, vocab};
        const Tensor token{tokens.data, DType::I32, one, gpu};
        Tensor logits{scores.data, DType::F32, output_shape, gpu};
        check(cudaMemsetAsync(tokens.data, 0, capacity * sizeof(TokenId), stream), "zero warmup tokens");
        // Prepare the handle, kernels and single-row GEMMs before capture.
        constexpr SeqId scratch = 0;
        cache.prepare_sequence(scratch, capacity);
        const auto warm = [&](const Tensor& input) { bound.forward_tokens(scratch, 0, input, logits); };
        warm(token);
        check(cudaStreamSynchronize(stream), "warm decode");
        cache.release_sequence(scratch);
        for (const Pos pos : positions) {
            // Each scratch request gets slot 0. Capturing append() advances
            // only its disposable host cursors. No live request is touched.
            cache.prepare_sequence(scratch, capacity);
            const std::int64_t prefix_shape[]{pos};
            const Tensor prefix{tokens.data, DType::I32, prefix_shape, gpu};
            warm(prefix);
            check(cudaStreamSynchronize(stream), "warm exact decode prefix");
            if (dense->decode_slot(scratch, pos) != 0) throw std::logic_error("unexpected scratch KV slot");
            Recording recording(stream);
            if constexpr (std::is_same_v<E, CudaQwen3Executor>) {
                bound.forward_tokens(scratch, pos, token, logits);
            } else {
                const auto* dynamic = step ? static_cast<const Step*>(step->data) : nullptr;
                bound.record_decode(cuda::graph_detail::DecodeRecording(*dense, dynamic), pos, token, logits);
            }
            recording.end();
            cache.release_sequence(scratch);
            buckets[pos] = std::make_unique<Bucket>(recording.graph);
        }
        if (batched) capture_batches(bound, capacity, cuda::graph_detail::DecodeRecording(*dense));
    }
    template<class E, class Model, class Blas>
    void bind_paged(const Qwen3Config& config, const Model& weights, Blas& blas, std::size_t capacity) {
        auto& paged = bind_executor<E>(config, weights, blas, capacity, *pages);
        step = std::make_unique<Allocation>(sizeof(Step));
        const Device gpu{Backend::CUDA, device};
        const std::int64_t one[]{1}, shape[]{1, vocab};
        const Tensor token{tokens.data, DType::I32, one, gpu};
        Tensor logits{scores.data, DType::F32, shape, gpu};
        cache.prepare_sequence(0, static_cast<Pos>(capacity));
        try {
            check(cudaMemsetAsync(tokens.data, 0, sizeof(TokenId), stream), "zero paged warmup token");
            paged.forward_tokens(0, 0, token, logits);
            pages->synchronize();
            Recording recording(stream);
            paged.record_decode(cuda::graph_detail::DecodeRecording(*pages, static_cast<const Step*>(step->data)),
                                 1, token, logits);
            recording.end();
            buckets[1] = std::make_unique<Bucket>(recording.graph);
        } catch (...) {
            // Recording has ended before returning its scratch pages to the pool.
            try { cache.release_sequence(0); } catch (...) { pages->fail_decode(); }
            throw;
        }
        cache.release_sequence(0);
        if (batched) capture_batches(paged, capacity, cuda::graph_detail::DecodeRecording(*pages, nullptr));
    }
    ~Impl() {
        cudaSetDevice(device);
        cudaStreamSynchronize(stream); // drain before graph handles and captured allocations die
    }

    void ready() const {
        if (failed) throw std::logic_error("decode executor failed; recreate it");
        if (current_device() != device) throw std::invalid_argument("decode executor device is not current");
        require_idle_capture(stream);
        if (pages) pages->check_ready();
    }
    const Bucket* find(Pos pos) const noexcept {
        if (pos <= 0 || static_cast<std::uint64_t>(pos) >= buckets.size()) return nullptr;
        if (step) pos = pages || pos < split_position ? 1 : split_position;
        return buckets[pos].get();
    }
    void validate_buffers(const Tensor& input, const Tensor& output) const {
        const auto a = reinterpret_cast<std::uintptr_t>(input.data);
        const auto z = reinterpret_cast<std::uintptr_t>(output.data);
        if (!a || !z || a % alignof(TokenId) || z % alignof(float) || input.quant || output.quant ||
            input.device != Device{Backend::CUDA, device} || output.device != input.device ||
            input.dtype != DType::I32 || input.shape.size() != 1 || input.shape[0] != 1 ||
            output.dtype != DType::F32 || output.shape.size() != 2 || output.shape[0] != 1 ||
            output.shape[1] != vocab || (a <= z ? z - a < sizeof(TokenId) : a - z < logits_bytes))
            throw std::invalid_argument("invalid decode replay buffers");
    }
    void preflight_pages(const Batch& b, std::span<const Tensor> ids, std::span<Tensor> logits) const {
        const auto n = b.seq_ids.size();
        if (!n || n > plan.size() || ids.size() != n || logits.size() != n || !b.external_blocks.empty() ||
            b.scheduled_len.size() != n || b.token_positions.size() != n || b.is_prefill.size() != n ||
            b.sample_logits.size() != n) throw std::invalid_argument("invalid paged graph batch");
        std::size_t needed = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (b.is_prefill[i] > 1 || b.sample_logits[i] > 1 || b.scheduled_len[i] <= 0 ||
                (!b.is_prefill[i] && (b.scheduled_len[i] != 1 || !b.sample_logits[i] || b.token_positions[i] <= 0)))
                throw std::invalid_argument("invalid paged graph row");
            for (std::size_t j = 0; j < i; ++j)
                if (b.seq_ids[i] == b.seq_ids[j]) throw std::invalid_argument("duplicate paged sequence");
            needed += pages->check_batch_row(b.seq_ids[i], b.token_positions[i], b.scheduled_len[i],
                                             ids[i], b.sample_logits[i] ? &logits[i] : nullptr);
        }
        pages->check_batch_budget(needed);
    }
    bool match(const Batch& b, std::span<const Tensor> ids, std::span<Tensor> logits) {
        if (pages) preflight_pages(b, ids, logits);
        const auto n = b.seq_ids.size();
        if (!n || (!step && n != 1) || b.token_positions.size() != n || b.is_prefill.size() != n ||
            b.sample_logits.size() != n || b.scheduled_len.size() != n || !b.external_blocks.empty() ||
            ids.size() != n || logits.size() != n) return false;
        bool replay = !batched || n == 1 || row_buckets[batch_width(n)];
        for (std::size_t i = 0; i < n; ++i) {
            if (b.is_prefill[i] || b.sample_logits[i] != 1 || b.scheduled_len[i] != 1) replay = false;
        }
        if (!replay) {
            // Borrowed diagnostics can expose pool addresses even during a
            // mixed prefill or over-limit fallback. Check every cursor first.
            if (batched && dense) for (std::size_t i = 0; i < n; ++i) {
                if (!b.is_prefill[i] && b.token_positions[i] <= 0)
                    throw std::invalid_argument("decode requires a written prefix");
                (void)dense->check_batch_row(b.seq_ids[i], b.token_positions[i], b.scheduled_len[i],
                                             ids[i], b.sample_logits[i] ? &logits[i] : nullptr);
            }
            return false;
        }
        if (n > plan.size()) throw std::invalid_argument("too many dynamic decode rows");
        // The single owner freezes all slots until the complete batch is
        // submitted. Validate even the last row before touching the stream.
        for (std::size_t i = 0; i < n; ++i) {
            const auto pos = b.token_positions[i];
            const auto* bucket = find(pos);
            if (!bucket && !step) return false;
            if (batched && (ids[i].rank != -1 || logits[i].rank != -1 || pos <= 0))
                throw std::invalid_argument("invalid batch graph descriptor");
            const auto slot = pages ? 0 : batched ? dense->check_batch_row(b.seq_ids[i], pos, 1, ids[i], &logits[i])
                                                   : dense->decode_slot(b.seq_ids[i], pos);
            if (!step && slot != 0) return false;
            validate_buffers(ids[i], logits[i]);
            if (!bucket) return false;
            const auto out = reinterpret_cast<std::uintptr_t>(logits[i].data);
            for (std::size_t j = 0; j < i; ++j) {
                const auto prior = reinterpret_cast<std::uintptr_t>(logits[j].data);
                if (b.seq_ids[i] == b.seq_ids[j] || (out <= prior ? prior - out : out - prior) < logits_bytes)
                    throw std::invalid_argument("duplicate decode slot or overlapping logits");
            }
            for (std::size_t j = 0; j < n; ++j) {
                const auto in = reinterpret_cast<std::uintptr_t>(ids[j].data);
                if (out <= in ? in - out < logits_bytes : out - in < sizeof(TokenId))
                    throw std::invalid_argument("decode logits overlap a batch input");
            }
            plan[i] = {bucket, slot, step && dense ? dense->decode_step(slot, pos) : Step{}};
        }
        return true;
    }
    void replay_batch(const Batch& b, std::span<const Tensor> ids, std::span<Tensor> logits) {
        cuda::batch_detail::Inputs packet{};
        const auto n = ids.size();
        for (std::size_t i = 0; i < n; ++i) {
            const auto step = pages ? pages->stage_decode(b.seq_ids[i], b.token_positions[i])
                                    : plan[i].coordinates;
            packet.rows[i] = {step.position, step.slot_offset};
            packet.tokens[i] = static_cast<const TokenId*>(ids[i].data);
        }
        cuda::batch_detail::stage(packet, io.staged, static_cast<int>(n), stream);
        check(cudaGraphLaunch(row_buckets[batch_width(n)]->executable, stream), "launch batch decode graph");
        for (std::size_t i = 0; i < n; ++i)
            check(cudaMemcpyAsync(logits[i].data, io.scores + i * vocab, logits_bytes, cudaMemcpyDeviceToDevice,
                                  stream), "scatter batch graph logits");
        for (std::size_t i = 0; i < n; ++i) {
            if (pages) pages->commit_decode(b.seq_ids[i], b.token_positions[i]);
            else dense->commit_replayed_decode(b.seq_ids[i], b.token_positions[i], plan[i].slot);
        }
    }
};

CudaQwen3GraphExecutor::CudaQwen3GraphExecutor(const Qwen3Config& config, const DeviceModelWeights& weights,
    cudaStream_t stream, std::size_t slots, std::size_t capacity, std::span<const Pos> positions,
    CudaAttentionMode attention, PositionMode mode) {
    if (mode != PositionMode::Exact && mode != PositionMode::Dynamic && mode != PositionMode::Batched)
        throw std::invalid_argument("unknown graph position mode");
    if (mode != PositionMode::Exact && (attention != CudaAttentionMode::FlashFast ||
        !positions.empty() || capacity < 2))
        throw std::invalid_argument("dynamic positions require FlashFast, decode capacity and no exact buckets");
    if (attention != CudaAttentionMode::Naive && attention != CudaAttentionMode::FlashFast)
        throw std::invalid_argument("unsupported decode graph attention");
    if (!stream || stream == cudaStreamLegacy || !slots || !capacity || capacity > Qwen3Config::context_limit ||
        config.vocab_size <= 0 || config.num_hidden_layers <= 0 || config.num_key_value_heads <= 0 || config.head_dim <= 0)
        throw std::invalid_argument("invalid decode graph configuration");
    require_idle_capture(stream);
    std::array<bool, Qwen3Config::context_limit> seen{};
    for (const Pos pos : positions) {
        if (pos <= 0 || static_cast<std::uint64_t>(pos) >= capacity || seen[pos])
            throw std::invalid_argument("duplicate or out-of-range decode graph position");
        seen[pos] = true;
    }
    impl_ = std::make_unique<Impl>(config, weights, stream, slots, capacity, positions, attention, mode);
}
namespace {
void validate_paged(const Qwen3Config& config, const KVCachePagedCuda& cache) {
    if (!cache.stream() || cache.stream() == cudaStreamLegacy || config.vocab_size <= 0 ||
        config.num_hidden_layers <= 0 || config.num_key_value_heads <= 0 || config.head_dim <= 0)
        throw std::invalid_argument("invalid paged graph configuration");
    require_idle_capture(cache.stream());
}
void validate_quantized(const CudaQuantWeights& weights, CudaQwen3GraphExecutor::PositionMode mode) {
    using Mode = CudaQwen3GraphExecutor::PositionMode;
    if (mode != Mode::Dynamic && mode != Mode::Batched)
        throw std::invalid_argument("quantized decode requires dynamic or batched graphs");
    if (weights.format() != CudaQuantWeights::Format::W8 && weights.format() != CudaQuantWeights::Format::W4LS3)
        throw std::invalid_argument("quantized graph requires W8 or calibrated W4-LS3");
}
} // namespace

CudaQwen3GraphExecutor::CudaQwen3GraphExecutor(const Qwen3Config& config, const DeviceModelWeights& weights,
                                               KVCachePagedCuda& cache)
    : CudaQwen3GraphExecutor(config, weights, cache, PositionMode::Dynamic) {}
CudaQwen3GraphExecutor::CudaQwen3GraphExecutor(const Qwen3Config& config, const DeviceModelWeights& weights,
                                               KVCachePagedCuda& cache, PositionMode mode) {
    if (mode != PositionMode::Dynamic && mode != PositionMode::Batched)
        throw std::invalid_argument("paged decode requires dynamic or batched graphs");
    validate_paged(config, cache);
    impl_ = std::make_unique<Impl>(config, weights, cache.stream(), cache.replay_slots(), cache.max_tokens(),
                                  std::span<const Pos>{}, CudaAttentionMode::FlashPaged, mode, &cache);
}
CudaQwen3GraphExecutor::CudaQwen3GraphExecutor(const Qwen3Config& config, const CudaQuantWeights& weights,
                                               KVCachePagedCuda& cache)
    : CudaQwen3GraphExecutor(config, weights, cache, PositionMode::Dynamic) {}
CudaQwen3GraphExecutor::CudaQwen3GraphExecutor(const Qwen3Config& config, const CudaQuantWeights& weights,
                                               KVCachePagedCuda& cache, PositionMode mode) {
    validate_quantized(weights, mode);
    if (weights.device() != cache.device()) throw std::invalid_argument("quantized weights and paged KV device differ");
    validate_paged(config, cache);
    impl_ = std::make_unique<Impl>(config, weights, cache.stream(), cache.replay_slots(), cache.max_tokens(),
                                  std::span<const Pos>{}, CudaAttentionMode::FlashPaged, mode, &cache);
}
CudaQwen3GraphExecutor::CudaQwen3GraphExecutor(const Qwen3Config& config, const CudaQuantWeights& weights,
                                               cudaStream_t stream, std::size_t slots, std::size_t capacity)
    : CudaQwen3GraphExecutor(config, weights, stream, slots, capacity, PositionMode::Dynamic) {}
CudaQwen3GraphExecutor::CudaQwen3GraphExecutor(const Qwen3Config& config, const CudaQuantWeights& weights,
                                               cudaStream_t stream, std::size_t slots, std::size_t capacity,
                                               PositionMode mode) {
    if (!stream || stream == cudaStreamLegacy || !slots || capacity < 2 || capacity > Qwen3Config::context_limit ||
        config.vocab_size <= 0 || config.num_hidden_layers <= 0 || config.num_key_value_heads <= 0 ||
        config.head_dim <= 0 || weights.device() != Impl::current_device())
        throw std::invalid_argument("invalid quantized graph configuration");
    validate_quantized(weights, mode);
    require_idle_capture(stream);
    impl_ = std::make_unique<Impl>(config, weights, stream, slots, capacity, std::span<const Pos>{},
                                  CudaAttentionMode::FlashFast, mode);
}
CudaQwen3GraphExecutor::~CudaQwen3GraphExecutor() = default;
void CudaQwen3GraphExecutor::prepare_sequence(SeqId id, Pos capacity) {
    impl_->ready();
    impl_->cache.prepare_sequence(id, capacity);
}
void CudaQwen3GraphExecutor::release_sequence(SeqId id) {
    synchronize();
    impl_->cache.release_sequence(id);
}
std::size_t CudaQwen3GraphExecutor::captured_nodes(Pos position) const noexcept {
    const auto* bucket = impl_->find(position);
    return bucket ? bucket->nodes : 0;
}
std::size_t CudaQwen3GraphExecutor::graph_count() const noexcept {
    const auto present = [](const auto& b) { return bool(b); };
    return std::count_if(impl_->buckets.begin(), impl_->buckets.end(), present) +
           std::count_if(impl_->row_buckets.begin(), impl_->row_buckets.end(), present);
}
cuda::ContiguousKVView CudaQwen3GraphExecutor::decode_prefix(std::size_t layer, SeqId id, Pos length) const {
    impl_->ready();
    if (!impl_->batched || !impl_->dense) throw std::logic_error("not a contiguous batch graph");
    return impl_->dense->device_prefix()->view(layer, id, length);
}
void CudaQwen3GraphExecutor::synchronize() {
    impl_->ready();
    const auto status = cudaStreamSynchronize(impl_->stream);
    if (status != cudaSuccess) {
        impl_->failed = true;
        if (impl_->pages) impl_->pages->fail_decode();
    }
    check(status, "confirm decode stream");
}

CudaQwen3GraphExecutor::Path CudaQwen3GraphExecutor::forward_batch(
    const Batch& batch, std::span<const Tensor> ids, std::span<Tensor> logits) {
    auto& state = *impl_;
    state.ready();
    const bool replay = state.match(batch, ids, logits);
    try {
        if (!replay) {
            std::visit([&](auto& bound) {
                if constexpr (std::is_same_v<std::decay_t<decltype(bound)>, std::monostate>)
                    throw std::logic_error("missing graph fallback");
                else bound.forward_batch(batch, ids, logits);
            }, state.executor);
            return Path::Eager;
        }
        if (state.batched && ids.size() > 1) {
            state.replay_batch(batch, ids, logits);
            return Path::Replay;
        }
        // Serial stream order protects the shared input, metadata, logits
        // and layer workspace, including across back-to-back submissions.
        for (std::size_t i = 0; i < ids.size(); ++i) {
            auto& row = state.plan[i];
            if (state.pages) row.coordinates = state.pages->stage_decode(batch.seq_ids[i], batch.token_positions[i]);
            if (state.step) {
                stage_decode<<<1, 1, 0, state.stream>>>(static_cast<const TokenId*>(ids[i].data),
                    static_cast<TokenId*>(state.tokens.data), row.coordinates, static_cast<Step*>(state.step->data));
                check(cudaGetLastError(), "stage dynamic decode row");
            } else {
                check(cudaMemcpyAsync(state.tokens.data, ids[i].data, sizeof(TokenId), cudaMemcpyDeviceToDevice,
                                      state.stream), "stage graph token");
            }
            check(cudaGraphLaunch(row.bucket->executable, state.stream), "launch decode graph");
            if (state.pages) state.pages->commit_decode(batch.seq_ids[i], batch.token_positions[i]);
            else state.dense->commit_replayed_decode(batch.seq_ids[i], batch.token_positions[i], row.slot);
            check(cudaMemcpyAsync(logits[i].data, state.scores.data, state.logits_bytes, cudaMemcpyDeviceToDevice,
                                  state.stream), "copy graph logits");
        }
        return Path::Replay;
    } catch (...) {
        state.failed = true; // never submit the eager alternative after a partial submission
        if (state.pages) state.pages->fail_decode();
        throw;
    }
}
} // namespace leaf
