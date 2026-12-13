#include "qwen3_executor_cuda.h"

#include <cuda_runtime_api.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
// Linker wrappers are local to this test. Exclude model, KV and cuBLAS setup.
struct Allocations {
    std::size_t count = 0, bytes = 0, frees = 0;
    void* first = nullptr;
    bool freed_first = false;
};
thread_local Allocations* active = nullptr;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class F>
std::size_t measure(F run) {
    Allocations stats;
    active = &stats;
    try { run(); }
    catch (...) { active = nullptr; throw; }
    active = nullptr;
    if (stats.count != 1 || stats.frees != 1 || !stats.freed_first)
        throw std::runtime_error("expected one workspace allocation and matching release");
    return stats.bytes;
}
} // namespace

extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p, std::size_t bytes) {
    const auto result = __real_cudaMalloc(p, bytes);
    if (active && result == cudaSuccess) {
        if (!active->count) active->first = *p;
        ++active->count;
        active->bytes += bytes;
    }
    return result;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    const bool first = active && p == active->first;
    const auto result = __real_cudaFree(p);
    if (active && result == cudaSuccess) {
        ++active->frees;
        active->freed_first |= first;
    }
    return result;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        using namespace leaf;
        check(cudaSetDevice(0));
        const std::filesystem::path path(argv[1]);
        const auto config = load_qwen3_config(path);
        const MappedModelWeights host(path / "model.safetensors", config);
        const CudaModelWeights model(host.weights(), 0, cudaStreamPerThread);
        cuda::BlasContext blas(cudaStreamPerThread);
        auto cfg = config;
        auto weights = model.weights(); // mutable descriptors, not a second device copy
        const auto run = [&](std::size_t capacity) {
            KVCacheCuda kv(weights.layers.size(), cfg.num_key_value_heads, cfg.head_dim,
                           1, capacity, DType::BF16, 0, blas.stream());
            return measure([&] { CudaQwen3Executor executor(cfg, weights, kv, blas, capacity); });
        };
        const auto full = run(Qwen3Config::context_limit);
        const auto partial = run(129);
        if (!partial || partial >= full || full > (73U << 20))
            throw std::runtime_error("unexpected Qwen3-0.6B workspace budget");

        KVCacheCuda kv(weights.layers.size(), cfg.num_key_value_heads, cfg.head_dim,
                       1, 129, DType::BF16, 0, blas.stream());
        const auto standalone = measure([&] {
            CudaQwen3Layer layer(cfg, weights.layers.front(), 0, kv, blas, 129);
        });
        if (!standalone || standalone >= partial) throw std::runtime_error("standalone layer ownership");

        // A late descriptor error must not leak storage or free it per bound layer.
        weights.layers.back().down_proj.shape.clear();
        measure([&] {
            try { CudaQwen3BorrowedFlashExecutor invalid(cfg, weights, kv, blas, 129); }
            catch (const std::invalid_argument&) { return; }
            throw std::runtime_error("invalid final layer accepted");
        });
        cfg.num_hidden_layers = 1;
        weights.layers.resize(1);
        if (run(Qwen3Config::context_limit) != full || run(129) != partial)
            throw std::runtime_error("workspace grew with transformer depth");
        std::cout << "shared workspace bytes: full=" << full << " partial=" << partial << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
