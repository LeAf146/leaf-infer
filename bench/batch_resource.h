#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>

// These wrappers observe the project's direct cudaMalloc/cudaFree calls only.
// Device-wide memory snapshots also include CUDA, cuBLAS and other processes.
namespace resource {
struct Tracker {
    struct Entry { void* ptr{}; std::size_t bytes{}; };
    std::array<Entry, 64> live{};
    std::size_t used{}, peak{}, allocations{}, frees{};
    bool invalid{};

    void add(void* ptr, std::size_t bytes) noexcept {
        for (auto& e : live) {
            if (e.ptr) continue;
            e = {ptr, bytes};
            ++allocations;
            used += bytes;
            peak = std::max(peak, used);
            return;
        }
        invalid = true;
    }
    void remove(void* ptr) noexcept {
        if (!ptr) return;
        for (auto& e : live) {
            if (e.ptr != ptr) continue;
            used -= e.bytes;
            e = {};
            ++frees;
            return;
        }
        invalid = true;
    }
};
inline Tracker memory;

inline std::size_t device_used() {
    std::size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess || free > total)
        throw std::runtime_error("cannot sample CUDA memory");
    return total - free;
}
} // namespace resource

extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaFree(void* ptr) {
    const auto rc = __real_cudaFree(ptr);
    if (rc == cudaSuccess) resource::memory.remove(ptr);
    return rc;
}
