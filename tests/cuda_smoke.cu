#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        const cudaError_t status = (call);                                                         \
        if (status != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));                  \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define CUBLAS_CHECK(call)                                                                         \
    do {                                                                                           \
        const cublasStatus_t status = (call);                                                      \
        if (status != CUBLAS_STATUS_SUCCESS) {                                                     \
            std::fprintf(stderr, "cuBLAS error: %d\n", static_cast<int>(status));                  \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::fprintf(stderr, "No CUDA GPU found\n");
        return 1;
    }

    cudaDeviceProp device { };
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    std::printf("GPU: %s, compute capability %d.%d\n", device.name, device.major, device.minor);

    // Column-major A=[[1,2],[3,4]], B=[[5,6],[7,8]].
    const __nv_bfloat16 host_a[]
        = { __float2bfloat16(1), __float2bfloat16(3), __float2bfloat16(2), __float2bfloat16(4) };
    const __nv_bfloat16 host_b[]
        = { __float2bfloat16(5), __float2bfloat16(7), __float2bfloat16(6), __float2bfloat16(8) };
    float host_c[4] { };

    __nv_bfloat16* device_a = nullptr;
    __nv_bfloat16* device_b = nullptr;
    float* device_c = nullptr;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_a), sizeof(host_a)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_b), sizeof(host_b)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_c), sizeof(host_c)));
    CUDA_CHECK(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));

    cublasHandle_t handle { };
    CUBLAS_CHECK(cublasCreate(&handle));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &alpha, device_a,
        CUDA_R_16BF, 2, device_b, CUDA_R_16BF, 2, &beta, device_c, CUDA_R_32F, 2,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host_c, device_c, sizeof(host_c), cudaMemcpyDeviceToHost));

    const float expected[] = { 19.0f, 43.0f, 22.0f, 50.0f };
    for (int i = 0; i < 4; ++i) {
        if (host_c[i] != expected[i]) {
            std::fprintf(stderr, "C[%d]=%g, expected %g\n", i, host_c[i], expected[i]);
            return 1;
        }
    }

    std::puts("PASS: BF16 cuBLAS GEMM");
    cublasDestroy(handle);
    cudaFree(device_a);
    cudaFree(device_b);
    cudaFree(device_c);
    return 0;
}
