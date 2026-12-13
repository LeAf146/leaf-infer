#pragma once

#include "ops_cuda.h"

namespace leaf::cuda {

// A private handle prevents cuBLAS from rounding partial reductions to BF16
// on quantized prefill, without changing the ordinary floating-point handle.
class QuantBlasContext {
public:
    explicit QuantBlasContext(cudaStream_t stream = nullptr);
    // Take ownership of the graph executor's handle with its pinned workspace.
    explicit QuantBlasContext(BlasContext&& context);
    [[nodiscard]] cudaStream_t stream() const noexcept { return blas_.stream(); }
    [[nodiscard]] int device() const noexcept { return blas_.device(); }
    // The tied BF16 embedding projects the last hidden row to FP32 logits.
    void project_logits(const Tensor& input, const Tensor& table, Tensor& output) {
        matmul(blas_, input, table, output);
    }

private:
    BlasContext blas_;
    friend void matmul_w8(QuantBlasContext&, const Tensor&, const Tensor&, Tensor&, Tensor*);
    friend void matmul_w4(QuantBlasContext&, const Tensor&, const Tensor&, Tensor&, Tensor*);
};

// [M,K] BF16 times a validated symmetric W8 [N,K] projection, returning
// [M,N] BF16 or FP32. Each row has ceil(K/128) positive FP32 scales.
// M=1 reads codes directly, accumulating dequantized products in FP32.
// M>1 requires disjoint BF16 scratch [N,K] for one dequantized matrix;
// cuBLAS consumes the rounded weights. All storage must remain valid on the
// context stream until completion. No per-call allocation or synchronization.
void matmul_w8(QuantBlasContext& context, const Tensor& input, const Tensor& weight,
               Tensor& output, Tensor* scratch = nullptr);

// Same logical shape, outputs and scratch contract. W4 v1 stores each row
// as ceil(K/2) bytes (even column in the low nibble), K32 FP32 scales.
void matmul_w4(QuantBlasContext& context, const Tensor& input, const Tensor& weight,
               Tensor& output, Tensor* scratch = nullptr);

} // namespace leaf::cuda
