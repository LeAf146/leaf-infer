#pragma once

#include "tensor.h"

namespace leaf::cpu {

// Computes output[M,N] = input[M,K] * weight[N,K]^T. All tensors
// are contiguous, nonempty, unquantized CPU FP32. Output must not
// overlap either input. The reference accumulates in double precision.
void matmul(const Tensor& input, const Tensor& weight, Tensor& output);

// Normalizes the last dimension with a shared 1D weight; exact in-place
// input/output is supported. CPU FP32 only, FP64 statistics as reference.
void rms_norm(const Tensor& input, const Tensor& weight, float epsilon, Tensor& output);

// Computes SiLU(gate) * up elementwise. CPU FP32; output may exactly
// alias either input. Inputs must have identical contiguous shapes.
void swiglu(const Tensor& gate, const Tensor& up, Tensor& output);

// Applies split-half Qwen3 RoPE to [..., heads, head_dim], rotating each
// first/second-half pair. position is the first token's absolute position;
// subsequent rows along the leading token axis increment it by one.
void rope(const Tensor& input, Pos position, float theta, Tensor& output);

// CPU FP32 reference: q [q_len,q_heads,dim], k/v [kv_len,kv_heads,dim].
// GQA maps each query-head group to one KV head. Causal queries align to
// the contiguous tail of KV; output may not overlap any input.
void attention_naive(const Tensor& q, const Tensor& k, const Tensor& v,
                     float scale, bool causal, Tensor& output);

// Elementwise residual add over identical contiguous shapes. Exact in-place
// aliases are supported; partial overlap is rejected.
void add(const Tensor& a, const Tensor& b, Tensor& output);

} // namespace leaf::cpu
