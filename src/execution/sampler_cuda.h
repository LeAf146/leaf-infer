#pragma once

#include "sampler.h"
#include <cuda_runtime_api.h>

namespace leaf::cuda {
// Enqueues device greedy sampling: FP32 [batch,vocab] -> I32 [batch].
// NaNs are treated as -infinity; equal maxima select the lowest token ID.
void greedy(const Tensor& logits, Tensor& token_ids, cudaStream_t stream);
}
