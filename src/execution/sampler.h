#pragma once

#include "tensor.h"

namespace leaf::cpu {
// Greedy sample each contiguous FP32 logits row. NaN is treated as -infinity;
// equal maxima select the lowest token ID.
void greedy(const Tensor& logits, Tensor& token_ids);
}
