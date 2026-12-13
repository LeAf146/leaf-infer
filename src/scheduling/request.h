#pragma once

#include "tensor.h"

#include <vector>

namespace leaf {

// L4 logical work item. Prompt is already tokenized by L1; generation budget
// is a request contract, not silently truncated by scheduling.
struct Request {
    SeqId id;
    std::vector<TokenId> prompt_tokens;
    Pos max_new_tokens;
};

} // namespace leaf
