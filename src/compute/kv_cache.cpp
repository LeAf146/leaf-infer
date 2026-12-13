#include "kv_cache.h"

#include <stdexcept>

namespace leaf {
void KVCache::retain_blocks(std::span<const BlockId>) {
    throw std::logic_error("this KVCache implementation does not support shared blocks");
}
void KVCache::release_blocks(std::span<const BlockId>) {
    throw std::logic_error("this KVCache implementation does not support shared blocks");
}
} // namespace leaf
