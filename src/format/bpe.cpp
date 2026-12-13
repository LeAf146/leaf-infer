#include "bpe.h"

#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace leaf {
namespace {
constexpr auto none = std::numeric_limits<std::size_t>::max();

constexpr std::uint64_t key(TokenId left, TokenId right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
        static_cast<std::uint32_t>(right);
}

struct Node {
    TokenId id;
    std::size_t prev, next;
};

struct Candidate {
    std::size_t rank, left, right;
    TokenId left_id, right_id, merged;

    bool operator>(const Candidate& other) const {
        return std::tie(rank, left) > std::tie(other.rank, other.left);
    }
};
} // namespace

Bpe::Bpe(ByteIds byte_ids, std::span<const BpeMerge> merges) : byte_ids_(byte_ids) {
    std::unordered_set<TokenId> seen_bytes;
    for (const auto id : byte_ids_) {
        if (id < 0 || !seen_bytes.insert(id).second) {
            throw std::invalid_argument("BPE byte IDs must be distinct and nonnegative");
        }
    }
    rules_.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto [left, right, merged] = merges[rank];
        if (left < 0 || right < 0 || merged < 0 || merged == left || merged == right) {
            throw std::invalid_argument("invalid BPE merge IDs");
        }
        if (!rules_.try_emplace(key(left, right), Rule{rank, merged}).second) {
            throw std::invalid_argument("duplicate BPE merge pair");
        }
    }
}

std::vector<TokenId> Bpe::encode(std::string_view bytes) const {
    if (bytes.empty()) return {};
    if (bytes.size() == 1) return {byte_ids_[static_cast<unsigned char>(bytes.front())]};

    std::vector<Node> nodes;
    nodes.reserve(bytes.size());
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const auto id = byte_ids_[static_cast<unsigned char>(bytes[i])];
        nodes.push_back({id, i > 0 ? i - 1 : none, i + 1 < bytes.size() ? i + 1 : none});
    }
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    const auto enqueue = [&](std::size_t left) {
        if (left == none) return;
        const auto right = nodes[left].next;
        if (right == none) return;
        const auto a = nodes[left].id, b = nodes[right].id;
        if (const auto it = rules_.find(key(a, b)); it != rules_.end()) {
            queue.push({it->second.rank, left, right, a, b, it->second.merged});
        }
    };
    for (std::size_t i = 0; i + 1 < bytes.size(); ++i) enqueue(i);

    std::size_t remaining = bytes.size();
    while (!queue.empty()) {
        const auto candidate = queue.top();
        queue.pop();
        auto& left = nodes[candidate.left];
        auto& right = nodes[candidate.right];
        if (left.next != candidate.right || left.id != candidate.left_id || right.id != candidate.right_id) continue;
        left.id = candidate.merged;
        left.next = right.next;
        if (left.next != none) nodes[left.next].prev = candidate.left;
        right.prev = right.next = none;
        --remaining;
        enqueue(left.prev);
        enqueue(candidate.left);
    }
    std::vector<TokenId> result;
    result.reserve(remaining);
    for (std::size_t i = 0; i != none; i = nodes[i].next) result.push_back(nodes[i].id);
    return result;
}

} // namespace leaf
