#include "bpe.h"

#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
using leaf::Bpe;
using leaf::BpeMerge;
using leaf::TokenId;

// Deliberately independent of the queue, linked indices, and hash keys.
std::vector<TokenId> slow(const Bpe::ByteIds& ids, std::span<const BpeMerge> rules, std::string_view input) {
    std::vector<TokenId> result;
    for (unsigned char byte : input) result.push_back(ids[byte]);
    while (true) {
        bool changed = false;
        for (const auto& rule : rules) {
            for (std::size_t i = 0; i + 1 < result.size(); ++i) {
                if (result[i] != rule.left || result[i + 1] != rule.right) continue;
                result[i] = rule.merged;
                result.erase(result.begin() + i + 1);
                changed = true;
                break;
            }
            if (changed) break;
        }
        if (!changed) return result;
    }
}

bool rejects(Bpe::ByteIds ids, std::span<const BpeMerge> merges) {
    try { (void)Bpe(ids, merges); }
    catch (const std::invalid_argument&) { return true; }
    return false;
}
} // namespace

int main() {
    Bpe::ByteIds ids;
    std::iota(ids.begin(), ids.end(), 1000);
    const auto a = ids['a'], b = ids['b'], c = ids['c'];
    constexpr TokenId aa = 1, ab = 2, bc = 3, abc = 4, aaa = 5, ca = 6, cab = 7;
    const BpeMerge rules[]{{aa, a, aaa}, {b, c, bc}, {a, aa, aaa}, {a, b, ab},
                           {c, a, ca}, {a, a, aa}, {a, bc, abc}, {ca, b, cab}, {c, ab, cab}};
    const Bpe bpe(ids, rules);
    if (!bpe.encode("").empty() || bpe.encode("\xff") != std::vector<TokenId>{ids[255]} ||
        bpe.encode("abc") != std::vector<TokenId>{abc} || bpe.encode("aaa") != std::vector<TokenId>{aaa} ||
        bpe.encode(std::string_view("a\0b", 3)) != std::vector<TokenId>{a, ids[0], b}) return 1;
    const BpeMerge ties[]{{a, a, aa}, {aa, a, aaa}};
    if (Bpe(ids, ties).encode("aaa") != std::vector<TokenId>{aaa}) return 1;
    const BpeMerge duplicate[]{{a, b, ab}, {a, b, bc}};
    const BpeMerge invalid[]{{a, b, a}};
    auto bad_ids = ids;
    bad_ids[255] = bad_ids[0];
    if (!rejects(ids, duplicate) || !rejects(ids, invalid) || !rejects(bad_ids, {})) return 1;

    std::size_t cases = 1;
    for (std::size_t length = 1; length <= 9; ++length) {
        cases *= 3;
        for (std::size_t n = 0; n < cases; ++n) {
            std::string text(length, 'a');
            auto digits = n;
            for (auto& ch : text) {
                ch = static_cast<char>('a' + digits % 3);
                digits /= 3;
            }
            if (bpe.encode(text) != slow(ids, rules, text)) {
                std::cerr << "BPE mismatch: " << text << '\n';
                return 1;
            }
        }
    }
    const BpeMerge repeats[]{{a, a, aa}};
    const auto result = Bpe(ids, repeats).encode(std::string(65537, 'a'));
    if (result.size() != 32769 || result.front() != aa || result.back() != a) return 1;
}
