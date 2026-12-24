#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace nuiro::dict {
// On-disk tables are little-endian. Node 0 is the root. Children occupy
// contiguous ranges sorted by syllable ID, words by descending frequency.
constexpr std::array<char, 8> magic{'N', 'U', 'I', 'R', 'O', 'D', '0', '2'};
struct Header {
    std::array<char, 8> signature = magic;
    uint32_t syllables = 0;
    uint32_t nodes = 0;
    uint32_t words = 0;
    uint32_t bytes = 0;
    uint64_t frequency = 0;
    uint64_t characterFrequency = 0;
    uint32_t weightedCharacters = 0;
    uint32_t englishBytes = 0;
};
using Syllable = std::array<char, 8>;

struct Node {
    uint32_t children = 0;
    uint32_t words = 0;
    uint16_t childCount = 0;
    uint16_t wordCount = 0;
    uint16_t syllable = 0;
    uint16_t reserved = 0;
};
struct Word {
    uint32_t offset;
    uint32_t frequency;
};
static_assert(sizeof(Header) == 48 && sizeof(Node) == 16 && sizeof(Word) == 8);
} // namespace nuiro::dict
