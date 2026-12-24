#pragma once

#include "latin.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace nuiro {
inline constexpr size_t maxInput = 192;

enum class Layout { Full, Ziranma, Xiaohe };

struct SpellingOptions {
    bool abbreviate = true;
    bool completion = true;
    bool typo = true;
    bool retroflex = false;
    bool nasal = false;
    bool nl = false;
    bool fh = false;
    Layout layout = Layout::Full;
    bool english = true;
    bool operator==(const SpellingOptions &) const = default;
};

struct Reading {
    uint16_t id;
    float penalty;
};

struct Segment {
    size_t start, end, slot;
    std::span<const Reading> readings;
    bool partial;
    float cost;
};

// Readings are borrowed from the lexicon. Each position is a byte offset
// in the input. An explicit apostrophe belongs to the preceding edge.
struct Spelling {
    std::vector<std::vector<Segment>> arcs;
    std::vector<Segment> best;
    bool empty() const { return best.empty(); }
};

struct Match {
    std::string_view text;
    uint32_t frequency;
    float penalty;
    bool domain;
};

using OnMatch = std::function<void(std::span<const Segment>, const Match &)>;

struct Frequencies {
    float total;
    float characters;
    float mean;
    float characterMean;
};

class Lexicon {
  public:
    Lexicon(const std::string &base, const std::string &extra, SpellingOptions options);
    ~Lexicon();
    Frequencies frequencies() const;
    std::optional<Literal> literal(std::string_view raw) const;
    Spelling split(std::string_view raw, float tolerance = 0) const;
    void lookup(const Spelling &graph, size_t start, bool useDomain, const OnMatch &emit) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace nuiro
