#pragma once

#include "decoder.h"
#include <cmath>
#include <unordered_map>

namespace nuiro::search {

// A label identifies one character on a particular syllable edge. Multiple
// syllable boundaries may leave the same position in the input buffer.
struct Label {
    size_t end;
    size_t index;
    bool operator==(const Label &) const = default;
};

struct Term {
    size_t begin;
    size_t length;
    float logPrior;
    bool domain;
};

struct Glyph {
    std::string_view text;
    int token;
    float logCount;
    float penalty;
    std::vector<Term> terms;
    float bestStart = -INFINITY;
};

struct Arc {
    size_t end;
    float cost;
    bool partial;
    std::vector<Glyph> glyphs;
    std::unordered_map<std::string_view, size_t> index;

    size_t intern(const Model &model, std::string_view text, float count, float penalty);
};

struct Prefix {
    std::string_view text;
    size_t end;
    float score;
};

class Lattice {
  public:
    Lattice(const Lexicon &dict, const Model &model, const Spelling &graph,
            const SearchOptions &options);
    void rerank(const Model &model, int root);
    const std::vector<Arc> &operator[](size_t offset) const { return arcs_[offset]; }
    size_t end() const { return arcs_.size() - 1; }
    size_t depth() const { return depth_; }
    Label label(const Term &term, size_t step) const { return labels_[term.begin + step]; }

    std::vector<Prefix> words, singles;
    const float logMass;
    const float logCharacterMass;
    const float logCharacterMean;

  private:
    size_t depth_ = 0;
    std::vector<std::vector<Arc>> arcs_;
    std::vector<Label> labels_;
};
} // namespace nuiro::search
