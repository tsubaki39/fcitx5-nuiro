#include "lattice.h"
#include "text.h"
#include <algorithm>

namespace nuiro::search {
size_t Arc::intern(const Model &model, std::string_view text, float count, float penalty) {
    auto [it, fresh] = index.try_emplace(text, glyphs.size());
    if (fresh) {
        glyphs.push_back({text, model.token(text), count, penalty, {}});
    } else {
        auto &glyph = glyphs[it->second];
        glyph.logCount = std::max(glyph.logCount, count);
        glyph.penalty = std::min(glyph.penalty, penalty);
    }
    return it->second;
}

Lattice::Lattice(const Lexicon &dict, const Model &model, const Spelling &graph,
                 const SearchOptions &options)
    : logMass(std::log(dict.frequencies().total)),
      logCharacterMass(std::log(dict.frequencies().characters)),
      logCharacterMean(std::log(dict.frequencies().characterMean)), arcs_(graph.arcs.size()) {
    std::vector<size_t> depth(arcs_.size());
    for (size_t i = 0; i < end(); ++i) {
        for (auto &edge : graph.arcs[i]) {
            depth[edge.end] = std::max(depth[edge.end], depth[i] + 1);
            arcs_[i].push_back({edge.end, edge.cost, edge.partial, {}, {}});
        }
    }
    depth_ = depth.back();

    // Each dictionary word attaches to its first character. Later labels
    // constrain both its spelling and its character at each successive step.
    auto add = [&](std::span<const Segment> path, const Match &entry) {
        const auto &first = path.front();
        auto &start = arcs_[first.start][first.slot];
        float frequency = std::log1p(float(entry.frequency));
        if (first.start == 0) {
            float cost = entry.penalty;
            for (auto &edge : path)
                cost += edge.cost;
            auto &list = path.size() == 1 ? singles : words;
            list.push_back({entry.text, path.back().end, frequency + float(path.size()) - cost});
        }
        if (path.size() == 1) {
            if (entry.frequency && model.token(entry.text) >= 0)
                start.intern(model, entry.text, frequency, entry.penalty);
            return;
        }
        if (charCount(entry.text) != path.size()) return;
        // An exact dictionary lookup and a word inside a longer sentence
        // have different sample spaces. Smooth isolated terms by adding
        // one average entry, including names with no supplied frequency.
        bool whole = first.start == 0 && path.back().end == end();
        float prior = whole ? std::log(entry.frequency + dict.frequencies().mean) - logCharacterMass
                            : frequency - logMass;
        Term term{labels_.size(), path.size(), prior - entry.penalty, entry.domain};
        auto text = entry.text;
        for (auto &edge : path) {
            auto &arc = arcs_[edge.start][edge.slot];
            auto token = arc.intern(model, popChar(text), -INFINITY, entry.penalty);
            labels_.push_back({arc.end, token});
        }
        auto &glyph = start.glyphs[labels_[term.begin].index];
        glyph.terms.push_back(term);
        glyph.bestStart = std::max(glyph.bestStart, term.logPrior / term.length);
    };
    for (size_t i = 0; i < end(); ++i) {
        if (options.stop.stop_requested()) return;
        if (!arcs_[i].empty()) dict.lookup(graph, i, options.domain, add);
    }
}

// Reuse the already-computed root distribution to rerank non-sentence
// word and single-character candidates by preceding context.
void Lattice::rerank(const Model &model, int root) {
    float uniform = std::log(float(model.vocabularySize()));
    for (auto *list : {&words, &singles}) {
        for (auto &prefix : *list) {
            auto text = prefix.text;
            int token = model.token(popChar(text));
            if (token < 0) continue;
            float lift = model.logProbability(root, token) + uniform;
            prefix.score += 0.3f * std::clamp(lift, -4.f, 4.f);
        }
    }
}
} // namespace nuiro::search
