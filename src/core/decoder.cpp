#include "decoder.h"
#include "lattice.h"
#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace nuiro {
namespace {
using namespace search;

constexpr float priorWeight = 1.f / 6;
constexpr float beamMargin = 3.5f;
constexpr int completionBeam = 4;

// Combine a neural route and a word-unigram route in log space. Both
// routes retain a share of the score even when one dominates the mixture.
float combine(float neural, float word, float weight = priorWeight) {
    // A missing prior forbids the transition (e.g. a character found only
    // inside a word). An unknown model token can still use the prior.
    if (word == -INFINITY || neural == -INFINITY) return word;
    float sum = std::max(neural, word) + std::log1p(std::exp(-std::abs(neural - word)));
    return (1 - 2 * weight) * sum + weight * (neural + word);
}

struct Frame {
    size_t offset = 0;
    bool partial = false;
    float spelling = 0;
    float neural = 0;
    size_t unknown = 0;
    float character = 0;
    float score = 0;
};

struct OpenTerm {
    const Term *term;
    size_t start;
};

struct Beam {
    std::string text;
    std::vector<Frame> trace;
    std::vector<OpenTerm> open;
    int state;
};

struct Extension {
    const Beam *parent;
    const Glyph *glyph;
    Label label;
    Frame frame;
    float rank;
};

struct Sentence {
    std::string text;
    std::vector<Frame> trace;
    float score;
    int state;
    int lastToken;
};

class BeamSearch {
  public:
    BeamSearch(Lattice &lattice, Model &model, const SearchOptions &options)
        : lattice_(lattice), model_(model), options_(options) {}

    std::vector<Sentence> run(std::string_view context) {
        auto depth = lattice_.depth();
        if (!depth) return {};
        auto width = std::min<size_t>(options_.beam, model_.searchCapacity() / depth);
        if (!width) return {};
        int root = model_.begin(context, depth * width);
        if (!context.empty()) lattice_.rerank(model_, root);
        std::vector<Beam> active{{{}, {Frame{}}, {}, root}};
        std::vector<Sentence> done;
        std::vector<Extension> next, final;
        while (!active.empty()) {
            if (options_.stop.stop_requested()) return {};
            next.clear();
            final.clear();
            for (auto &beam : active) {
                for (auto &arc : lattice_[beam.trace.back().offset]) {
                    expand(beam, arc, context.empty(), arc.end == lattice_.end() ? final : next);
                }
            }

            if (options_.stop.stop_requested()) return {};
            prune(next, width);
            prune(final, std::max<size_t>(width, options_.pageSize));
            // Compare paths of the same depth before length normalization.
            // A complete spelling can also rule out an unlikely extra split.
            float best = next.empty() ? -INFINITY : next.front().rank;
            if (!final.empty()) best = std::max(best, final.front().rank);
            for (auto &e : final) {
                auto &s = done.emplace_back();
                s.text = e.parent->text;
                s.text += e.glyph->text;
                s.trace = e.parent->trace;
                s.trace.push_back(e.frame);
                s.score =
                    e.frame.score / std::sqrt(float(e.parent->trace.size())) - e.frame.spelling;
                s.state = e.parent->state;
                s.lastToken = e.glyph->token;
            }
            std::vector<Beam> survivors;
            survivors.reserve(next.size());
            // Keep a wide beam for ambiguous syllables. A confident prefix
            // should not force a full batch through every Llama block.
            for (auto &e : next) {
                if (best - e.rank > beamMargin) break;
                survivors.push_back(advance(e));
            }
            active.swap(survivors);
            if (!active.empty()) model_.evaluate();
        }
        std::stable_sort(done.begin(), done.end(), better);
        if (context.empty() && !options_.stop.stop_requested()) finishInitials(done, width);
        return done;
    }

  private:
    static bool better(const Sentence &a, const Sentence &b) { return a.score > b.score; }

    static void prune(std::vector<Extension> &items, size_t limit) {
        auto keep = std::min(limit, items.size());
        std::partial_sort(items.begin(), items.begin() + keep, items.end(), [](auto &a, auto &b) {
            if (a.rank != b.rank) return a.rank > b.rank;
            if (a.parent->text != b.parent->text) return a.parent->text < b.parent->text;
            return a.glyph->text < b.glyph->text;
        });
        items.resize(keep);
    }

    void expand(const Beam &beam, const Arc &arc, bool noContext, std::vector<Extension> &pool) {
        const auto &prev = beam.trace.back();
        const bool last = arc.end == lattice_.end();
        const bool isolated = noContext && prev.offset == 0 && last;
        const auto spelling = prev.spelling + arc.cost;
        const size_t begin = pool.size();
        for (size_t i = 0; i < arc.glyphs.size(); ++i) {
            const auto &g = arc.glyphs[i];
            float lm = model_.logProbability(beam.state, g.token);
            float word = g.logCount - (isolated ? lattice_.logCharacterMass : lattice_.logMass);
            float score = prev.score +
                          combine(lm, word, isolated && arc.partial ? 0 : priorWeight) - g.penalty;
            float relative = std::isfinite(g.logCount) ? g.logCount - lattice_.logCharacterMean : 0;
            Frame frame{arc.end,
                        arc.partial,
                        spelling,
                        prev.neural + (g.token < 0 ? 0 : lm),
                        prev.unknown + (g.token < 0),
                        prev.character + relative,
                        score};
            float start = prev.score + combine(lm, g.bestStart);
            pool.push_back({&beam, &g, {arc.end, i}, frame, std::max(score, start)});
        }

        // Viterbi over all word boundaries compatible with this beam. The
        // partial price is used for pruning only. A completed term replaces
        // the individual syllable scores back to its start, exactly once.
        for (auto [term, start] : beam.open) {
            auto step = beam.trace.size() - start - 1;
            auto label = lattice_.label(*term, step);
            if (label.end != arc.end) continue;
            auto &e = pool[begin + label.index];
            const auto &base = beam.trace[start];
            float lm = e.frame.unknown == base.unknown ? e.frame.neural - base.neural : -INFINITY;
            bool complete = step + 1 == term->length;
            float prior = term->logPrior * (step + 1) / term->length;
            if (complete && term->domain) {
                // Break ties in unweighted names with the geometric mean
                // of their characters' relative frequencies.
                prior += (e.frame.character - base.character) / term->length;
            }
            auto score = base.score + combine(lm, prior);
            if (complete) e.frame.score = std::max(e.frame.score, score);
            e.rank = std::max(e.rank, score);
        }
        for (size_t i = begin; i < pool.size(); ++i) {
            auto &e = pool[i];
            e.rank = (last ? e.frame.score : e.rank) - spelling;
        }
        auto tail = pool.begin() + begin;
        pool.erase(std::remove_if(tail, pool.end(), [](auto &e) { return !std::isfinite(e.rank); }),
                   pool.end());
    }

    Beam advance(const Extension &e) {
        const auto &beam = *e.parent;
        Beam next{beam.text, beam.trace, {}, model_.append(beam.state, e.glyph->token)};
        next.text += e.glyph->text;
        next.trace.push_back(e.frame);
        for (auto [term, start] : beam.open) {
            auto step = beam.trace.size() - start - 1;
            if (step + 1 < term->length && lattice_.label(*term, step) == e.label)
                next.open.push_back({term, start});
        }
        for (auto &term : e.glyph->terms)
            next.open.push_back({&term, beam.trace.size() - 1});
        return next;
    }

    // Only rescore near-ties for standalone initials. Prefer a natural stopping point.
    void finishInitials(std::vector<Sentence> &done, size_t width) {
        if (done.size() < 2 || done[0].trace.size() < 3 || !done[0].trace.back().partial) return;
        float scale = std::sqrt(float(done[0].trace.size() - 1));
        size_t count = 1;
        while (count < std::min(width, done.size()) &&
               (done[0].score - done[count].score) * scale <= 0.5f)
            ++count;
        if (count < 2) return;
        for (size_t i = 0; i < count; ++i)
            done[i].state = model_.append(done[i].state, done[i].lastToken);
        model_.evaluate();
        for (size_t i = 0; i < count; ++i) {
            auto &s = done[i];
            double probability = 0;
            for (auto symbol : {"。", "？", "！", "，", "；", "[SEP]"}) {
                int token = model_.token(symbol);
                if (token >= 0) probability += std::exp(model_.logProbability(s.state, token));
            }
            if (probability > 0) s.score += priorWeight * std::log(probability) / scale;
        }
        std::stable_sort(done.begin(), done.begin() + count, better);
    }

    Lattice &lattice_;
    Model &model_;
    const SearchOptions &options_;
};
} // namespace

Result Decoder::decode(std::string_view raw, std::string_view context, SearchOptions options) {
    if (options.stop.stop_requested() || raw.empty() || raw.size() > maxInput) return {};
    options.beam = std::clamp(options.beam, 1, maxBeamWidth);
    options.pageSize = std::clamp(options.pageSize, 3, 10);
    auto graph = lexicon_.split(raw, std::log(float(options.beam)));
    if (graph.empty() || std::ranges::any_of(graph.best, &Segment::partial)) {
        if (auto word = lexicon_.literal(raw)) {
            auto result = mixed(raw, context, options, std::move(*word));
            if (!result.candidates.empty()) return result;
        }
    }
    return pinyin(raw, context, options, graph);
}

Result Decoder::mixed(std::string_view raw, std::string_view context, SearchOptions options,
                      Literal word) {
    Result result;
    result.mixed = true;
    if (!word.start && word.end == raw.size()) {
        result.candidates.push_back({std::string(raw), raw.size()});
        if (word.text != raw) result.candidates.push_back({word.text, raw.size()});
        return result;
    }

    const float tolerance = std::log(float(options.beam));
    auto head = raw.substr(0, word.start);
    auto left = pinyin(head, context, options, lexicon_.split(head, tolerance));
    if (!head.empty() && (left.candidates.empty() || left.candidates[0].consumed != head.size() ||
                          (left.incomplete && !word.explicitCase)))
        return {};
    std::string prefix = head.empty() ? "" : left.candidates[0].text;
    prefix += word.text;
    result.boundaries = std::move(left.boundaries);
    while (word.end < raw.size() && raw[word.end] == '\'')
        ++word.end;
    result.boundaries.push_back(word.end);
    auto tail = raw.substr(word.end);
    if (tail.empty()) {
        result.candidates.push_back({prefix, raw.size()});
    } else {
        auto right =
            pinyin(tail, std::string(context) + prefix, options, lexicon_.split(tail, tolerance));
        if (right.candidates.empty()) return {};
        for (auto end : right.boundaries)
            result.boundaries.push_back(word.end + end);
        for (auto &c : right.candidates) {
            result.candidates.push_back({prefix + c.text, word.end + c.consumed});
            if (result.candidates.size() >= size_t(options.sentences)) break;
        }
        result.candidates.push_back({prefix, word.end});
    }
    for (auto &item : left.candidates)
        result.candidates.push_back(std::move(item));
    return result;
}

Result Decoder::pinyin(std::string_view raw, std::string_view context, SearchOptions options,
                       const Spelling &graph) {
    Result result;
    if (graph.empty()) return result;
    // A single unfinished syllable changes on the next keystroke. Keep
    // the wider search for full spelling and multi-initial abbreviations.
    if (graph.best.back().partial && std::ranges::count(graph.best, true, &Segment::partial) == 1)
        options.beam = std::min(options.beam, completionBeam);
    Lattice lattice(lexicon_, model_, graph, options);
    if (options.stop.stop_requested()) return {};
    auto sentences = BeamSearch(lattice, model_, options).run(context);
    if (options.stop.stop_requested()) return {};
    auto record = [&](auto &part, size_t end) {
        result.boundaries.push_back(end);
        result.incomplete |= part.partial;
    };
    if (sentences.empty()) {
        for (auto &segment : graph.best)
            record(segment, segment.end);
    } else {
        for (auto &frame : sentences.front().trace)
            if (frame.offset) record(frame, frame.offset);
    }

    auto rank = [&](auto &list) {
        std::stable_sort(list.begin(), list.end(), [&](auto &a, auto &b) {
            if ((a.end == raw.size()) != (b.end == raw.size())) return a.end == raw.size();
            return a.score > b.score;
        });
    };
    rank(lattice.words);
    rank(lattice.singles);

    // Leave room for both selectable word prefixes and single characters on
    // the first page. Afterwards alternate lists without skipping any entries.
    constexpr size_t limit = 512;
    std::unordered_set<std::string_view> seen;
    auto add = [&](std::string_view text, size_t end) {
        if (result.candidates.size() < limit && seen.insert(text).second)
            result.candidates.push_back({std::string(text), end});
    };
    size_t n = std::clamp(options.sentences, 1, 3);
    if (result.boundaries.size() == 1 && lattice.words.empty()) n = options.pageSize;
    for (size_t i = 0; i < std::min(n, sentences.size()); ++i)
        add(sentences[i].text, raw.size());
    auto wi = lattice.words.begin(), si = lattice.singles.begin();
    auto take = [&](auto &it) {
        add(it->text, it->end);
        ++it;
    };
    const size_t wordSlots = std::max(2, options.pageSize - 2);
    while (wi != lattice.words.end() && result.candidates.size() < wordSlots)
        take(wi);
    while (si != lattice.singles.end() && result.candidates.size() < size_t(options.pageSize))
        take(si);
    while (result.candidates.size() < limit &&
           (wi != lattice.words.end() || si != lattice.singles.end())) {
        if (wi != lattice.words.end()) take(wi);
        if (si != lattice.singles.end()) take(si);
    }
    return result;
}
} // namespace nuiro
