#include "lexicon.h"
#include "format.h"
#include "mapping.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <unordered_map>

namespace nuiro {
namespace {
constexpr float syllableCost = 1;
constexpr float initialCost = 5;
constexpr float completionCost = 2;
constexpr float fuzzyCost = 1.6f;

class Dictionary {
  public:
    explicit Dictionary(const std::string &path) : data_(path) {
        using namespace dict;
        static_assert(std::endian::native == std::endian::little);
        auto invalid = [&] { throw std::runtime_error("Invalid Nuiro dictionary: " + path); };
        if (data_.size() < sizeof(Header)) invalid();
        auto *h = reinterpret_cast<const Header *>(data_.data());
        if (h->signature != magic || !h->nodes || !h->words || !h->bytes || !h->syllables ||
            h->syllables > 4096 ||
            sizeof(Header) + sizeof(Syllable) * h->syllables + sizeof(Node) * h->nodes +
                    sizeof(Word) * h->words + h->bytes + h->englishBytes !=
                data_.size())
            invalid();

        const float total = std::max(1.f, float(h->frequency));
        const float chars = std::max(1.f, float(h->characterFrequency));
        frequencies = {total, chars, total / h->words,
                       chars / std::max(1.f, float(h->weightedCharacters))};
        auto *syllables = reinterpret_cast<const Syllable *>(h + 1);
        for (size_t i = 0; i < h->syllables; ++i) {
            if (syllables[i].back() || !syllables[i].front()) invalid();
            spelling.emplace_back(syllables[i].data());
            if (i && spelling[i - 1] >= spelling[i]) invalid();
        }
        auto *nodes = reinterpret_cast<const Node *>(syllables + h->syllables);
        auto *words = reinterpret_cast<const Word *>(nodes + h->nodes);
        nodes_ = {nodes, h->nodes};
        words_ = {words, h->words};
        strings_ = {reinterpret_cast<const char *>(words + h->words), h->bytes};
        if (strings_.back()) invalid();
        english = {strings_.data() + strings_.size(), h->englishBytes};
    }

    std::string_view english;
    Frequencies frequencies;
    std::vector<std::string> spelling;
    std::vector<int> localId;

    void lookup(const Spelling &graph, size_t start, bool domain, const OnMatch &emit) const {
        // Intersect the syllable DAG and dictionary trie directly. Only
        // prefixes of real words can branch. Share one path stack for all
        // the words that have the same reading.
        std::vector<Segment> path;
        std::array<size_t, maxInput + 1> expanded{};
        constexpr size_t maxPerDepth = 2048;
        auto visit = [&](auto &&self, const dict::Node &node, size_t offset,
                         float penalty) -> void {
            if (size_t(node.children) + node.childCount > nodes_.size()) return;
            auto edges = nodes_.subspan(node.children, node.childCount);
            for (const auto &arc : graph.arcs[offset]) {
                path.push_back(arc);
                for (auto [id, cost] : arc.readings) {
                    int local = localId[id];
                    if (local < 0) continue;
                    auto child = std::ranges::lower_bound(edges, local, {}, &dict::Node::syllable);
                    if (child == edges.end() || child->syllable != local) continue;
                    if (size_t(child->words) + child->wordCount > words_.size()) continue;
                    for (auto word : words_.subspan(child->words, child->wordCount)) {
                        if (path.size() == 1 && arc.partial && word.frequency <= 100) break;
                        if (word.offset >= strings_.size()) continue;
                        const char *text = strings_.data() + word.offset;
                        size_t size =
                            strnlen(text, std::min<size_t>(512, strings_.size() - word.offset));
                        if (size == 0 || size >= 512) continue;
                        emit(path, {{text, size}, word.frequency, penalty + cost, domain});
                    }
                    if (child->childCount && !graph.arcs[arc.end].empty() &&
                        expanded[path.size()]++ < maxPerDepth) {
                        self(self, *child, arc.end, penalty + cost);
                    }
                }
                path.pop_back();
            }
        };
        visit(visit, nodes_.front(), start, 0);
    }

  private:
    Mapping data_;
    std::span<const dict::Node> nodes_;
    std::span<const dict::Word> words_;
    std::string_view strings_;
};

struct Form {
    std::vector<Reading> readings;
    float cost = INFINITY;
    bool partial = false;
};

// Map the syllable inventory to two keys. Only valid syllables are
// registered. Shared keys such as "ing"/"uai" are resolved by the initial.
std::vector<std::string> doubleCodes(std::string_view s, Layout layout) {
    struct Final {
        std::string_view sound;
        char ziranma, xiaohe;
    };
    static constexpr Final finals[] = {
        {"iu", 'q', 'q'},   {"ia", 'w', 'x'},   {"ua", 'w', 'x'},  {"uan", 'r', 'r'},
        {"ue", 't', 't'},   {"ve", 't', 't'},   {"ing", 'y', 'k'}, {"uai", 'y', 'k'},
        {"uo", 'o', 'o'},   {"un", 'p', 'y'},   {"ong", 's', 's'}, {"iong", 's', 's'},
        {"iang", 'd', 'l'}, {"uang", 'd', 'l'}, {"en", 'f', 'f'},  {"eng", 'g', 'g'},
        {"ang", 'h', 'h'},  {"an", 'j', 'j'},   {"ian", 'm', 'm'}, {"iao", 'c', 'n'},
        {"ao", 'k', 'c'},   {"ai", 'l', 'd'},   {"ei", 'z', 'w'},  {"ie", 'x', 'p'},
        {"ui", 'v', 'v'},   {"ou", 'b', 'z'},   {"in", 'n', 'b'},
    };
    std::vector<std::string> codes;
    char initial = s.front();
    if (std::string_view("aeo").find(initial) != s.npos) {
        if (s.size() == 2) return {std::string(s)};
    } else if (s.starts_with("zh") || s.starts_with("ch") || s.starts_with("sh")) {
        initial = initial == 'z' ? 'v' : initial == 'c' ? 'i' : 'u';
        s.remove_prefix(2);
    } else {
        s.remove_prefix(1);
    }
    if (s.size() == 1) {
        codes.push_back({initial, s.front()});
        if (s == "u" && std::string_view("jqxy").find(initial) != s.npos)
            codes.push_back({initial, 'v'});
    } else if (auto it = std::ranges::find(finals, s, &Final::sound); it != std::end(finals)) {
        codes.push_back({initial, layout == Layout::Xiaohe ? it->xiaohe : it->ziranma});
    }
    return codes;
}

} // namespace

struct Lexicon::Impl {
    Dictionary base;
    std::optional<LatinWords> english;
    std::unique_ptr<Dictionary> extra;
    std::unordered_map<std::string, Form> forms, prefixes;

    Impl(const std::string &basePath, const std::string &extraPath, SpellingOptions options)
        : base(basePath) {
        if (options.english && options.layout == Layout::Full) english.emplace(base.english);
        if (!extraPath.empty()) extra = std::make_unique<Dictionary>(extraPath);
        std::map<std::string, uint16_t> inventory;
        for (auto *dict : {&base, extra.get()}) {
            if (!dict) continue;
            for (auto &s : dict->spelling)
                inventory.try_emplace(s, inventory.size());
        }
        for (auto *dict : {&base, extra.get()}) {
            if (!dict) continue;
            dict->localId.resize(inventory.size(), -1);
            for (size_t i = 0; i < dict->spelling.size(); ++i) {
                dict->localId[inventory.at(dict->spelling[i])] = i;
            }
        }
        for (auto &[s, id] : inventory) {
            auto add = [&](auto &table, const std::string &key, float cost, bool partial = false) {
                auto &form = table[key];
                if (cost < form.cost) {
                    form.cost = cost;
                    form.partial = partial;
                }
                auto it = std::ranges::find(form.readings, id, &Reading::id);
                if (it == form.readings.end())
                    form.readings.push_back({id, cost});
                else
                    it->penalty = std::min(it->penalty, cost);
            };
            auto spelling = [&](const std::string &key, float penalty) {
                if (options.layout == Layout::Full) {
                    add(forms, key, penalty);
                } else if (inventory.contains(key)) {
                    for (auto &code : doubleCodes(key, options.layout)) {
                        add(forms, code, penalty);
                        if (options.completion)
                            add(prefixes, code.substr(0, 1), completionCost + penalty, true);
                    }
                }
            };
            spelling(s, 0);
            if (options.layout == Layout::Full) {
                if (s == "lve" || s == "nve") add(forms, s.substr(0, 1) + "ue", 0);
                if (s.size() > 1 && s[1] == 'u' && std::string_view("jqxy").find(s[0]) != s.npos) {
                    add(forms, s.substr(0, 1) + "v" + s.substr(2), 0);
                }
                if (options.abbreviate && std::string_view("aeo").find(s[0]) == s.npos) {
                    add(forms, s.substr(0, 1), initialCost, true);
                    // "zh" can be an initial or two initials ("中华").
                    // Give both spellings the same total cost.
                    if (s[1] == 'h')
                        add(forms, s.substr(0, 2), 2 * initialCost + syllableCost, true);
                }
                if (options.completion) {
                    for (size_t i = 2; i < s.size(); ++i)
                        add(prefixes, s.substr(0, i), completionCost, true);
                }
                if (options.typo) {
                    // Only swap the first two letters within a digraph initial.
                    bool digraph =
                        s.starts_with("zh") || s.starts_with("ch") || s.starts_with("sh");
                    for (size_t i = digraph ? 1 : 2; i < s.size(); ++i) {
                        auto swapped = s;
                        std::swap(swapped[i - 1], swapped[i]);
                        if (!inventory.contains(swapped)) add(forms, swapped, 2.8f);
                    }
                    if (s.ends_with("iu")) add(forms, s.substr(0, s.size() - 2) + "iou", 1);
                    if (s.ends_with("ui")) add(forms, s.substr(0, s.size() - 2) + "uei", 1);
                    if (s.ends_with("un")) add(forms, s.substr(0, s.size() - 2) + "uen", 1);
                }
            }
            auto initial = [&](char a, char b) {
                if (s[0] == a || s[0] == b) spelling((s[0] == a ? b : a) + s.substr(1), fuzzyCost);
            };
            if (options.nl) initial('n', 'l');
            if (options.fh) initial('f', 'h');
            if (options.retroflex && std::string_view("zcs").find(s[0]) != s.npos) {
                spelling(s[1] == 'h' ? s.substr(0, 1) + s.substr(2)
                                     : s.substr(0, 1) + "h" + s.substr(1),
                         fuzzyCost);
            }
            if (options.nasal) {
                if (s.ends_with("ng")) spelling(s.substr(0, s.size() - 1), fuzzyCost);
                if (s.ends_with('n')) spelling(s + "g", fuzzyCost);
            }
        }
        for (auto *table : {&forms, &prefixes}) {
            for (auto &[key, form] : *table) {
                for (auto &r : form.readings)
                    r.penalty -= form.cost;
            }
        }
    }
};

Lexicon::Lexicon(const std::string &base, const std::string &extra, SpellingOptions options)
    : impl_(std::make_unique<Impl>(base, extra, options)) {}
Lexicon::~Lexicon() = default;
Frequencies Lexicon::frequencies() const { return impl_->base.frequencies; }

std::optional<Literal> Lexicon::literal(std::string_view raw) const {
    if (!impl_->english) return {};
    return impl_->english->find(raw);
}

Spelling Lexicon::split(std::string_view raw, float tolerance) const {
    if (raw.empty() || raw.size() > maxInput) return {};
    Spelling graph;
    graph.arcs.resize(raw.size() + 1);
    // Push the shortest suffix costs onto the edges. The best spelling
    // then costs zero, and each detour pays only its excess log cost.
    std::vector<float> suffix(raw.size() + 1, INFINITY);
    suffix.back() = 0;
    for (size_t start = raw.size(); start-- > 0;) {
        auto &out = graph.arcs[start];
        for (size_t end = start + 1; end <= std::min(start + 7, raw.size()); ++end) {
            if (raw[end - 1] == '\'') break;
            auto next = end;
            while (next < raw.size() && raw[next] == '\'')
                ++next;
            if (!std::isfinite(suffix[next])) continue;
            auto key = std::string(raw.substr(start, end - start));
            const Form *form = nullptr;
            if (auto it = impl_->forms.find(key); it != impl_->forms.end()) {
                form = &it->second;
            } else if (end == raw.size()) {
                if (auto it = impl_->prefixes.find(key); it != impl_->prefixes.end())
                    form = &it->second;
            }
            if (!form) continue;
            float cost = syllableCost + form->cost + suffix[next];
            suffix[start] = std::min(suffix[start], cost);
            out.push_back({start, next, 0, form->readings, form->partial, cost});
        }
        for (auto &arc : out)
            arc.cost -= suffix[start];
    }
    if (!std::isfinite(suffix[0])) return {};
    for (size_t i = 0; i < raw.size(); i = graph.best.back().end) {
        graph.best.push_back(*std::ranges::min_element(graph.arcs[i], {}, &Segment::cost));
    }

    // Keep every edge on a near-optimal path, independent of how many
    // other ambiguities precede it or how many syllables it consumes.
    std::vector<float> prefix(raw.size() + 1, INFINITY);
    prefix.front() = 0;
    bool complete = std::ranges::none_of(graph.best, &Segment::partial);
    for (size_t i = 0; i < raw.size(); ++i) {
        auto &out = graph.arcs[i];
        std::erase_if(out, [&](const auto &arc) {
            return (complete && arc.partial) || prefix[i] + arc.cost > tolerance;
        });
        for (size_t j = 0; j < out.size(); ++j) {
            auto &arc = out[j];
            arc.slot = j;
            prefix[arc.end] = std::min(prefix[arc.end], prefix[i] + arc.cost);
        }
    }
    return graph;
}

void Lexicon::lookup(const Spelling &graph, size_t start, bool useDomain,
                     const OnMatch &emit) const {
    if (start >= graph.arcs.size()) return;
    impl_->base.lookup(graph, start, false, emit);
    if (useDomain && impl_->extra) impl_->extra->lookup(graph, start, true, emit);
}
} // namespace nuiro
