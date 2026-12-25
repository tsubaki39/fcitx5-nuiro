#include "format.h"
#include "text.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstring>
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

using namespace nuiro;
using namespace nuiro::dict;

namespace {
constexpr auto usage =
    "Usage: nuiro-dict -o OUTPUT.nuiro [-e ENGLISH.dict.yaml]... PINYIN.dict.yaml...\n"
    "  -o, --output FILE   Write the compiled dictionary to FILE\n"
    "  -e, --english FILE  Add English names from FILE (repeatable)\n"
    "  -h, --help          Show this help and exit\n";

using Code = std::vector<uint16_t>;
struct Entry {
    Code code;
    std::string text;
    uint32_t frequency;
};

template <class T> T checked(size_t size) {
    if (size > std::numeric_limits<T>::max()) {
        throw std::runtime_error("Dictionary table overflow");
    }
    return static_cast<T>(size);
}

class Compiler {
  public:
    void addFile(const std::string &path, bool english = false) {
        std::ifstream input(path);
        if (!input) {
            throw std::runtime_error("Cannot open " + path);
        }
        auto count = [&] { return english ? names_.size() : entries_.size(); };
        auto previous = count();
        bool body = false;
        std::string line;
        while (std::getline(input, line)) {
            if (line.ends_with('\r')) {
                line.pop_back();
            }
            if (!body) {
                body = line == "...";
                continue;
            }
            if (line.empty() || line.front() == '#') {
                continue;
            }
            auto tab = line.find('\t');
            if (tab == std::string::npos || !tab) {
                continue;
            }
            auto text = line.substr(0, tab);
            std::string_view rest(line);
            rest.remove_prefix(tab + 1);
            auto pos = rest.find('\t');
            auto pinyin = rest.substr(0, pos);
            if (english) {
                if (pinyin == text && text.size() >= 4 && text.size() <= 24 &&
                    text.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") != text.npos &&
                    text.find_first_not_of(
                        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") == text.npos)
                    names_.insert(std::move(text));
                continue;
            }
            uint32_t frequency = charCount(text) == 1 ? 0 : 100;
            if (pos != rest.npos) {
                auto weight = rest.substr(pos + 1);
                std::from_chars(weight.data(), weight.data() + weight.size(), frequency);
            }
            Code code;
            while (!pinyin.empty()) {
                auto end = pinyin.find(' ');
                auto part = pinyin.substr(0, end);
                pinyin.remove_prefix(end == pinyin.npos ? pinyin.size() : end + 1);
                if (part.empty()) {
                    continue;
                }
                if (part.size() >= sizeof(Syllable) ||
                    part.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != part.npos) {
                    code.clear();
                    break;
                }
                auto [it, inserted] =
                    ids_.try_emplace(std::string(part), checked<uint16_t>(ids_.size()));
                code.push_back(it->second);
            }
            if (code.empty() || code.size() > 96 || text.find('\0') != text.npos) {
                continue;
            }
            entries_.push_back({std::move(code), std::move(text), frequency});
        }
        if (input.bad() || count() == previous) {
            throw std::runtime_error("No usable entries or read error in " + path);
        }
        std::cout << path << ": " << count() - previous << " entries\n";
    }

    void write(const char *path) {
        static_assert(std::endian::native == std::endian::little);
        if (entries_.empty()) throw std::runtime_error("No Pinyin entries");
        std::vector<Syllable> syllables(ids_.size());
        std::vector<uint16_t> order(ids_.size());
        size_t n = 0;
        for (const auto &[s, id] : ids_) {
            std::memcpy(syllables[n].data(), s.data(), s.size());
            order[id] = n++;
        }
        for (auto &entry : entries_) {
            for (auto &id : entry.code) {
                id = order[id];
            }
        }
        std::ranges::sort(entries_, [](const Entry &a, const Entry &b) {
            if (a.code != b.code) return a.code < b.code;
            if (a.frequency != b.frequency) return a.frequency > b.frequency;
            return a.text < b.text;
        });
        nodes_.emplace_back();
        build(0, entries_.size(), 0, 0);
        header_.syllables = checked<uint32_t>(syllables.size());
        header_.nodes = checked<uint32_t>(nodes_.size());
        header_.words = checked<uint32_t>(words_.size());
        header_.bytes = checked<uint32_t>(text_.size());
        std::string names;
        for (auto &name : names_)
            names.append(name).push_back('\n');
        header_.englishBytes = checked<uint32_t>(names.size());
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write(reinterpret_cast<const char *>(&header_), sizeof(header_));
        auto dump = [&out](const auto &v) {
            out.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(v[0]));
        };
        dump(syllables);
        dump(nodes_);
        dump(words_);
        dump(text_);
        dump(names);
        out.close();
        std::cout << header_.words << " words, " << header_.nodes << " nodes\n";
    }

  private:
    void build(size_t first, size_t end, size_t depth, size_t index) {
        Node node = nodes_[index];
        node.words = checked<uint32_t>(words_.size());
        for (; first < end && entries_[first].code.size() == depth; ++first) {
            const auto &word = entries_[first];
            bool duplicate = false;
            for (size_t w = node.words; w < words_.size(); ++w) {
                if (word.text == text_.data() + words_[w].offset) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;
            header_.frequency += word.frequency;
            if (depth == 1 && word.frequency) {
                header_.characterFrequency += word.frequency;
                ++header_.weightedCharacters;
            }
            words_.push_back({checked<uint32_t>(text_.size()), word.frequency});
            text_.append(word.text).push_back('\0');
        }
        node.wordCount = checked<uint16_t>(words_.size() - node.words);
        node.children = checked<uint32_t>(nodes_.size());
        for (auto i = first; i < end; ++i) {
            auto id = entries_[i].code[depth];
            if (i == first || nodes_.back().syllable != id) {
                nodes_.emplace_back().syllable = id;
            }
        }
        node.childCount = checked<uint16_t>(nodes_.size() - node.children);
        nodes_[index] = node;
        for (size_t i = 0; i < node.childCount; ++i) {
            auto child = node.children + i;
            auto last = first + 1;
            while (last < end && entries_[last].code[depth] == nodes_[child].syllable) {
                ++last;
            }
            build(first, last, depth + 1, child);
            first = last;
        }
    }
    std::set<std::string> names_;
    Header header_;
    std::map<std::string, uint16_t> ids_;
    std::vector<Entry> entries_;
    std::vector<Node> nodes_;
    std::vector<Word> words_;
    std::string text_;
};
} // namespace

int main(int argc, char **argv) try {
    static constexpr option options[] = {
        {"output", required_argument, nullptr, 'o'},
        {"english", required_argument, nullptr, 'e'},
        {"help", no_argument, nullptr, 'h'},
        {},
    };
    const char *output = nullptr;
    std::vector<const char *> english;
    int opt;
    while ((opt = getopt_long(argc, argv, "o:e:h", options, nullptr)) != -1) {
        switch (opt) {
        case 'o':
            if (output) throw std::runtime_error("Output specified more than once");
            output = optarg;
            break;
        case 'e':
            english.push_back(optarg);
            break;
        case 'h':
            std::cout << usage;
            return 0;
        default:
            std::cerr << usage;
            return 1;
        }
    }
    if (!output || optind == argc) {
        std::cerr << usage;
        return 1;
    }

    Compiler compiler;
    for (auto path : english)
        compiler.addFile(path, true);
    for (int i = optind; i < argc; ++i)
        compiler.addFile(argv[i]);
    compiler.write(output);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
