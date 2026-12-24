#include "latin.h"
#include <algorithm>

namespace nuiro {
namespace {
constexpr std::string_view capitals = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

std::string fold(std::string_view raw) {
    std::string text(raw);
    for (auto &c : text)
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return text;
}
} // namespace

LatinWords::LatinWords(std::string_view names) {
    while (!names.empty()) {
        auto end = names.find('\n');
        auto name = names.substr(0, end);
        names.remove_prefix(end == names.npos ? names.size() : end + 1);
        if (name.size() < 4 || name.size() > 24 ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") !=
                name.npos)
            continue;
        words_.try_emplace(fold(name), name);
        longest_ = std::max(longest_, name.size());
    }
}

std::optional<Literal> LatinWords::find(std::string_view input) const {
    const auto mark = input.find_first_of(capitals);
    auto lower = fold(input);
    auto match = [&](size_t start) -> std::optional<Literal> {
        auto rest = std::string_view(lower).substr(start);
        for (size_t n = std::min(longest_, rest.size()); n >= 4; --n) {
            auto it = words_.find(rest.substr(0, n));
            if (it != words_.end()) return Literal{start, start + n, it->second, false};
        }
        return {};
    };
    if (mark != input.npos) {
        // Preserve the spelling typed by the user, including a leading
        // lower-case letter in mixed-case names such as iPhone.
        auto start = mark;
        auto end = input.find('\'', mark);
        if (end == input.npos) end = input.size();
        auto lastCapital = input.substr(0, end).find_last_of(capitals);
        for (size_t i = 0; i <= lastCapital; ++i) {
            auto found = match(i);
            if (!found || found->end <= lastCapital) continue;
            start = std::min(mark, i);
            end = found->end;
            break;
        }
        return Literal{start, end, std::string(input.substr(start, end - start)), true};
    }
    // Infer a case-restored name only at a boundary. A complete Pinyin
    // spelling always takes precedence over this optional dictionary.
    if (auto leading = match(0)) return leading;
    for (size_t n = std::min(longest_, input.size()); n >= 4; --n) {
        auto it = words_.find(input.substr(input.size() - n));
        if (it != words_.end()) return Literal{input.size() - n, input.size(), it->second, false};
    }
    return {};
}
} // namespace nuiro
