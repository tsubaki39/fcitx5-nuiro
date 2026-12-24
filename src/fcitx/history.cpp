#include "history.h"
#include "text.h"

#include <algorithm>
#include <cerrno>
#include <fcitx-utils/utf8.h>
#include <fstream>
#include <unistd.h>

namespace nuiro {
namespace {
constexpr size_t maxEntries = 2048;

bool valid(std::string_view code, std::string_view text) {
    return !code.empty() && code.size() <= maxInput &&
           code.find_first_not_of("abcdefghijklmnopqrstuvwxyz'") == code.npos && !text.empty() &&
           text.size() <= 128 && charCount(text) <= 24 &&
           text.find_first_of("\t\r\n\0", 0, 4) == text.npos &&
           static_cast<unsigned char>(text.front()) >= 128 && fcitx::utf8::validate(text);
}
} // namespace

History::History(std::filesystem::path path) : path_(std::move(path)) {
    std::ifstream in(path_);
    std::string line;
    while (entries_.size() < maxEntries && std::getline(in, line)) {
        if (line.size() < 5 || line[1] != '\t') continue;
        auto pos = line.find('\t', 2);
        if (pos == std::string::npos) continue;
        auto code = line.substr(2, pos - 2);
        auto text = line.substr(pos + 1);
        if (valid(code, text))
            entries_.push_back({std::move(code), std::move(text), line[0] == '1'});
    }
}

void History::promote(std::string_view code, std::vector<Candidate> &items) const {
    // The most recently corrected word wins for its spelling. A shorter
    // learned prefix is still selectable without displacing a whole sentence.
    for (const auto &entry : entries_) {
        if (entry.code != code) continue;
        std::erase_if(items, [&](const auto &c) { return c.text == entry.text; });
        items.insert(items.begin(), {entry.text, code.size(), true});
    }
    bool moved = false;
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (it->code.size() >= code.size() || !code.starts_with(it->code)) continue;
        auto pos = std::ranges::find(items, it->text, &Candidate::text);
        if (pos == items.end() || pos->consumed != it->code.size()) continue;
        pos->learned = true;
        if (!moved && pos - items.begin() > 1) {
            std::rotate(items.begin() + 1, pos, pos + 1);
        }
        moved = true;
    }
}

bool History::contains(std::string_view code, std::string_view text) const {
    return std::ranges::any_of(entries_,
                               [&](const Entry &e) { return e.code == code && e.text == text; });
}

void History::forget(std::string_view code, std::string_view text) {
    if (std::erase_if(entries_, [&](const Entry &e) { return e.code == code && e.text == text; }))
        dirty_ = true;
}

void History::remember(std::string code, std::string text, bool pin) {
    if (!valid(code, text)) return;
    if (!pin &&
        std::ranges::any_of(entries_, [&](const Entry &e) { return e.code == code && e.pinned; }))
        return;
    std::erase_if(entries_, [&](const Entry &e) { return e.code == code; });
    if (entries_.size() >= maxEntries) {
        auto it = std::ranges::find(entries_, false, &Entry::pinned);
        if (it == entries_.end()) return;
        entries_.erase(it);
    }
    entries_.push_back({std::move(code), std::move(text), pin});
    dirty_ = true;
}

bool History::save() {
    if (!dirty_) return true;
    std::error_code error;
    std::filesystem::create_directories(path_.parent_path(), error);
    if (error) return false;
    std::string data;
    for (auto &e : entries_) {
        data += e.pinned ? "1\t" : "0\t";
        data += e.code + '\t' + e.text + '\n';
    }
    auto tmp = path_.string() + ".XXXXXX";
    int fd = mkstemp(tmp.data());
    if (fd < 0) return false;
    std::string_view rest(data);
    while (!rest.empty()) {
        auto n = write(fd, rest.data(), rest.size());
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        rest.remove_prefix(n);
    }
    bool ok = rest.empty() && fsync(fd) == 0;
    if (close(fd) || !ok || rename(tmp.c_str(), path_.c_str())) {
        unlink(tmp.c_str());
        return false;
    }
    dirty_ = false;
    return true;
}
} // namespace nuiro
