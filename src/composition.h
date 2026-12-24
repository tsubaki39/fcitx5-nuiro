#pragma once

#include "decoder.h"
#include "text.h"
#include <algorithm>
#include <fcitx/inputcontextproperty.h>
#include <future>
#include <string>
#include <vector>

namespace nuiro {
struct Selection {
    std::string code;
    std::string text;
    bool corrected;
};

struct Composition {
    std::vector<Selection> selected;
    std::string raw;
    size_t cursor = 0;
    Result result;
    std::vector<size_t> boundaries;
    bool forgetting = false;

    std::string prefix() const {
        std::string text;
        for (auto &s : selected)
            text += s.text;
        return text;
    }
    std::string code() const {
        std::string input;
        for (auto &s : selected)
            input += s.code;
        return input + raw;
    }
    std::string_view query() const {
        return std::string_view(raw).substr(0, cursor ? cursor : raw.size());
    }
    std::string preview() const {
        if (result.candidates.empty()) return prefix() + raw;
        auto &c = result.candidates.front();
        return prefix() + c.text + raw.substr(c.consumed);
    }
    void select(Candidate word, bool corrected) {
        selected.push_back({raw.substr(0, word.consumed), std::move(word.text), corrected});
        raw.erase(0, word.consumed);
        cursor = raw.size();
    }
    void undo() {
        if (selected.empty()) return;
        raw.insert(0, selected.back().code);
        cursor += selected.back().code.size();
        selected.pop_back();
    }
    size_t previous() const {
        auto it = std::ranges::lower_bound(boundaries, cursor);
        return it == boundaries.begin() ? 0 : *std::prev(it);
    }
    size_t next() const {
        auto it = std::ranges::upper_bound(boundaries, cursor);
        return it == boundaries.end() ? raw.size() : *it;
    }
    // A byte offset into the raw buffer can correspond to two display
    // positions when an implicit space separates syllables.
    std::pair<std::string, size_t> preedit() const {
        std::string text = prefix();
        size_t pos = text.size();
        for (size_t i = 0; i < raw.size(); ++i) {
            if (i && raw[i - 1] != '\'' && std::ranges::binary_search(boundaries, i)) text += ' ';
            if (i == cursor) pos = text.size();
            text += raw[i];
        }
        if (cursor == raw.size()) pos = text.size();
        return {text, pos};
    }
    void moveDisplayCursor(size_t position) {
        size_t converted = charCount(prefix());
        if (position < converted) {
            while (!selected.empty() && charCount(prefix()) > position)
                undo();
            cursor = 0;
            return;
        }
        size_t display = converted;
        cursor = 0;
        while (cursor < raw.size() && display < position) {
            if (cursor && raw[cursor - 1] != '\'' &&
                std::ranges::binary_search(boundaries, cursor)) {
                if (++display == position) break;
            }
            ++display;
            ++cursor;
        }
    }
};

struct State : fcitx::InputContextProperty {
    Composition composition;
    std::string recent;
    std::string context;
    bool doubleQuote = false;
    bool singleQuote = false;
    bool lastDigit = false;
    uint64_t revision = 0;
    std::stop_source stop;
    std::future<Result> pending;
    void cancel() {
        stop.request_stop();
        pending = {};
        ++revision;
    }
    ~State() override { cancel(); }
};
} // namespace nuiro
