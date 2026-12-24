#pragma once

#include "decoder.h"
#include <filesystem>
#include <string>
#include <vector>

namespace nuiro {
class History {
  public:
    explicit History(std::filesystem::path path);
    void promote(std::string_view code, std::vector<Candidate> &items) const;
    void remember(std::string code, std::string text, bool pin = false);
    void forget(std::string_view code, std::string_view text);
    bool contains(std::string_view code, std::string_view text) const;
    bool save();

  private:
    struct Entry {
        std::string code;
        std::string text;
        bool pinned;
    };
    std::vector<Entry> entries_;
    std::filesystem::path path_;
    bool dirty_ = false;
};
} // namespace nuiro
