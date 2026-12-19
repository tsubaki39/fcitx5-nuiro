#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace nuiro {
struct Literal {
    size_t start;
    size_t end;
    std::string text;
    bool explicitCase;
};

class LatinWords {
  public:
    explicit LatinWords(std::string_view names);
    std::optional<Literal> find(std::string_view input) const;

  private:
    std::map<std::string, std::string, std::less<>> words_;
    size_t longest_ = 0;
};
} // namespace nuiro
