#pragma once

#include "lexicon.h"
#include "model.h"
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace nuiro {
struct Candidate {
    std::string text;
    size_t consumed;
    bool learned = false;
};

struct Result {
    std::vector<Candidate> candidates;
    std::vector<size_t> boundaries;
    bool incomplete = false;
    bool mixed = false;
};

inline constexpr int maxBeamWidth = 8;

struct SearchOptions {
    int beam = maxBeamWidth;
    int sentences = 2;
    bool domain = true;
    std::stop_token stop;
    int pageSize = 7;
};

class Decoder {
  public:
    Decoder(const Lexicon &lexicon, Model &model) : lexicon_(lexicon), model_(model) {}
    Result decode(std::string_view raw, std::string_view context, SearchOptions options = {});

  private:
    Result pinyin(std::string_view raw, std::string_view context, SearchOptions options,
                  const Spelling &graph);
    Result mixed(std::string_view raw, std::string_view context, SearchOptions options,
                 Literal word);
    const Lexicon &lexicon_;
    Model &model_;
};
} // namespace nuiro
