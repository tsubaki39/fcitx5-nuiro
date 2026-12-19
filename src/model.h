#pragma once

#include "catalog.h"

#include <memory>
#include <string>
#include <string_view>

namespace nuiro {
// Each state is the distribution after one prefix. Siblings can be
// evaluated together and share the KV rows of all their ancestors.
class Model {
  public:
    static bool supports(const ModelFile &file);
    explicit Model(const std::string &path, int threads);
    explicit Model(const ModelFile &file, int threads);
    size_t vocabularySize() const;
    size_t contextLength() const;
    size_t searchCapacity() const;
    ~Model();
    int begin(std::string_view context, size_t reserve);
    int token(std::string_view character) const;
    int append(int state, int token);
    void evaluate();
    float logProbability(int state, int token) const;
    int layers() const;
    size_t evaluated() const;
    void clear();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace nuiro
