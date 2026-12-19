#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace nuiro {
struct ModelFile {
    std::filesystem::path path;
    std::string id;
    std::string name;
    size_t contextLength = 40;
    std::filesystem::file_time_type modified;
    bool operator==(const ModelFile &) const = default;
};

ModelFile describe(const std::filesystem::path &path);
std::vector<ModelFile> discover(std::span<const std::filesystem::path> dataDirs);
} // namespace nuiro
