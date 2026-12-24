#include "catalog.h"
#include "model.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <unordered_set>

namespace nuiro {
namespace fs = std::filesystem;

ModelFile describe(const fs::path &path) {
    ModelFile file;
    file.path = path;
    file.name = file.id = path.stem().string();
    std::error_code ec;
    file.modified = fs::last_write_time(path, ec);
    // A model package may supply a display name and a recommended history
    // window. An unaccompanied GGUF works with its own filename.
    auto sidecar = path;
    std::ifstream input(sidecar.replace_extension(".conf"));
    std::string line;
    while (std::getline(input, line)) {
        if (line.ends_with('\r')) line.pop_back();
        auto pos = line.find('=');
        if (pos == line.npos || pos + 1 == line.size()) continue;
        auto key = line.substr(0, pos);
        auto value = line.substr(pos + 1);
        if (key == "Name") file.name = value;
        if (key == "ContextLength") {
            size_t count;
            auto end = value.data() + value.size();
            auto [ptr, error] = std::from_chars(value.data(), end, count);
            if (error == std::errc{} && ptr == end && count <= 128) file.contextLength = count;
        }
    }
    return file;
}

std::vector<ModelFile> discover(std::span<const fs::path> dataDirs) {
    std::vector<ModelFile> files;
    std::unordered_set<std::string> seen;
    for (auto &base : dataDirs) {
        auto first = files.size();
        std::error_code ec;
        auto dir = base / "nuiro/models";
        for (fs::directory_iterator it(dir, ec), end; it != end && !ec; it.increment(ec)) {
            auto path = it->path();
            std::error_code status;
            if (path.extension() != ".gguf" || !it->is_regular_file(status)) continue;
            auto file = describe(path);
            if (file.id.empty() || file.id.starts_with('.') || seen.contains(file.id)) continue;
            if (!Model::supports(file)) continue;
            seen.insert(file.id);
            files.push_back(std::move(file));
        }
        // Preserve Fcitx's user-before-system search order.
        std::sort(files.begin() + first, files.end(),
                  [](const ModelFile &a, const ModelFile &b) { return a.id < b.id; });
    }
    return files;
}
} // namespace nuiro
