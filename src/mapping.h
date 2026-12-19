#pragma once

#include <cstddef>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nuiro {
class Mapping {
  public:
    explicit Mapping(const std::string &path) {
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd == -1) throw std::runtime_error("Cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
            size_ = st.st_size;
            data_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        }
        close(fd);
        if (data_ == MAP_FAILED) throw std::runtime_error("Cannot map " + path);
    }

    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    ~Mapping() { munmap(data_, size_); }
    std::byte *data() const { return static_cast<std::byte *>(data_); }
    size_t size() const { return size_; }

  private:
    void *data_ = MAP_FAILED;
    size_t size_ = 0;
};
} // namespace nuiro
