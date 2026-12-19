#pragma once

#include <string>
#include <string_view>

namespace nuiro {
inline std::string_view popChar(std::string_view &s) {
    size_t n = 1;
    while (n < s.size() && (s[n] & 0xc0) == 0x80) {
        ++n;
    }
    auto c = s.substr(0, n);
    s.remove_prefix(c.size());
    return c;
}

inline std::string_view tail(std::string_view s, size_t count) {
    auto i = s.size();
    while (i && count) {
        if ((s[--i] & 0xc0) != 0x80) {
            --count;
        }
    }
    return s.substr(i);
}

inline size_t charCount(std::string_view s) {
    size_t n = 0;
    while (!s.empty()) {
        popChar(s);
        ++n;
    }
    return n;
}
} // namespace nuiro
