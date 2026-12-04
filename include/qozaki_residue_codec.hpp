#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace qozaki {
using Bytes = std::vector<std::uint8_t>;
using Plane = std::vector<std::int8_t>;
constexpr std::size_t tile_length = 64;

struct CodecStats {
    std::size_t main_bytes = 0;
    std::size_t correction_bytes = 0;
    std::size_t metadata_bytes = 0; // Mode tags and sparse position masks
    std::size_t tiles = 0;
    std::size_t corrected_tiles = 0;
    std::size_t corrected_values = 0;
};

inline unsigned nibble(const std::uint8_t* bytes, std::size_t index) {
    return (bytes[index / 2] >> (4 * (index % 2))) & 15;
}

inline void append_nibbles(Bytes& output, const Bytes& values) {
    for (std::size_t i = 0; i < values.size(); i += 2) {
        unsigned byte = values[i];
        if (i + 1 < values.size()) byte |= unsigned(values[i + 1]) << 4;
        output.push_back(static_cast<std::uint8_t>(byte));
    }
}

// One stream per plane. The signed residue is zigzag encoded. Low nibbles
// suffice when all high nibbles vanish; otherwise high nibbles are lossless.
inline Bytes pack(const Plane& plane, CodecStats& stats) {
    Bytes out;
    for (std::size_t start = 0; start < plane.size(); start += tile_length) {
        const auto n = std::min(tile_length, plane.size() - start);
        Bytes low, high, exceptions, bitmap((n + 7) / 8);
        for (std::size_t j = 0; j < n; ++j) {
            const int r = plane[start + j];
            const unsigned z = r < 0 ? -2*r - 1 : 2*r;
            low.push_back(z & 15);
            high.push_back(z >> 4);
            if (high.back()) {
                exceptions.push_back(high.back());
                bitmap[j / 8] |= 1U << (j % 8);
            }
        }
        const auto nibble_bytes = (n + 1) / 2;
        const auto exception_bytes = (exceptions.size() + 1) / 2;
        unsigned mode = 0;
        if (!exceptions.empty()) mode = bitmap.size() + exception_bytes < nibble_bytes ? 1 : 2;
        out.push_back(mode);
        append_nibbles(out, low);
        stats.main_bytes += nibble_bytes;
        ++stats.metadata_bytes;
        ++stats.tiles;
        stats.corrected_values += exceptions.size();
        if (mode) ++stats.corrected_tiles;
        if (mode == 1) {
            out.insert(out.end(), bitmap.begin(), bitmap.end());
            stats.metadata_bytes += bitmap.size();
            append_nibbles(out, exceptions);
            stats.correction_bytes += exception_bytes;
        } else if (mode == 2) {
            append_nibbles(out, high);
            stats.correction_bytes += nibble_bytes;
        }
    }
    return out;
}

inline Plane unpack(const Bytes& stream, std::size_t length) {
    Plane result(length);
    std::size_t offset = 0;
    auto take = [&](std::size_t count) -> const std::uint8_t* {
        if (count > stream.size() - offset) throw std::runtime_error("truncated residue stream");
        auto p = stream.data() + offset;
        offset += count;
        return p;
    };
    for (std::size_t start = 0; start < length; start += tile_length) {
        const auto n = std::min(tile_length, length - start);
        const unsigned mode = *take(1);
        if (mode > 2) throw std::runtime_error("invalid residue tile mode");
        const auto* low = take((n + 1) / 2);
        const auto* bitmap = mode == 1 ? take((n + 7) / 8) : nullptr;
        std::size_t high_count = mode == 2 ? n : 0;
        if (bitmap) {
            for (std::size_t j = 0; j < n; ++j) high_count += (bitmap[j / 8] >> (j % 8)) & 1;
        }
        const auto* high = take((high_count + 1) / 2);
        std::size_t next = 0;
        for (std::size_t j = 0; j < n; ++j) {
            int z = nibble(low, j);
            if (mode == 2 || (bitmap && (bitmap[j / 8] & (1U << (j % 8)))))
                z |= nibble(high, next++) << 4;
            result[start + j] = (z & 1) ? -(z / 2) - 1 : z / 2;
        }
    }
    if (offset != stream.size()) throw std::runtime_error("trailing residue bytes");
    return result;
}
} // namespace qozaki
