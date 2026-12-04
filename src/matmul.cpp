#include "matmul.hpp"
#include "residue.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>

namespace ozaki {
namespace {

std::size_t area(std::size_t rows, std::size_t columns) {
    if (columns && rows > std::numeric_limits<std::size_t>::max() / columns)
        throw std::length_error("matrix shape exceeds the address space");
    return rows * columns;
}

struct Group {
    int max_bits = 0;
    std::vector<std::size_t> indices;
};

struct Operand {
    std::vector<residue::Row> vectors;
    std::map<unsigned, Group> groups;
};

Operand prepare(const std::vector<double>& data, std::size_t count,
                std::size_t k, std::size_t between, std::size_t stride,
                unsigned bin_width) {
    Operand side;
    side.vectors.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        const int bits = residue::width(data.data() + between * i, k, stride);
        const unsigned bucket = bin_width && bits > 0
            ? 1 + (static_cast<unsigned>(bits) - 1) / bin_width : 0;
        auto& group = side.groups[bucket];
        group.max_bits = std::max(group.max_bits, bits);
        group.indices.push_back(i);
    }
    return side;
}

// A row can meet several column groups. Encode it once up to the largest
// finite CRT length it needs. The exact fallback uses the stored integers.
void encode_planes(Operand& side, const Operand& other,
                   const std::vector<double>& data,
                   std::size_t k, std::size_t between, std::size_t stride) {
    for (const auto& entry : side.groups) {
        const auto& group = entry.second;
        int max_count = 0;
        for (const auto& peer : other.groups)
            max_count = std::max(max_count, residue::channels(group.max_bits, peer.second.max_bits, k));
        for (auto index : group.indices)
            side.vectors[index] = residue::encode(data.data() + between * index, k, stride, max_count);
    }
}

}  // namespace

std::vector<double> matmul(const std::vector<double>& a, const std::vector<double>& b,
                           std::size_t m, std::size_t n, std::size_t k, unsigned bin_width) {
    if (a.size() != area(m, k) || b.size() != area(k, n))
        throw std::invalid_argument("row-major operands do not match the matrix shape");
    std::vector<double> output(area(m, n), 0.0);
    if (output.empty() || k == 0) return output;

    auto left = prepare(a, m, k, k, 1, bin_width);
    auto right = prepare(b, n, k, 1, n, bin_width);
    encode_planes(left, right, a, k, k, 1);
    encode_planes(right, left, b, k, 1, n);
    for (const auto& rows : left.groups) {
        for (const auto& cols : right.groups) {
            int count = residue::channels(rows.second.max_bits, cols.second.max_bits, k);
            for (auto i : rows.second.indices)
                for (auto j : cols.second.indices)
                    output[i*n+j] = residue::dot(left.vectors[i], right.vectors[j], count);
        }
    }
    return output;
}

}  // namespace ozaki
