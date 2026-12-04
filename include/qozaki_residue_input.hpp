#pragma once
#include "qozaki_residue_codec.hpp"
#include "residue.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <utility>

namespace qozaki {
using exact::cpp_int;
using Rows = std::vector<std::vector<double>>;
using Word = std::uint64_t;

template<class T> T little(std::istream& in) {
    std::array<unsigned char, sizeof(T)> bytes;
    in.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
    T value = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i) value |= T(bytes[i]) << (8*i);
    return value;
}

struct Case {
    Rows a, bt;
    std::vector<Word> references;
};

inline Case read_case(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    const Word m = little<std::uint32_t>(in), n = little<std::uint32_t>(in);
    const Word k = little<std::uint32_t>(in), count = little<std::uint32_t>(in);
    const cpp_int required = 16 + cpp_int(8) * (m + n) * k + 16 * cpp_int(count);
    if (!m || !n || !k || m*n != count || required != std::filesystem::file_size(path))
        throw std::runtime_error("expected nonempty dense product with a reference for every output");
    auto read_rows = [&](Word number) {
        Rows rows(number, std::vector<double>(k));
        for (auto& row : rows)
            for (auto& v : row) v = exact::from_bits(little<Word>(in));
        return rows;
    };
    Case data{read_rows(m), read_rows(n), std::vector<Word>(count)};
    std::vector<bool> seen(count);
    for (Word j = 0; j < count; ++j) {
        const Word index = little<Word>(in);
        if (index >= count || seen[index]) throw std::runtime_error("invalid reference index");
        seen[index] = true;
        data.references[index] = little<Word>(in);
    }
    return data;
}

struct PlanRow {
    residue::Profile profile;
    int bin_width_max = 0;
    int required = 0;
};
inline std::vector<PlanRow> profile(const Rows& rows) {
    std::vector<PlanRow> out;
    std::map<int,int> maxima;
    for (const auto& row : rows) {
        const auto p = residue::profile(row.data(), row.size(), 1);
        const int bin = (p.bits + 31)/32;
        maxima[bin] = std::max(maxima[bin], p.bits);
        out.push_back({p});
    }
    for (auto& r : out) r.bin_width_max = maxima[(r.profile.bits + 31)/32];
    return out;
}

inline Plane generate(const std::vector<double>& row, int scale, int p) {
    Plane plane(row.size());
    for (std::size_t j = 0; j < row.size(); ++j) {
        auto x = exact::decompose(row[j]);
        if (!x.significand) continue;
        int shift = x.exponent - scale;
        auto significand = x.significand;
        if (shift < 0) {
            // The profile removes only common trailing zeroes from each
            // nonzero significand. A binary64 significand has at most 53 bits.
            if (shift < -52) throw std::logic_error("invalid row scale");
            significand /= std::int64_t(1) << -shift;
            shift = 0;
        }
        int r = static_cast<int>(significand % p);
        int power = 2;
        while (shift) {
            if (shift & 1) r = (r * power) % p;
            power = (power * power) % p;
            shift >>= 1;
        }
        if (r > p/2) r -= p;
        if (r < -p/2) r += p;
        plane[j] = static_cast<std::int8_t>(r);
    }
    return plane;
}

struct MatrixPlan {
    std::vector<PlanRow> left, right;
    std::vector<int> counts;
    int max_channels;
};

inline MatrixPlan make_plan(const Case& data) {
    const auto m = data.a.size(), n = data.bt.size(), k = data.a.front().size();
    auto a = profile(data.a), b = profile(data.bt);
    std::vector<int> needs(m*n);
    int max_channels = 0;
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const int count = residue::channels(a[i].bin_width_max, b[j].bin_width_max, k);
            needs[i*n+j] = count;
            a[i].required = std::max(a[i].required, count);
            b[j].required = std::max(b[j].required, count);
            max_channels = std::max(max_channels, count);
        }
    }
    return {std::move(a), std::move(b), std::move(needs), max_channels};
}
} // namespace qozaki
