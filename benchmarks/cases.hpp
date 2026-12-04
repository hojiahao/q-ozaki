#pragma once
#include "exact.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<double>;
using Matrix = std::vector<Vec>;
namespace fs = std::filesystem;

struct Inputs {
    Matrix rows; // A, one row per outer index
    Matrix cols; // B, one column per outer index
};

// Generate the same ordinary/hard row contents for each permutation of a given case.
// Every nonzero has an odd 53-bit significand. A hard row spans exactly 64 extra exponents.
Matrix synthetic_side(int n, int k, int hard, bool scattered, unsigned seed) {
    std::mt19937_64 rng(seed);
    Matrix ordered(n, Vec(k));
    for (int i = 0; i < n; ++i) {
        for (int t = 0; t < k; ++t) {
            std::uint64_t mant = (1ULL << 52) | (rng() & ((1ULL << 52) - 1)) | 1;
            int e = (i < hard && t == i % k) ? -116 : -52;
            double x = std::ldexp(static_cast<double>(mant), e);
            ordered[i][t] = (rng() & 1) ? x : -x;
        }
    }
    if (scattered) {
        Matrix permuted(n);
        for (int i = 0; i < n; ++i) permuted[(17 * i) % n] = std::move(ordered[i]);
        return permuted; // n is a power of two
    }
    return ordered;
}

Matrix load_matrix(const fs::path& path) {
    std::ifstream in(path);
    std::size_t m, k;
    if (!(in >> m >> k) || !m || !k) throw std::runtime_error("invalid dimensions: " + path.string());
    Matrix a(m, Vec(k));
    std::string token;
    for (auto& row : a) for (auto& x : row) {
        if (!(in >> token)) throw std::runtime_error("missing matrix entry");
        // strtod may flag a representable subnormal as underflow. Its finite
        // binary64 result is exactly what the matrix text format needs.
        char* end = nullptr;
        x = std::strtod(token.c_str(), &end);
        if (end != token.c_str() + token.size() || !std::isfinite(x))
            throw std::runtime_error("invalid entry");
    }
    if (in >> token) throw std::runtime_error("trailing matrix data");
    return a;
}

Inputs edge_cases() {
    const double d = std::numeric_limits<double>::denorm_min(), hi = std::numeric_limits<double>::max();
    const double tiny = std::ldexp(1.0,-60), half = std::ldexp(1.0,-53);
    Matrix a = {{1, tiny, 0}, {1, tiny, -1}, {d, 0, 0}, {-d, 0, 0},
                {1, half, d}, {1, half, -d}, {hi, -hi, d}, {hi, 0, 0},
                {std::nextafter(1.,2.), half, 0}, {0, -0., 0}};
    Matrix b = {{0,1,0}, {1,1,1}, {1,1,0}, {0.5,0,0}, {1.5,0,0},
                {hi,hi,1}, {2,0,0}, {-2,0,0}, {0,0,0}};
    return {a,b};
}
