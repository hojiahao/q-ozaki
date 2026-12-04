// Reconstruct every entry of the captured kernel products for the downstream CPU audit.
#include "residue.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using boost::multiprecision::int128_t;
using boost::multiprecision::int256_t;
namespace fs = std::filesystem;

template <typename T> T read_value(std::istream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}

struct Vector {
    std::vector<int128_t> z;
    int exponent;
    unsigned width;
};

std::vector<Vector> read_side(std::istream& in, std::uint32_t rows, std::uint32_t k) {
    std::vector<Vector> result;
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::vector<double> values(k);
        in.read(reinterpret_cast<char*>(values.data()), k * sizeof(double));
        const auto row = residue::encode(values.data(), k, 1, -1);
        if (row.bits > 127) throw std::range_error("capture needs wider input integers");
        Vector vec{{}, row.scale, static_cast<unsigned>(row.bits)};
        for (const auto& v : row.integers) vec.z.push_back(v.convert_to<int128_t>());
        result.push_back(std::move(vec));
    }
    return result;
}

void reference(const fs::path& path, const fs::path& output_directory) {
    const unsigned endian_check = 1;
    if (!*reinterpret_cast<const unsigned char*>(&endian_check))
        throw std::runtime_error("little-endian host required");
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    const auto m = read_value<std::uint32_t>(in), n = read_value<std::uint32_t>(in);
    const auto k = read_value<std::uint32_t>(in), references = read_value<std::uint32_t>(in);
    const auto a = read_side(in, m, k), b = read_side(in, n, k);
    const auto width = [](const auto& rows) {
        unsigned largest = 0;
        for (const auto& row : rows) largest = std::max(largest, row.width);
        return largest;
    };
    unsigned k_bits = 0;
    for (auto inner = k; inner; inner >>= 1) ++k_bits;
    if (!m || !n || !k || width(a) + width(b) + k_bits > 255)
        throw std::range_error("capture exceeds the exact accumulator range");

    bool symmetric = m == n;
    for (unsigned i = 0; symmetric && i < m; ++i)
        symmetric = a[i].exponent == b[i].exponent && a[i].z == b[i].z;
    std::vector<double> output(std::size_t(m) * n);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = symmetric ? i : 0; j < n; ++j) {
            int256_t sum = 0;
            for (std::size_t t = 0; t < k; ++t)
                sum += int256_t(a[i].z[t]) * b[j].z[t];
            const auto value = exact::round_binary(exact::cpp_int(sum), a[i].exponent + b[j].exponent);
            output[i * n + j] = value;
            if (symmetric) output[j * n + i] = value;
        }
    }
    for (unsigned r = 0; r < references; ++r) {
        const auto index = read_value<std::uint64_t>(in);
        const auto expected = read_value<std::uint64_t>(in);
        if (index >= output.size() || exact::bits(output[index]) != expected)
            throw std::runtime_error("independent Python rational witness differs");
    }
    std::ofstream file(output_directory / (path.stem().string() + ".f64"), std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(double));
    std::cout << path.stem().string() << ',' << m << ',' << n << ',' << k << ','
              << width(a) << ',' << width(b) << ',' << references << ',' << output.size() << '\n';
}

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    try {
        fs::create_directories(argv[1]);
        std::cout << "case,m,n,k,left_max_bits,right_max_bits,checked_witnesses,entries\n";
        for (int i = 2; i < argc; ++i) reference(argv[i], argv[1]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
