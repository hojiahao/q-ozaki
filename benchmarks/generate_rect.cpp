#include "cases.hpp"

#include <set>

using u32 = std::uint32_t;
using u64 = std::uint64_t;

Matrix gaussian_side(u32 count, u32 k, bool is_b, bool rowscaled, u64 seed) {
    std::mt19937_64 normal_rng(seed ^ (is_b ? 0xd585836401722a69ULL : 0x2e5aa1fc234f560bULL));
    std::mt19937_64 scale_rng(seed ^ (is_b ? 0x915ccfea04894a7eULL : 0xf18f614aa5ff30b7ULL));
    std::normal_distribution<double> normal;
    std::uniform_int_distribution<int> exponent(-20, 19);
    std::vector<double> scales(is_b ? k : count, 1);
    if (rowscaled)
        for (auto& scale : scales) scale = std::ldexp(1.0, exponent(scale_rng));
    Matrix result(count, Vec(k));
    for (u32 i = 0; i < count; ++i)
        for (u32 h = 0; h < k; ++h)
            result[i][h] = normal(normal_rng) * scales[is_b ? h : i];
    return result;
}

template<class T>
void append(std::ostream& output, T value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void generate(const fs::path& path, const std::string& mode, u32 m, u32 n, u32 k,
              u32 seed, u32 references) {
    if (!m || !n || !k || !references || references > u64(m) * n)
        throw std::invalid_argument("invalid dimensions or sample count");
    if (mode != "rowscaled" && mode != "plain" && mode != "sparsehard")
        throw std::invalid_argument("unknown input distribution");
    if (mode == "sparsehard" && (std::gcd(m, 17u) != 1 || std::gcd(n, 17u) != 1))
        throw std::invalid_argument("hard row permutation requires dimensions coprime to 17");
    if (fs::exists(path)) throw std::runtime_error("output already exists");
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    auto side = [&](u32 count, bool is_b) {
        if (mode == "sparsehard")
            return synthetic_side(count, k, count / 16, true,
                                  seed ^ (is_b ? 0xdef87597u : 0x73289ab1u));
        return gaussian_side(count, k, is_b, mode == "rowscaled", seed);
    };
    Matrix a = side(m, false), bt = side(n, true);
    auto part = fs::path(path.string() + ".part");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(part, std::ios::binary);
    for (auto x : {m, n, k, references}) append(out, x);
    for (const auto* operand : {&a, &bt})
        for (const auto& v : *operand)
            out.write(reinterpret_cast<const char*>(v.data()), sizeof(double) * k);
    std::set<u64> coordinates;
    std::mt19937_64 reference_rng(seed ^ 0xc5aefa2f969bfc0bULL);
    std::uniform_int_distribution<u64> coordinate(0, u64(m)*n - 1);
    while (coordinates.size() < references) coordinates.insert(coordinate(reference_rng));
    for (auto idx : coordinates) {
        append(out, idx);
        append(out, exact::bits(exact::dot(a[idx / n], bt[idx % n])));
    }
    out.close();
    fs::rename(part, path);
}

u32 number(const char* s) {
    const auto x = std::stoull(s);
    if (x > std::numeric_limits<int>::max()) throw std::out_of_range("integer exceeds supported range");
    return static_cast<u32>(x);
}

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "usage: generate_rect output.bin rowscaled|sparsehard|plain m n k seed samples\n";
        return 1;
    }
    try {
        generate(argv[1], argv[2], number(argv[3]), number(argv[4]), number(argv[5]),
                 number(argv[6]), number(argv[7]));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
