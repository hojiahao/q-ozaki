// Generates one paired input for the Linux GPU benchmark's binary case format.
#include "../benchmarks/cases.hpp"

#include <charconv>
#include <limits>
#include <string_view>
#include <unistd.h>

namespace {
int integer(std::string_view value) {
    int result{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || result < 0)
        throw std::invalid_argument("expected a nonnegative integer");
    return result;
}

template<class T>
void write_word(std::ostream& stream, T value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void generate(const fs::path& output, int m, int n, int k, int wide_rows,
              int wide_columns, bool scattered, unsigned seed, int samples) {
    const auto entries = std::uint64_t(m) * n;
    if (!m || !n || k < 2 || wide_rows > m || wide_columns > n ||
        !samples || std::uint64_t(samples) > entries)
        throw std::invalid_argument("invalid shape, wide-index counts, or reference count");
    if (scattered && (std::gcd(m, 17) != 1 || std::gcd(n, 17) != 1 ||
        std::max(m, n) > std::numeric_limits<int>::max()/17))
        throw std::invalid_argument("scattered layout requires a valid stride-17 permutation");
    if (fs::exists(output)) throw std::runtime_error("output already exists");
    const std::uint32_t byte_order = 1;
    if (*reinterpret_cast<const unsigned char*>(&byte_order) != 1)
        throw std::runtime_error("the archived format requires a little-endian host");
    const auto a = synthetic_side(m, k, wide_rows, scattered, seed ^ 0x73289ab1u);
    const auto bt = synthetic_side(n, k, wide_columns, scattered, seed ^ 0xdef87597u);
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
    std::string pattern = output.string() + ".partial.XXXXXX";
    const int descriptor = mkstemp(pattern.data());
    if (descriptor < 0) throw std::runtime_error("cannot create temporary case file");
    close(descriptor);
    try {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(pattern, std::ios::binary);
        for (auto v : {m, n, k, samples}) write_word(out, std::uint32_t(v));
        for (const auto* operand : {&a, &bt})
            for (const auto& row : *operand)
                out.write(reinterpret_cast<const char*>(row.data()), std::streamsize(k)*sizeof(double));
        // One evenly spaced index per sample stratum. Include the first index of each stratum.
        const auto stride = entries / samples;
        const auto remainder = entries % samples;
        for (int i = 0; i < samples; ++i) {
            const auto index = stride*i + remainder*std::uint64_t(i)/samples;
            write_word(out, index);
            write_word(out, exact::bits(exact::dot(a[index/n], bt[index%n])));
        }
        out.close();
        fs::create_hard_link(pattern, output);  // atomically publish; never replace a prior case
    } catch (...) {
        std::error_code ignored;
        fs::remove(pattern, ignored);
        throw;
    }
    fs::remove(pattern);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 10) {
        std::cerr << "usage: generate_width_sweep output.bin M N K wide_rows wide_cols "
                     "clustered|scattered seed samples\n";
        return 1;
    }
    try {
        const std::string_view layout(argv[7]);
        if (layout != "clustered" && layout != "scattered")
            throw std::invalid_argument("unknown layout");
        generate(argv[1], integer(argv[2]), integer(argv[3]), integer(argv[4]),
                 integer(argv[5]), integer(argv[6]), layout == "scattered",
                 integer(argv[8]), integer(argv[9]));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
