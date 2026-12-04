#include "residue.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using exact::cpp_int;
using U64 = std::uint64_t;

template<class UInt>
UInt read_le(std::istream& in) {
    unsigned char bytes[sizeof(UInt)];
    in.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    UInt value = 0;
    for (std::size_t i = 0; i < sizeof(bytes); ++i)
        value |= UInt(bytes[i]) << (8 * i);
    return value;
}

cpp_int ceil_norm(const cpp_int& sum_of_squares) {
    cpp_int root = sqrt(sum_of_squares);
    if (root * root < sum_of_squares) ++root;
    return root;
}

struct Vector {
    residue::Row row;
    int shift;
    std::vector<std::int8_t> head;
    cpp_int norm, head_norm, tail_norm;
};

std::vector<Vector> read_vectors(std::istream& in, U64 count, U64 k) {
    std::vector<Vector> vectors;
    std::vector<double> values(k);
    for (U64 i = 0; i < count; ++i) {
        for (auto& x : values) x = exact::from_bits(read_le<U64>(in));
        auto row = residue::encode(values.data(), k, 1, -1);
        int shift = std::max(row.bits - 7, 0);
        std::vector<std::int8_t> codes(k);
        cpp_int square = 0, head_square = 0, tail_square = 0;
        for (U64 t = 0; t < k; ++t) {
            const cpp_int& x = row.integers[t];
            cpp_int code = boost::multiprecision::abs(x) >> shift;
            if (x < 0) code = -code;
            codes[t] = code.convert_to<std::int8_t>();
            cpp_int head = code << shift;
            cpp_int tail = x - head;
            square += x * x;
            head_square += head * head;
            tail_square += tail * tail;
        }
        vectors.push_back({std::move(row), shift, std::move(codes),
                           ceil_norm(square), ceil_norm(head_square), ceil_norm(tail_square)});
    }
    return vectors;
}

struct Interval { cpp_int lo, hi; };

cpp_int positive_mod(cpp_int value, const cpp_int& p) {
    value %= p;
    if (value < 0) value += p;
    return value;
}

std::uint64_t rounded(const cpp_int& z, int scale) {
    return exact::bits(exact::round_binary(z, scale));
}

// Intersect the closed interval with the congruence class. Rounding is
// monotone, so equal endpoint bit patterns certify every candidate.
std::optional<U64> certified_bits(const Interval& range, const cpp_int& r,
                                  const cpp_int& p, int scale) {
    cpp_int first = range.lo + positive_mod(r - range.lo, p);
    cpp_int last = range.hi - positive_mod(range.hi - r, p);
    if (first > last) throw std::runtime_error("empty congruence class within certificate");
    auto lower = rounded(first, scale);
    if (lower == rounded(last, scale)) return lower;
    return std::nullopt;
}

unsigned count_for_span(const Interval& range) {
    const auto& products = residue::moduli().product;
    auto it = std::upper_bound(products.begin(), products.end(), cpp_int(range.hi - range.lo));
    if (it == products.end()) throw std::runtime_error("interval wider than available CRT basis");
    return static_cast<unsigned>(it - products.begin());
}

struct Counts { unsigned norm = 0, head = 0, norm_stop = 0, head_stop = 0; };

Counts audit(const Vector& x, const Vector& y, U64 expected) {
    const auto& a = x.row;
    const auto& b = y.row;
    const auto k = a.integers.size();
    const int scale = a.scale + b.scale;
    cpp_int truth = 0;
    std::int32_t head_dot = 0; // K * 127^2 was checked before reading the input.
    for (std::size_t t = 0; t < k; ++t) {
        truth += a.integers[t] * b.integers[t];
        head_dot += int(x.head[t]) * int(y.head[t]);
    }
    if (rounded(truth, scale) != expected)
        throw std::runtime_error("exact integer dot disagrees with archived binary64 bits");

    const cpp_int width_radius = k * ((cpp_int(1) << a.bits) - 1) * ((cpp_int(1) << b.bits) - 1);
    const cpp_int norm_radius = std::min(width_radius, cpp_int(x.norm * y.norm));
    const Interval norm{-norm_radius, norm_radius};
    const cpp_int center = cpp_int(head_dot) << (x.shift + y.shift);
    const cpp_int error = std::min(cpp_int(x.tail_norm * y.norm + x.head_norm * y.tail_norm),
                                   cpp_int(x.norm * y.tail_norm + x.tail_norm * y.head_norm));
    const Interval head{std::max(norm.lo, cpp_int(center - error)),
                        std::min(norm.hi, cpp_int(center + error))};
    if (truth < head.lo || truth > head.hi)
        throw std::runtime_error("exact integer dot outside certified interval");

    Counts counts{count_for_span(norm), count_for_span(head), 0, 0};
    const auto& basis = residue::moduli();
    bool norm_done = false, head_done = false;
    cpp_int r = 0;
    for (unsigned q = 0; q <= counts.norm; ++q) {
        auto check = [&](const Interval& range, bool& done, unsigned& first_count) {
            if (done) return;
            auto bits = certified_bits(range, r, basis.product[q], scale);
            if (bits) {
                if (*bits != expected) throw std::runtime_error("certified bits disagree with archive");
                done = true;
                first_count = q;
            }
        };
        check(norm, norm_done, counts.norm_stop);
        check(head, head_done, counts.head_stop);
        if (norm_done && head_done) return counts;
        if (q < counts.norm) {
            const int p = basis.prime[q];
            const int measured = residue::residue_dot(a.planes[q], b.planes[q], p);
            const int prior = static_cast<int>(r % p);
            const int correction = ((measured - prior + p) * basis.inverse[q]) % p;
            r += basis.product[q] * correction;
        }
    }
    throw std::runtime_error("closed interval failed to certify a uniquely recoverable dot");
}

U64 pad(U64 x, U64 multiple) { return (x + multiple - 1) / multiple * multiple; }

U64 replay(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    const U64 m = read_le<std::uint32_t>(in), n = read_le<std::uint32_t>(in);
    const U64 k = read_le<std::uint32_t>(in), references = read_le<std::uint32_t>(in);
    const U64 size = std::filesystem::file_size(path);
    const cpp_int expected_bytes = 16 + cpp_int(m + n) * k * 8 + 16 * references;
    if (!m || !n || !k || m * n != references || size != expected_bytes)
        throw std::runtime_error("expected finite dense inputs with a reference for every output");
    if (k * 127 * 127 > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error("inner dimension exceeds the INT32 head-product bound");
    const auto a = read_vectors(in, m, k);
    const auto b = read_vectors(in, n, k);
    Counts worst;
    std::vector<bool> seen(references, false);
    for (U64 i = 0; i < references; ++i) {
        const U64 index = read_le<U64>(in);
        const U64 reference = read_le<U64>(in);
        if (index >= references || seen[index]) throw std::runtime_error("bad reference index");
        seen[index] = true;
        try {
            const Counts point = audit(a[index / n], b[index % n], reference);
            worst.norm = std::max(worst.norm, point.norm);
            worst.head = std::max(worst.head, point.head);
            worst.norm_stop = std::max(worst.norm_stop, point.norm_stop);
            worst.head_stop = std::max(worst.head_stop, point.head_stop);
        } catch (const std::exception& e) {
            throw std::runtime_error("output " + std::to_string(index) + ": " + e.what());
        }
    }
    auto nonzero = [](const Vector& v) { return v.row.bits > 0; };
    const U64 live_a = std::count_if(a.begin(), a.end(), nonzero);
    const U64 live_b = std::count_if(b.begin(), b.end(), nonzero);
    const cpp_int plane_macs = cpp_int(pad(m,16)) * pad(n,16) * pad(k,32);
    const cpp_int head_macs = cpp_int(pad(live_a,16)) * pad(live_b,16) * pad(k,32);
    const int head_products = (live_a && live_b) ? 1 : 0;
    std::cout << path.filename().string() << ',' << m << ',' << n << ',' << k << ',' << references
              << ',' << worst.norm << ',' << head_products << ',' << worst.head
              << ',' << worst.norm_stop << ',' << worst.head_stop << ',' << plane_macs * worst.norm
              << ',' << plane_macs * worst.head + head_macs << '\n';
    return references;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: residue_replay INPUT.bin [INPUT.bin ...]\n";
        return 2;
    }
    std::cout << "input,m,n,k,checked,norm_channels,head_products,head_residue_channels,"
                 "norm_round_stop,head_residue_round_stop,norm_padded_macs,head_total_padded_macs\n";
    U64 total = 0;
    for (int i = 1; i < argc; ++i) {
        try { total += replay(argv[i]); }
        catch (const std::exception& e) {
            std::cerr << argv[i] << ": " << e.what() << '\n';
            return 1;
        }
    }
    std::cerr << "Verified " << total << " outputs against stored binary64 bit patterns.\n";
    return 0;
}
