#ifndef OZAKI_LOCAL_RESIDUE_HPP
#define OZAKI_LOCAL_RESIDUE_HPP

#include "exact.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace residue {
using boost::multiprecision::cpp_int;

// Ascending products of distinct small primes. The largest centered residue
// has magnitude 125, so each simulated matrix multiply accepts signed INT8.
struct Moduli {
    std::vector<int> prime;
    std::vector<int> inverse;
    std::vector<cpp_int> product{1};

    Moduli() {
        for (int p = 251; p >= 2; --p) {
            bool is_prime = true;
            for (int d = 2; d * d <= p; ++d) {
                if (p % d == 0) { is_prime = false; break; }
            }
            if (!is_prime) continue;
            const int prefix_mod = static_cast<int>(product.back() % p);
            int inv = 1;
            while ((inv * prefix_mod) % p != 1) ++inv;
            prime.push_back(p);
            inverse.push_back(inv);
            cpp_int next = product.back() * p;
            product.push_back(std::move(next));
        }
    }
};

inline const Moduli& moduli() {
    static const Moduli values;
    return values;
}
inline int max_channels() { return static_cast<int>(moduli().prime.size()); }

struct Profile {
    int bits;
    int scale;
};
inline Profile profile(const double* x, std::size_t k, std::size_t stride) {
    int lo = std::numeric_limits<int>::max();
    int hi = std::numeric_limits<int>::min();
    for (std::size_t i = 0; i < k; ++i) {
        const auto value = exact::decompose(x[i * stride]);
        if (value.significand == 0) continue;
        const auto mag = static_cast<unsigned long long>(value.significand < 0 ?
            -value.significand : value.significand);
        const int top = std::numeric_limits<unsigned long long>::digits - 1 - __builtin_clzll(mag);
        hi = std::max(hi, value.exponent + top);
        lo = std::min(lo, value.exponent + __builtin_ctzll(mag));
    }
    if (hi < lo) return {0, 0};
    return {hi - lo + 1, lo};
}
inline int width(const double* x, std::size_t k, std::size_t stride = 1) {
    return profile(x, k, stride).bits;
}

// A row is represented as signed integers times 2^scale. Row/column scales
// are independent. Strictly exceeding twice the absolute bound distinguishes
// both signs in centered CRT, including when products cancel.
inline int channels(int wa, int wb, std::size_t k) {
    if (wa < 0 || wb < 0 || wa > 2098 || wb > 2098)
        throw std::invalid_argument("width outside finite binary64 range");
    if (wa == 0 || wb == 0 || k == 0) return 0;
    const cpp_int bound = 2 * cpp_int(k) * ((cpp_int(1) << wa) - 1) * ((cpp_int(1) << wb) - 1);
    const auto& products = moduli().product;
    const auto limit = std::upper_bound(products.begin(), products.end(), bound);
    return limit == products.end() ? -1 : static_cast<int>(limit - products.begin());
}

struct Row {
    int bits;
    int scale;
    std::vector<cpp_int> integers;
    std::vector<std::vector<std::int8_t>> planes;
};

inline Row encode(const double* x, std::size_t k, std::size_t stride, int max_count) {
    if (max_count < -1 || max_count > max_channels())
        throw std::invalid_argument("invalid number of encoded channels");
    if (max_count == -1) max_count = max_channels();
    const auto p = profile(x, k, stride);
    Row encoded{p.bits, p.scale, std::vector<cpp_int>(k), {}};
    if (p.bits == 0) return encoded;
    for (std::size_t i = 0; i < k; ++i) {
        const auto value = exact::decompose(x[i * stride]);
        if (!value.significand) continue;
        const int shift = value.exponent - p.scale;
        cpp_int integer = value.significand;
        if (shift >= 0) integer <<= shift;
        else integer >>= -shift;  // Every discarded bit is zero by construction.
        encoded.integers[i] = std::move(integer);
    }
    for (int c = 0; c < max_count; ++c) {
        const int prime = moduli().prime[c];
        auto& plane = encoded.planes.emplace_back(k);
        for (std::size_t i = 0; i < k; ++i) {
            int r = static_cast<int>(encoded.integers[i] % prime);
            if (r > prime / 2) r -= prime;
            if (r < -prime / 2) r += prime;
            plane[i] = static_cast<std::int8_t>(r);
        }
    }
    return encoded;
}

inline int residue_dot(const std::vector<std::int8_t>& a, const std::vector<std::int8_t>& b, int prime) {
    // 131072 * 125^2 < INT32_MAX. Reduce between slabs, so any K fits.
    constexpr std::size_t slab = 131072;
    int r = 0;
    for (std::size_t start = 0; start < a.size(); ) {
        const std::size_t stop = start + std::min(slab, a.size() - start);
        std::int32_t sum = 0;
        for (std::size_t j = start; j < stop; ++j)
            sum += static_cast<int>(a[j]) * static_cast<int>(b[j]);
        r = (r + sum % prime) % prime;
        start = stop;
    }
    return r < 0 ? r + prime : r;
}

inline double dot(const Row& a, const Row& b, int count) {
    const std::size_t k = a.integers.size();
    if (k != b.integers.size()) throw std::invalid_argument("incompatible dot lengths");
    if (count < -1 || count > max_channels()) throw std::invalid_argument("invalid CRT count");
    if (a.bits == 0 || b.bits == 0) return 0.0;
    cpp_int sum = 0;
    if (count == -1) {
        // Explicit exact fallback requested by planner when the entire basis
        // cannot certify the signed result. It must be separately counted.
        for (std::size_t j = 0; j < k; ++j) sum += a.integers[j] * b.integers[j];
    } else {
        const int need = channels(a.bits, b.bits, k);
        if (need < 0 || count < need) throw std::invalid_argument("uncertified CRT plan");
        if (static_cast<std::size_t>(count) > std::min(a.planes.size(), b.planes.size()))
            throw std::invalid_argument("plan needs an unencoded plane");
        const auto& m = moduli();
        for (int c = 0; c < count; ++c) {
            const int prime = m.prime[c];
            const int r = residue_dot(a.planes[c], b.planes[c], prime);
            const int previous = static_cast<int>(sum % prime);
            const int correction = ((r - previous + prime) * m.inverse[c]) % prime;
            sum += m.product[c] * correction;
        }
        if (2 * sum > m.product[count]) sum -= m.product[count];
    }
    return exact::round_binary(sum, a.scale + b.scale);
}
}  // namespace residue
#endif
