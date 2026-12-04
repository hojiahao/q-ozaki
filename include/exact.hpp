#ifndef OZAKI_LOCAL_EXACT_HPP
#define OZAKI_LOCAL_EXACT_HPP

#include <boost/multiprecision/cpp_int.hpp>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace exact {

using boost::multiprecision::cpp_int;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53, "IEEE binary64 required");
constexpr std::uint64_t sign_mask = UINT64_C(1) << 63;
constexpr std::uint64_t fraction_mask = (UINT64_C(1) << 52) - 1;
constexpr std::uint64_t infinity_bits = UINT64_C(0x7ff0000000000000);

inline std::uint64_t bits(double value) {
    std::uint64_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}

inline double from_bits(std::uint64_t word) {
    double value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

struct Dyadic {
    std::int64_t significand;
    int exponent;
};

// Returns an exact (not necessarily normalized) signed integer times 2^exponent.
inline Dyadic decompose(double value) {
    const std::uint64_t word = bits(value);
    const unsigned field = static_cast<unsigned>((word >> 52) & 0x7ff);
    if (field == 0x7ff) throw std::domain_error("dot requires finite binary64 inputs");
    std::int64_t significand = static_cast<std::int64_t>(word & fraction_mask);
    if (field != 0) significand += INT64_C(1) << 52;
    if (word & sign_mask) significand = -significand;
    return {significand, field == 0 ? -1074 : static_cast<int>(field) - 1075};
}

// Round magnitude * 2^exponent once, nearest, ties to even. The exact
// mathematical zero is +0; a strictly negative value can underflow to -0.
inline double round_binary(const cpp_int& integer, int exponent) {
    if (integer == 0) return 0.0;
    const std::uint64_t sign = integer < 0 ? sign_mask : 0;
    const cpp_int magnitude = boost::multiprecision::abs(integer);
    std::int64_t highest = static_cast<std::int64_t>(boost::multiprecision::msb(magnitude)) + exponent;
    if (highest > 1023) return from_bits(sign | infinity_bits);
    if (highest < -1075) return from_bits(sign);
    const std::int64_t quantum = highest < -1022 ? -1074 : highest - 52;
    const std::int64_t shift = quantum - exponent;
    cpp_int rounded;
    if (shift > 0) {
        rounded = magnitude >> shift;
        const cpp_int remainder = magnitude - (rounded << shift);
        const cpp_int half = cpp_int(1) << (shift - 1);
        if (remainder > half || (remainder == half && boost::multiprecision::bit_test(rounded, 0)))
            ++rounded;
    } else {
        rounded = magnitude << (-shift);
    }
    std::uint64_t digits = rounded.convert_to<std::uint64_t>();
    if (highest < -1022) {
        // Rounding the largest subnormal upward yields the bit encoding 1 << 52.
        return from_bits(sign | digits);
    }
    if (digits == (UINT64_C(1) << 53)) {
        ++highest;
        digits >>= 1;
        if (highest > 1023) return from_bits(sign | infinity_bits);
    }
    const auto field = static_cast<std::uint64_t>(highest + 1023);
    return from_bits(sign | (field << 52) | (digits & fraction_mask));
}

inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) throw std::invalid_argument("dot vector length mismatch");
    cpp_int sum = 0;
    int sum_exp = 0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        const Dyadic x = decompose(a[k]);
        const Dyadic y = decompose(b[k]);
        if (x.significand == 0 || y.significand == 0) continue;
        const cpp_int term = cpp_int(x.significand) * y.significand;
        const int term_exp = x.exponent + y.exponent;
        if (sum == 0) sum_exp = term_exp;
        if (term_exp < sum_exp) {
            sum <<= sum_exp - term_exp;
            sum_exp = term_exp;
        }
        sum += term << (term_exp - sum_exp);
    }
    return round_binary(sum, sum_exp);
}

}  // namespace exact
#endif
