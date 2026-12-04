#include "exact.hpp"
#include <mpfr.h>
#include <cmath>
#include <iostream>
#include <random>
#include <string>

namespace {

using Vec = std::vector<double>;
using exact::cpp_int;
std::size_t checks = 0;

void same(const std::string& label, double got, double expected) {
    if (exact::bits(got) != exact::bits(expected)) {
        std::cerr << label << " got 0x" << std::hex << exact::bits(got)
                  << " expected 0x" << exact::bits(expected) << std::dec << '\n';
        throw std::runtime_error("binary64 mismatch");
    }
    ++checks;
}

template <typename Error, typename Function>
void expect_error(Function fn) {
    try { fn(); } catch (const Error&) { ++checks; return; }
    throw std::runtime_error("missing expected exception");
}

void boundary_cases() {
    using exact::dot;
    using exact::round_binary;
    const double denorm = std::numeric_limits<double>::denorm_min();
    const double min_normal = std::numeric_limits<double>::min();
    const double max_finite = std::numeric_limits<double>::max();
    const double inf = std::numeric_limits<double>::infinity();

    same("empty dot", dot({}, {}), 0.0);
    same("zero policy", dot({-0.0}, {1}), 0.0);
    same("row scaling counterexample", dot({1, 0x1p-60}, {0,1}), 0x1p-60);
    same("strong cancellation", dot({0x1p100, 1, -0x1p100}, {1,1,1}), 1);
    same("cancel oversized products", dot({max_finite, denorm, -max_finite},
                                           {max_finite, 1, max_finite}), denorm);
    same("underflowed terms sum to normal subnormal unit",
         dot({denorm, denorm}, {0.5, 0.5}), denorm);
    same("negative underflow", dot({-denorm}, {denorm}), -0.0);
    same("half minimum subnormal", dot({denorm}, {0.5}), 0.0);
    same("negative half minimum subnormal", dot({-denorm}, {0.5}), -0.0);
    same("one and half subnormal units", dot({denorm}, {1.5}), 2 * denorm);
    same("subnormal-normal midpoint", dot({min_normal, -denorm}, {1,0.5}), min_normal);
    same("largest subnormal", dot({min_normal,-denorm}, {1,1}),
         std::nextafter(min_normal,0.0));
    same("midpoint with even lower", dot({1,0x1p-53}, {1,1}), 1);
    same("midpoint with even upper", dot({1,0x1.8p-52}, {1,1}), 0x1.0000000000002p0);
    same("negative midpoint", dot({-1,-0x1.8p-52}, {1,1}), -0x1.0000000000002p0);
    same("just below midpoint", dot({1,0x1p-53,-denorm}, {1,1,1}), 1);
    same("just above midpoint", dot({1,0x1p-53,denorm}, {1,1,1}), std::nextafter(1.0,2.0));
    same("boundary below power of two", dot({1.0, -0x1p-54}, {1,1}), 1);
    same("round to next binade", dot({2.0, -0x1p-53}, {1,1}), 2);
    same("max finite", dot({max_finite}, {1}), max_finite);
    same("above largest finite, below overflow midpoint", dot({max_finite,0x1p969}, {1,1}), max_finite);
    same("overflow midpoint", dot({max_finite,0x1p970}, {1,1}), inf);
    same("negative overflow", dot({-max_finite}, {2}), -inf);
    same("large positive exponent", round_binary(1, std::numeric_limits<int>::max()), inf);
    same("large negative exponent", round_binary(-1, std::numeric_limits<int>::min()), -0.0);
    expect_error<std::invalid_argument>([] { dot({1,2}, {1}); });
    expect_error<std::domain_error>([&] { dot({inf}, {0}); });
    expect_error<std::domain_error>([] { dot({0}, {std::numeric_limits<double>::quiet_NaN()}); });
}

// 64 finite binary64 products span at most 4202 bits including carry.
// At 4608 bits every fma below is exact; the return value checks this premise.
// Only mpfr_get_d performs rounding, including binary64 underflow and overflow.
double mpfr_reference(const Vec& a, const Vec& b) {
    mpfr_t x, y, sum;
    mpfr_inits2(4608, x, y, sum, static_cast<mpfr_ptr>(nullptr));
    mpfr_set_zero(sum, 1);
    for (std::size_t i = 0; i < a.size(); ++i) {
        mpfr_set_d(x, a[i], MPFR_RNDN);
        mpfr_set_d(y, b[i], MPFR_RNDN);
        if (mpfr_fma(sum, x, y, sum, MPFR_RNDN) != 0)
            throw std::runtime_error("inexact MPFR accumulator in oracle");
    }
    const double result = mpfr_zero_p(sum) ? 0.0 : mpfr_get_d(sum, MPFR_RNDN);
    mpfr_clears(x, y, sum, static_cast<mpfr_ptr>(nullptr));
    return result;
}

double random_finite(std::mt19937_64& rng) {
    for (;;) {
        const auto word = rng();
        if ((word & exact::infinity_bits) != exact::infinity_bits) return exact::from_bits(word);
    }
}

double random_binade(std::mt19937_64& rng, int exponent) {
    const auto fraction_and_sign = rng() & (exact::sign_mask | exact::fraction_mask);
    return exact::from_bits(fraction_and_sign | (std::uint64_t(exponent + 1023) << 52));
}

void compare_with_mpfr() {
    std::mt19937_64 rng(0x927c1754);
    for (unsigned trial = 0; trial < 6000; ++trial) {
        Vec a, b;
        // Branch 0 samples the full exponent range. Branch 1 keeps products
        // near a common exponent so that many terms affect the answer.
        // Branch 2 inserts cancelling large terms around one small signal.
        const unsigned mode = trial % 3;
        const int exponent = static_cast<int>(rng() % 1701) - 850;
        const auto count = 1 + rng() % 16;
        for (std::size_t i = 0; i < count; ++i) {
            if (mode == 1) {
                a.push_back(random_binade(rng, exponent + static_cast<int>(rng() % 9)));
                b.push_back(random_binade(rng, -exponent + static_cast<int>(rng() % 9)));
            } else {
                a.push_back(random_finite(rng));
                b.push_back(random_finite(rng));
            }
        }
        if (mode == 2) {
            const auto original = a.size();
            a.push_back(random_binade(rng, -500));
            b.push_back(random_binade(rng, -540));
            for (std::size_t j = 0; j < original; ++j) {
                a.push_back(-a[j]);
                b.push_back(b[j]);
            }
        }
        same("MPFR trial " + std::to_string(trial),
             exact::dot(a,b), mpfr_reference(a,b));
    }
}

}  // namespace

int main() {
    boundary_cases();
    std::cout << "boundary_checks=" << checks << '\n';
    compare_with_mpfr();
    std::cout << "mpfr_version=" << mpfr_get_version() << " mpfr_bits=4608"
              << " random_dots=6000 seed=0x927c1754\n"
              << "checks_passed=" << checks << '\n';
}
