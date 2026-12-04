#include "residue.hpp"
#include <cmath>
#include <iostream>
#include <random>

using Vec = std::vector<double>;

int main() {
    std::size_t crt = 0, fallback = 0;
    auto check = [&](const Vec& a, const Vec& b, bool check_bits = false, std::uint64_t expected = 0) {
        const auto ac = residue::width(a.data(), a.size());
        const auto bc = residue::width(b.data(), b.size());
        const int plan = residue::channels(ac, bc, a.size());
        const auto ar = residue::encode(a.data(), a.size(), 1, plan);
        const auto br = residue::encode(b.data(), b.size(), 1, plan);
        const auto result = exact::bits(residue::dot(ar, br, plan));
        if (result != exact::bits(exact::dot(a,b)) || (check_bits && result != expected))
            throw std::runtime_error("CRT or fallback test disagrees with the expected dot");
        if (plan < 0) ++fallback;
        else ++crt;
    };
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double giant = std::numeric_limits<double>::max();
    check({1.,0x1p-60}, {0.,1.}, true, exact::bits(0x1p-60));
    check({1.,0x1p-53}, {1.,1.}, true, exact::bits(1.));
    check({1.,0x1p-53,0x1p-104}, {1.,1.,1.}, true, exact::bits(1.) + 1);
    check({1.,0x1p-53,-0x1p-104}, {1.,1.,1.}, true, exact::bits(1.));
    check({0x1p60,0x1p-60,-0x1p60}, {1.,1.,1.}, true, exact::bits(0x1p-60));
    check({tiny}, {-0.5}, true, exact::sign_mask);
    check({tiny}, {0.5}, true, 0);
    check({tiny}, {1.5}, true, 2);
    check({giant}, {2.}, true, exact::infinity_bits);
    check({giant}, {-2.}, true, exact::sign_mask | exact::infinity_bits);
    check({giant,-giant,tiny}, {1.,1.,1.}, true, 1); // forces wide fallback
    check({-0.,0.}, {giant,tiny}, true, 0);
    check({}, {}, true, 0);
    // Ensure single-channel accumulation crosses the INT32 slab boundary
    // under the largest representable residue magnitude of the first prime.
    std::vector<std::int8_t> left(300000, 125), right(300000, -125);
    const int expected = static_cast<int>((-INT64_C(300000) * 125 * 125 % 251 + 251) % 251);
    if (residue::residue_dot(left, right, 251) != expected)
        throw std::runtime_error("long inner dimension reduction mismatch");
    std::mt19937_64 rng(4971);
    for (int t = 0; t < 1200; ++t) {
        Vec a(1 + rng() % 23), b(a.size());
        // General inputs exercise CRT; intermittent wide ranges force fallback.
        const int span = t % 6 == 0 ? 2000 : (t % 3 == 0 ? 144 : 24);
        const int abase = static_cast<int>(rng() % (2046 - span)) + 1;
        const int bbase = static_cast<int>(rng() % (2046 - span)) + 1;
        auto draw = [&](int base) {
            const auto exponent = static_cast<std::uint64_t>(base + rng() % span);
            return exact::from_bits((rng() & (exact::sign_mask | exact::fraction_mask)) | (exponent << 52));
        };
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = draw(abase);
            b[i] = draw(bbase);
        }
        check(a, b);
    }
    bool rejected = false;
    const Vec ones{1.,1.};
    const auto one_row = residue::encode(ones.data(), ones.size(), 1, 0);
    try { residue::dot(one_row, one_row, 0); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("unsafe plan was accepted");
    std::cout << "dot_checks=" << (crt + fallback) << " zero_or_crt=" << crt
              << " explicit_fallback=" << fallback << " slab=ok unsafe_plan=rejected"
              << " moduli=" << residue::max_channels()
              << " product_bits=" << boost::multiprecision::msb(residue::moduli().product.back()) + 1 << '\n';
}
