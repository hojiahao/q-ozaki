#include "residue.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {
int nonnegative_mod(int value, int modulus) {
    const int r = value % modulus;
    return r < 0 ? r + modulus : r;
}

// The caller uses small coprime pairs. All products fit in signed int.
struct ModulusPair {
    int p;
    int q;
    int inverse_p_mod_q = 1;

    ModulusPair(int first, int second) : p(first), q(second) {
        while (inverse_p_mod_q < q && (inverse_p_mod_q * p) % q != 1)
            ++inverse_p_mod_q;
        if (inverse_p_mod_q == q)
            throw std::invalid_argument("moduli must be coprime");
    }

    int centered_crt(int a, int b) const {
        const int t = nonnegative_mod((b - a) * inverse_p_mod_q, q);
        const int x = a + p * t;
        return x > (p * q) / 2 ? x - p * q : x;
    }
};

struct Bucket {
    int code;
    int decoded;
};

// Monotone bins on the canonical residues [0, p). Each nonempty bin
// decodes to the lower of its one or two integer midpoints.
Bucket quantize(int r, int p, int bits) {
    const int levels = 1 << bits;
    const int code = (r * levels) / p;
    const int low = (code * p + levels - 1) / levels;
    const int high = ((code + 1) * p + levels - 1) / levels - 1;
    return {code, (low + high) / 2};
}

std::ofstream output_file(const fs::path& path) {
    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(path);
    return output;
}

void enumerate(const ModulusPair& pair, int bits, std::ostream& rows,
               std::ostream& summary) {
    const int m = pair.p * pair.q;
    std::vector<int> errors;
    std::set<std::pair<int, int>> codes;
    int exact = 0;
    for (int x = -(m / 2); x <= m / 2; ++x) {
        const int a = nonnegative_mod(x, pair.p);
        const int b = nonnegative_mod(x, pair.q);
        if (pair.centered_crt(a, b) != x)
            throw std::logic_error("control CRT mismatch");
        const auto left = quantize(a, pair.p, bits);
        const auto right = quantize(b, pair.q, bits);
        const int restored = pair.centered_crt(left.decoded, right.decoded);
        const int distance = std::abs(restored - x);
        exact += (distance == 0);
        errors.push_back(distance);
        codes.emplace(left.code, right.code);
        rows << pair.p << ',' << pair.q << ',' << bits << ',' << x << ','
             << a << ',' << b << ',' << left.code << ',' << right.code << ','
             << left.decoded << ',' << right.decoded << ',' << restored << ','
             << distance << '\n';
    }
    std::sort(errors.begin(), errors.end());
    const int rank95 = (95 * m + 99) / 100;
    summary << pair.p << ',' << pair.q << ',' << bits << ',' << m << ','
            << codes.size() << ',' << exact << ',' << m - exact << ','
            << errors[m / 2] << ',' << errors[rank95 - 1] << ','
            << errors.back() << '\n';
}

void check_dot_collision(const ModulusPair& pair, std::ostream& output) {
    const double one = 1.0;
    const auto right = residue::encode(&one, 1, 1, 2);
    for (const int x : {177, 179}) {
        const double operand = x;
        const auto left = residue::encode(&operand, 1, 1, 2);
        const int channels = residue::channels(left.bits, right.bits, 1);
        if (channels != 2 || residue::dot(left, right, channels) != operand)
            throw std::logic_error("expected an exactly certified two-channel dot");
        for (const int bits : {3, 4}) {
            const auto a = quantize(x % pair.p, pair.p, bits);
            const auto b = quantize(x % pair.q, pair.q, bits);
            output << x << ",1," << left.bits << ',' << right.bits << ','
                   << left.scale << ',' << right.scale << ',' << channels << ','
                   << x << ',' << bits << ',' << a.code << ',' << b.code << ','
                   << pair.centered_crt(a.decoded, b.decoded) << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: residue_quantization_pilot OUTPUT_DIR");
        const fs::path dir = argv[1];
        fs::create_directories(dir);
        auto rows = output_file(dir / "all-inputs.csv");
        auto summary = output_file(dir / "summary.csv");
        auto perturbed = output_file(dir / "unit-perturbations.csv");
        auto witnesses = output_file(dir / "certified-dot-witnesses.csv");
        rows << "p,q,bits_per_residue,x,r_p,r_q,code_p,code_q,decoded_r_p,decoded_r_q,reconstructed_x,abs_error\n";
        summary << "p,q,bits_per_residue,inputs,distinct_code_pairs,exact,incorrect,median_abs_error,p95_abs_error,max_abs_error\n";
        perturbed << "p,q,true_x,delta_r_p,delta_r_q,received_r_p,received_r_q,reconstructed_x\n";
        witnesses << "left,right,width_left,width_right,scale_left,scale_right,certified_channels,exact_x,bits_per_residue,code_p,code_q,reconstructed_x\n";

        const auto& primes = residue::moduli().prime;
        const std::vector<ModulusPair> pairs{{5, 7}, {primes.at(0), primes.at(1)}};
        check_dot_collision(pairs.back(), witnesses);
        for (const auto& pair : pairs) {
            for (int coordinate : {0, 1}) {
                for (int delta : {-1, 1}) {
                    const int dp = coordinate == 0 ? delta : 0;
                    const int dq = coordinate == 1 ? delta : 0;
                    const int a = nonnegative_mod(dp, pair.p);
                    const int b = nonnegative_mod(dq, pair.q);
                    perturbed << pair.p << ',' << pair.q << ",0," << dp << ','
                              << dq << ',' << a << ',' << b << ','
                              << pair.centered_crt(a, b) << '\n';
                }
            }
            const std::vector<int> bits = pair.p == 5 ? std::vector<int>{2, 3}
                                                       : std::vector<int>{3, 4, 8};
            for (const int width : bits)
                enumerate(pair, width, rows, summary);
        }
        rows.close();
        summary.close();
        perturbed.close();
        witnesses.close();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
