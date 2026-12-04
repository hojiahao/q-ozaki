// CPU reference for single-head K-only replay. See runbooks/attention/README.md.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using F32 = std::vector<float>;
using F64 = std::vector<double>;
using Bytes = std::vector<std::uint8_t>;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

F32 read_floats(std::istream& input, size_t count) {
    F32 values(count);
    for (auto& x : values) {
        if (!(input >> x) || !std::isfinite(x)) throw std::runtime_error("invalid FP32 operand");
    }
    return values;
}

void expect_end(std::istream& input) {
    std::string extra;
    if (input >> extra) throw std::runtime_error("unexpected trailing data");
}

struct Capture {
    size_t rows, dim;
    F32 query, keys, values;
};

Capture load(std::istream& input) {
    std::string magic;
    size_t rows, dim;
    if (!(input >> magic >> rows >> dim) || magic != "QOZQKV1" ||
        rows < 2 || dim == 0 || rows > 100000000 / dim)
        throw std::runtime_error("invalid QOZQKV1 header or shape");
    Capture capture{rows, dim, read_floats(input, dim), read_floats(input, rows * dim),
                    read_floats(input, rows * dim)};
    expect_end(input);
    return capture;
}

void pack(Bytes& dst, size_t i, unsigned bits, unsigned code) {
    const size_t bit = i * bits;
    const unsigned shift = bit % 8;
    dst[bit / 8] |= static_cast<std::uint8_t>(code << shift);
    if (shift + bits > 8) dst[bit / 8 + 1] |= static_cast<std::uint8_t>(code >> (8 - shift));
}

unsigned get(const Bytes& src, size_t i, unsigned bits) {
    const size_t bit = i * bits;
    const unsigned shift = bit % 8;
    unsigned data = src[bit / 8] >> shift;
    if (shift + bits > 8) data |= static_cast<unsigned>(src[bit / 8 + 1]) << (8 - shift);
    return data & ((1u << bits) - 1);
}

enum class Method { raw, int4, high, split_full, adaptive, qk_int4, qk_rns };

struct Scores {
    F64 value;
    size_t key_store = 0, key_read = 0, refined = 0, history_dots = 0;
};

int residue(std::int64_t x, int modulus) {
    const int r = static_cast<int>(x % modulus);
    return r < 0 ? r + modulus : r;
}

struct Modulus {
    int value, inverse;
    unsigned bits;
    std::int64_t preceding_product;
};

std::vector<Modulus> dot_moduli(size_t dim) {
    std::vector<Modulus> channels;
    std::int64_t product = 1;
    for (const int m : {13,11,7,5,3,2,17,19,23,29,31}) {
        int inverse = 1;
        while (residue(product * inverse, m) != 1) ++inverse;
        unsigned bits = 1;
        while ((1u << bits) < static_cast<unsigned>(m)) ++bits;
        channels.push_back({m, inverse, bits, product});
        product *= m;
        if (product > static_cast<std::int64_t>(dim) * 98) return channels;
    }
    throw std::runtime_error("dimension exceeds CRT capacity");
}

std::int64_t residue_dot(const std::vector<int>& query, const std::vector<int>& key,
                         const std::vector<Modulus>& channels, size_t& bytes) {
    std::int64_t x = 0, product = 1;
    for (const auto& c : channels) {
        Bytes packed((key.size() * c.bits + 7) / 8);
        for (size_t i = 0; i < key.size(); ++i) pack(packed,i,c.bits,residue(key[i],c.value));
        std::int64_t dot = 0;
        for (size_t i = 0; i < key.size(); ++i)
            dot += static_cast<std::int64_t>(residue(query[i],c.value)) * get(packed,i,c.bits);
        bytes += packed.size();
        x += c.preceding_product * residue((dot % c.value - x % c.value) * c.inverse,c.value);
        product = c.preceding_product * c.value;
    }
    return x > product/2 ? x - product : x;
}

double quantize(const float* row, size_t dim, std::vector<int>& levels) {
    float maximum = 0;
    for (size_t i = 0; i < dim; ++i) maximum = std::max(maximum, std::abs(row[i]));
    const double step = static_cast<double>(maximum) / 7.0;
    for (size_t i = 0; i < dim; ++i) levels[i] = maximum ? static_cast<int>(std::lround(row[i]/step)) : 0;
    return step;
}

Scores score(const Capture& x, Method m, double tolerance) {
    Scores result;
    double query_l1 = 0;
    for (float q : x.query) query_l1 += std::abs(static_cast<double>(q));
    const double root_dim = std::sqrt(static_cast<double>(x.dim));
    const bool quantized_qk = m == Method::qk_int4 || m == Method::qk_rns;
    std::vector<int> qlevel, klevel;
    std::vector<Modulus> channels;
    double qstep = 0;
    if (quantized_qk) {
        qlevel.resize(x.dim);
        klevel.resize(x.dim);
        qstep = quantize(x.query.data(), x.dim, qlevel);
        if (m == Method::qk_rns) channels = dot_moduli(x.dim);
    }
    for (size_t r = 0; r < x.rows; ++r) {
        const float* key = x.keys.data() + r * x.dim;
        if (r < x.rows - 1) result.history_dots += m == Method::qk_rns ? channels.size() : 1;
        if (m == Method::raw || r == x.rows - 1) {
            result.value.push_back(std::inner_product(x.query.begin(), x.query.end(), key,
                0.0, std::plus<double>(), std::multiplies<double>()) / root_dim);
            result.key_store += x.dim * sizeof(float);
            result.key_read += x.dim * sizeof(float);
            continue;
        }
        if (quantized_qk) {
            const double kstep = quantize(key, x.dim, klevel);
            size_t stored = sizeof(float);
            std::int64_t dot = 0;
            if (m == Method::qk_rns) {
                dot = residue_dot(qlevel, klevel, channels, stored);
            } else {
                Bytes packed((x.dim + 1)/2);
                for (size_t i = 0; i < x.dim; ++i) pack(packed,i,4,klevel[i] + 8);
                for (size_t i = 0; i < x.dim; ++i)
                    dot += qlevel[i] * (static_cast<int>(get(packed,i,4)) - 8);
                stored += packed.size();
            }
            result.value.push_back(static_cast<double>(dot) * (qstep * kstep) / root_dim);
            result.key_store += stored;
            result.key_read += stored;
            continue;
        }
        float maximum = 0;
        for (size_t i = 0; i < x.dim; ++i) maximum = std::max(maximum, std::abs(key[i]));
        const bool packed = m == Method::int4;
        const bool store_low = m == Method::split_full || m == Method::adaptive;
        Bytes main(packed ? (x.dim + 1) / 2 : (x.dim + 3) / 4);
        Bytes low(store_low ? (x.dim + 3) / 4 : 0);
        const double step = static_cast<double>(maximum) / 7.0;
        for (size_t i = 0; i < x.dim; ++i) {
            const unsigned code = maximum ? static_cast<unsigned>(8 + std::lround(key[i] / step)) : 8;
            if (packed) pack(main, i, 4, code);
            else pack(main, i, 2, code >> 2);
            if (store_low) pack(low, i, 2, code & 3);
        }
        // Within one high-bit bin the midpoint differs from the full INT4 level
        // by at most 1.5 steps. This tolerance compares with the INT4 score.
        const double bound = 1.5 * step * query_l1 / root_dim;
        const bool refine = store_low && (m == Method::split_full || bound > tolerance);
        result.key_store += sizeof(maximum) + main.size() + low.size();
        result.key_read += sizeof(maximum) + main.size() + (refine ? low.size() : 0);
        result.refined += refine;
        double sum = 0;
        for (size_t i = 0; i < x.dim; ++i) {
            double code;
            if (packed) code = get(main, i, 4);
            else {
                const double low_bits = refine ? get(low, i, 2) : 1.5;
                code = 4.0 * get(main, i, 2) + low_bits;
            }
            sum += static_cast<double>(x.query[i]) * ((code - 8.0) * step);
        }
        result.value.push_back(sum / root_dim);
    }
    return result;
}

F64 softmax(const F64& x) {
    F64 p(x.size());
    const double maximum = *std::max_element(x.begin(), x.end());
    std::transform(x.begin(), x.end(), p.begin(), [maximum](double v){ return std::exp(v - maximum); });
    const double sum = std::accumulate(p.begin(), p.end(), 0.0);
    for (auto& v : p) v /= sum;
    return p;
}

F64 weighted_values(const Capture& x, const F64& p) {
    F64 output(x.dim, 0);
    for (size_t r = 0; r < x.rows; ++r)
        for (size_t i = 0; i < x.dim; ++i)
            output[i] += p[r] * x.values[r * x.dim + i];
    return output;
}

struct Errors { double squared = 0, l1 = 0, maximum = 0; };

Errors compare(const F64& a, const F64& b) {
    Errors err;
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = std::abs(a[i] - b[i]);
        err.squared += diff * diff;
        err.l1 += diff;
        err.maximum = std::max(err.maximum, diff);
    }
    return err;
}

void replay(const Capture& x, double tolerance, const char* weights_file) {
    const auto ref = score(x, Method::raw, 0);
    const auto ref_p = softmax(ref.value);
    const auto ref_out = weighted_values(x, ref_p);
    const double out_norm = std::sqrt(std::inner_product(ref_out.begin(), ref_out.end(), ref_out.begin(), 0.0));
    if (weights_file) {
        std::ifstream file(weights_file);
        const auto weights = read_floats(file, x.rows);
        expect_end(file);
        const double error = compare(ref_p, F64(weights.begin(), weights.end())).maximum;
        std::cerr << "FP64 replay vs upstream FP32 softmax max_abs = " << error << '\n';
        if (error > 1e-5) throw std::runtime_error("model weights and capture disagree");
    }
    std::cout << "method,rows,head_dim,tolerance_vs_int4,key_store_bytes,key_logical_read_bytes,"
                 "value_bytes,refined_history_rows,history_dot_products,score_rmse,score_max_abs,softmax_l1,output_l2,output_rel_l2\n";
    const std::pair<const char*, Method> methods[] = {
        {"fp32_keys", Method::raw}, {"uniform_int4", Method::int4}, {"two_msb_only", Method::high},
        {"split4_read_all", Method::split_full}, {"split4_select", Method::adaptive}, {"int4_qk_dot", Method::qk_int4},
        {"rns_int4_qk_dot", Method::qk_rns}
    };
    const auto integer_control = score(x, Method::qk_int4, 0);
    for (const auto& item : methods) {
        const auto result = score(x, item.second, tolerance);
        if (item.second == Method::qk_rns && result.value != integer_control.value)
            throw std::runtime_error("CRT dot differs from matched INT4 dot");
        const auto p = softmax(result.value);
        const auto logits = compare(result.value, ref.value);
        const double output_error = std::sqrt(compare(weighted_values(x, p), ref_out).squared);
        std::cout << item.first << ',' << x.rows << ',' << x.dim << ',';
        if (item.second == Method::adaptive) std::cout << tolerance;
        std::cout << ',' << result.key_store << ',' << result.key_read << ','
                  << x.values.size() * sizeof(float) << ',' << result.refined << ',' << result.history_dots << ','
                  << std::sqrt(logits.squared / x.rows) << ',' << logits.maximum << ','
                  << compare(p, ref_p).l1 << ',' << output_error << ',';
        if (out_norm) std::cout << output_error / out_norm;
        std::cout << '\n';
    }
}

void self_test() {
    // Odd width forces separate byte padding for the upper and lower planes.
    Capture x{3,5,{1,2,3,4,5},{0,0,0,0,0, -7,-3,0,3,7, 1,1,1,1,1},
                            {1,2,3,4,5, 5,4,3,2,1, 2,2,2,2,2}};
    const auto ref = score(x, Method::raw, 0);
    const auto full = score(x, Method::int4, 0);
    const auto split = score(x, Method::split_full, 0);
    const auto select = score(x, Method::adaptive, 0);
    const auto skipped = score(x, Method::adaptive, 1e10);
    if (std::abs(ref.value[1] - 34/std::sqrt(5.0)) > 1e-12 ||
        full.value != ref.value || split.value != full.value || select.value != full.value ||
        full.key_store != 34 || split.key_store != 36 || skipped.key_store != 36 ||
        skipped.key_read != 32 || select.refined != 1 || skipped.refined != 0)
        throw std::runtime_error("packed replay self-test failed");
    for (const size_t d : {1,3,8,17,128,512}) {
        std::vector<int> q(d, 7), k(d, -7);
        const auto channels = dot_moduli(d);
        size_t bytes = 0;
        const auto bound = static_cast<std::int64_t>(49*d);
        if (residue_dot(q,k,channels,bytes) != -bound || residue_dot(q,q,channels,bytes) != bound)
            throw std::runtime_error("signed CRT endpoint mismatch");
    }
    const auto p = softmax({0.,0.,0.});
    if (std::abs(weighted_values(x,p)[0] - 8./3.) > 1e-12)
        throw std::runtime_error("weighted output self-test failed");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::setprecision(12);
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        if (argc < 3 || argc > 4)
            throw std::runtime_error("usage: qozaki_attention_replay QKV_TXT TOLERANCE [MODEL_WEIGHTS_TXT]");
        const std::string threshold = argv[2];
        size_t end = 0;
        const double tolerance = std::stod(threshold, &end);
        if (end != threshold.size() || !std::isfinite(tolerance) || tolerance < 0)
            throw std::runtime_error("expected a finite nonnegative tolerance");
        std::ifstream file(argv[1]);
        const auto capture = load(file);
        replay(capture, tolerance, argc == 4 ? argv[3] : nullptr);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
