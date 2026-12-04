#include "../benchmarks/cases.hpp"
#include "residue.hpp"
#include <array>
#include <limits>

using residue::cpp_int;

Inputs make_input(const std::string& family, int k, unsigned seed) {
    constexpr int n = 64;
    if (family == "few-wide")
        return {synthetic_side(n, k, n / 16, true, seed),
                synthetic_side(n, k, n / 16, true, seed + 1)};
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal;
    Inputs data{Matrix(n, Vec(k)), Matrix(n, Vec(k))};
    for (Matrix* side : {&data.rows, &data.cols})
        for (auto& vec : *side)
            for (auto& x : vec) x = normal(rng);
    if (family == "near-cancellation") {
        for (auto& row : data.rows)
            for (int h = 1; h < k; h += 2) row[h] = row[h-1];
        for (auto& col : data.cols) {
            for (int h = 1; h < k; h += 2) col[h] = -col[h-1];
            col.back() = std::nextafter(col.back(), 0.0);
        }
    }
    return data;
}

struct Block {
    int row_width = 0, col_width = 0, entries = 0;
    cpp_int largest = 0;
};

std::vector<residue::Row> encode_side(const Matrix& side, std::ofstream& file) {
    std::vector<residue::Row> out;
    for (const auto& v : side) {
        out.push_back(residue::encode(v.data(), v.size(), 1, 0));
        file.write(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(double));
    }
    return out;
}

void measure(const fs::path& folder, const std::string& family, int k,
             unsigned seed, std::ofstream& blocks, std::ofstream& sums) {
    const auto id = family + "-" + std::to_string(k) + "-" + std::to_string(seed);
    auto data = make_input(family, k, seed);
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(folder / (id + ".f64"), std::ios::binary);
    const auto a = encode_side(data.rows, file);
    const auto b = encode_side(data.cols, file);
    file.close();
    std::map<std::pair<int,int>, Block> tiles;
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < b.size(); ++j) {
            cpp_int s = 0;
            for (int h = 0; h < k; ++h) s += a[i].integers[h] * b[j].integers[h];
            const cpp_int mag = abs(s);
            auto& tile = tiles[{(a[i].bits+7)/8,(b[j].bits+7)/8}];
            tile.row_width = std::max(tile.row_width, a[i].bits);
            tile.col_width = std::max(tile.col_width, b[j].bits);
            ++tile.entries;
            tile.largest = std::max(tile.largest, mag);
            sums << id << ',' << i << ',' << j << ',' << a[i].scale+b[j].scale << ',' << s << '\n';
        }
    }
    const auto& products = residue::moduli().product;
    for (const auto& item : tiles) {
        const auto& t = item.second;
        const auto observed = std::upper_bound(products.begin(), products.end(), 2*t.largest);
        const int q = residue::channels(t.row_width, t.col_width, k);
        const int hindsight = static_cast<int>(observed-products.begin());
        if (observed==products.end() || q<hindsight) throw std::logic_error("invalid range");
        blocks << id << ',' << family << ',' << k << ',' << seed << ',' << item.first.first
               << ',' << item.first.second << ',' << t.entries << ',' << t.row_width << ','
               << t.col_width << ',' << t.largest << ',' << q << ',' << hindsight << ','
               << q-hindsight << '\n';
    }
}

int main(int argc, char** argv) {
    if (argc!=2) { std::cerr << "usage: certificate_tightness new-output-directory\n"; return 1; }
    const fs::path root(argv[1]);
    if (!fs::create_directory(root)) { std::cerr << "output directory already exists\n"; return 1; }
    std::ofstream blocks, sums;
    for (auto* stream : {&blocks, &sums}) stream->exceptions(std::ios::badbit | std::ios::failbit);
    blocks.open(root/"blocks.csv");
    sums.open(root/"exact-dots.csv");
    blocks << "id,family,k,seed,row_bin,col_bin,entries,row_width,col_width,max_abs_scaled_sum,q_cert,q_observed,surplus\n";
    sums << "id,i,j,scale,scaled_dot\n";
    for (const auto& family : {"ordinary","few-wide","near-cancellation"})
        for (int k : {64,256})
            for (auto seed : {9371u,12781u,17417u}) measure(root, family, k, seed, blocks, sums);
}
