#include "qozaki_residue_input.hpp"
#include <iostream>
#include <iomanip>
#include <string>

namespace {
using qozaki::Case;
using qozaki::Plane;
using qozaki::PlanRow;
using qozaki::Rows;
using qozaki::generate;
using qozaki::read_case;
using exact::cpp_int;
enum class Mode { retained, on_demand, packed };
const char* name(Mode mode) {
    if (mode == Mode::retained) return "retained-int8";
    if (mode == Mode::on_demand) return "on-demand-int8";
    return "nibble-plus-correction";
}

struct Side {
    const Rows& rows;
    const std::vector<PlanRow>& plan;
    std::vector<std::vector<Plane>> raw;
    std::vector<std::vector<qozaki::Bytes>> packed;
    Side(const Rows& input, const std::vector<PlanRow>& p)
        : rows(input), plan(p), raw(p.size()), packed(p.size()) {}
    void prepare(Mode mode, qozaki::CodecStats& stats) {
        if (mode == Mode::on_demand) return;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            for (int c = 0; c < plan[i].required; ++c) {
                auto s = generate(rows[i], plan[i].profile.scale, residue::moduli().prime[c]);
                if (mode == Mode::retained) raw[i].push_back(std::move(s));
                else packed[i].push_back(qozaki::pack(s, stats));
            }
        }
    }
    // Retained planes are borrowed by reference. On-demand and packed modes
    // keep only the current channel's generated/decompressed operand planes.
    const Plane& get(std::size_t i, int c, Mode mode, Plane& scratch) const {
        if (mode == Mode::retained) return raw[i][c];
        if (mode == Mode::on_demand)
            scratch = generate(rows[i], plan[i].profile.scale, residue::moduli().prime[c]);
        else scratch = qozaki::unpack(packed[i][c], rows[i].size());
        return scratch;
    }
    std::size_t stored() const {
        std::size_t bytes = 0;
        for (const auto& row : raw) for (const auto& p : row) bytes += p.size();
        for (const auto& row : packed) for (const auto& p : row) bytes += p.size();
        return bytes;
    }
};

void replay(const Case& data, const std::string& label, Mode mode, bool print, std::ostream* output = nullptr) {
    const auto m = data.a.size(), n = data.bt.size(), k = data.a.front().size();
    const auto plan = qozaki::make_plan(data);
    const auto& a = plan.left;
    const auto& b = plan.right;
    const auto& needs = plan.counts;
    const int max_channels = plan.max_channels;
    Side left(data.a, a), right(data.bt, b);
    qozaki::CodecStats stats;
    left.prepare(mode, stats);
    right.prepare(mode, stats);
    const auto stored = left.stored() + right.stored();
    if (mode == Mode::packed && stats.main_bytes+stats.metadata_bytes+stats.correction_bytes != stored)
        throw std::logic_error("serialized payload accounting mismatch");

    std::vector<cpp_int> sums(m*n);
    std::size_t scratch_peak = 0, plane_values = 0;
    const auto& moduli = residue::moduli();
    for (int c = 0; c < max_channels; ++c) {
        std::vector<Plane> ta(m), tb(n);
        std::vector<const Plane*> pa(m), pb(n);
        std::size_t scratch = 0;
        auto acquire = [&](const Side& side, auto& pointers, auto& tmp) {
            for (std::size_t i = 0; i < pointers.size(); ++i) {
                if (side.plan[i].required <= c) continue;
                pointers[i] = &side.get(i, c, mode, tmp[i]);
                plane_values += pointers[i]->size();
                scratch += tmp[i].size();
            }
        };
        acquire(left, pa, ta);
        acquire(right, pb, tb);
        scratch_peak = std::max(scratch_peak, scratch);
        const int p = moduli.prime[c];
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                const auto pos = i*n+j;
                if (needs[pos] <= c) continue;
                const int r = residue::residue_dot(*pa[i], *pb[j], p);
                const int prev = static_cast<int>(sums[pos] % p);
                sums[pos] += moduli.product[c] * (((r-prev+p)*moduli.inverse[c]) % p);
            }
        }
    }
    std::size_t fallback = 0;
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const auto pos = i*n+j;
            const auto count = needs[pos];
            double value;
            if (count < 0) {
                ++fallback;
                value = exact::dot(data.a[i], data.bt[j]);
            } else {
                if (2*sums[pos] > moduli.product[count]) sums[pos] -= moduli.product[count];
                value = exact::round_binary(sums[pos], a[i].profile.scale + b[j].profile.scale);
            }
            if (output)
                *output << label << ',' << name(mode) << ',' << i << ',' << j << ',' << count << ','
                        << std::hex << std::setfill('0') << std::setw(16) << data.references[pos] << ','
                        << std::setw(16) << exact::bits(value) << std::dec << '\n';
            if (exact::bits(value) != data.references[pos])
                throw std::runtime_error(label + " " + name(mode) + " mismatch at " + std::to_string(pos));
        }
    }
    if (print)
        std::cout << label << ',' << name(mode) << ',' << m << ',' << n << ',' << k << ','
                  << m*n << ',' << fallback << ',' << max_channels << ',' << (m+n)*k*8 << ','
                  << stored << ',' << scratch_peak << ',' << plane_values << ',' << stats.main_bytes
                  << ',' << stats.correction_bytes << ',' << stats.metadata_bytes << ',' << stats.tiles
                  << ',' << stats.corrected_tiles << ',' << stats.corrected_values << '\n';
}

void self_test() {
    Plane x(64*3+1);
    for (std::size_t i = 0; i < 64; ++i) x[i] = static_cast<int>(i%16)-8;
    x[64] = -125;
    for (std::size_t i = 128; i < 192; ++i) x[i] = static_cast<int>(i)-65;
    x.back() = -128;
    qozaki::CodecStats stats;
    const auto serialized = qozaki::pack(x, stats);
    if (qozaki::unpack(serialized, x.size()) != x || stats.tiles != 4 ||
        stats.corrected_tiles != 3 || stats.corrected_values != 66)
        throw std::logic_error("residue block codec");
    Case data{{{177,179,0}, {0,0,0}, {0x1p1023,1,0x1p-1074}},
              {{-3,1,2}, {0,0,0}, {0x1p-1074,1,0x1p1023}}, {}};
    for (const auto& a : data.a)
        for (const auto& b : data.bt) data.references.push_back(exact::bits(exact::dot(a,b)));
    for (auto mode : {Mode::retained, Mode::on_demand, Mode::packed}) replay(data,"self-test",mode,false);
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        int first = 1;
        std::ofstream output;
        if (argc >= 3 && std::string(argv[1]) == "--outputs") {
            output.exceptions(std::ios::badbit | std::ios::failbit);
            output.open(argv[2]);
            output << "input,implementation,row,column,channels,reference_fp64_hex,computed_fp64_hex\n";
            first = 3;
        }
        if (first >= argc) {
            std::cerr << "usage: qozaki_residue_storage [--outputs FILE.csv] INPUT.bin [...] | --self-test\n";
            return 2;
        }
        std::cout << "input,implementation,m,n,k,verified_outputs,fallback_outputs,max_channels,original_operand_bytes,"
                     "stored_plane_payload_bytes,peak_compute_plane_scratch_bytes,logical_plane_values,"
                     "main_bytes,correction_bytes,codec_metadata_bytes,tiles,tiles_with_corrections,values_with_corrections\n";
        for (int i = first; i < argc; ++i) {
            const std::filesystem::path path(argv[i]);
            auto data = read_case(path);
            for (auto mode : {Mode::retained, Mode::on_demand, Mode::packed})
                replay(data, path.filename().string(), mode, true, output.is_open() ? &output : nullptr);
        }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    return 0;
}
