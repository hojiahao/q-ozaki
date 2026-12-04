#include "qozaki_residue_fixture.hpp"
#include "qozaki_residue_input.hpp"

namespace qozaki {
DecodeFixture make_decode_fixture(const std::filesystem::path& file) {
    auto data = read_case(file);
    const auto plan = make_plan(data);
    DecodeFixture result;
    result.plane_length = static_cast<std::uint32_t>(data.a.front().size());
    auto append = [&](const Rows& rows, const std::vector<PlanRow>& plans) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            for (int c = 0; c < plans[i].required; ++c) {
                const auto plane = generate(rows[i], plans[i].profile.scale, residue::moduli().prime[c]);
                result.dense.insert(result.dense.end(), plane.begin(), plane.end());
                for (std::size_t j = 0; j < plane.size(); j += tile_length) {
                    const auto n = std::min(tile_length, plane.size()-j);
                    Plane tile(plane.begin()+j, plane.begin()+j+n);
                    CodecStats stats;
                    auto payload = pack(tile, stats);
                    if (result.packed.size() > UINT32_MAX - payload.size())
                        throw std::length_error("packed fixture exceeds 32-bit tile offsets");
                    result.offsets.push_back(static_cast<std::uint32_t>(result.packed.size()));
                    result.packed.insert(result.packed.end(), payload.begin(), payload.end());
                }
            }
        }
    };
    append(data.a, plan.left);
    append(data.bt, plan.right);
    if (result.dense.empty()) throw std::runtime_error("matrix needs no residue planes");
    return result;
}
} // namespace qozaki
