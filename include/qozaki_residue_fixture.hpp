#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

namespace qozaki {
struct DecodeFixture {
    std::vector<std::int8_t> dense;
    std::vector<std::uint8_t> packed;
    std::vector<std::uint32_t> offsets;
    std::uint32_t plane_length = 0;
};
// DecodeFixture contains only the residue planes selected by the 32-bit bins.
DecodeFixture make_decode_fixture(const std::filesystem::path& file);
} // namespace qozaki
