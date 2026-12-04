// Decode grouped FP32 scales and validate complete fixed-INT4 caches byte for byte.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;

class Reader {
public:
    explicit Reader(const Bytes& source) : data(source) {}

    std::uint8_t byte() {
        if (offset == data.size()) throw std::runtime_error("truncated scale cache");
        return data[offset++];
    }

    std::uint32_t word() {
        std::uint32_t value = 0;
        for (unsigned shift = 0; shift < 32; shift += 8)
            value |= static_cast<std::uint32_t>(byte()) << shift;
        return value;
    }

    void copy(Bytes& dst, std::uint64_t count) {
        if (count > remaining()) throw std::runtime_error("truncated key payload");
        dst.insert(dst.end(), data.begin() + offset, data.begin() + offset + count);
        offset += static_cast<std::size_t>(count);
    }

    std::size_t remaining() const { return data.size() - offset; }

private:
    const Bytes& data;
    std::size_t offset = 0;
};

void append_word(Bytes& dst, std::uint32_t word) {
    for (unsigned shift = 0; shift < 32; shift += 8)
        dst.push_back(static_cast<std::uint8_t>(word >> shift));
}

std::vector<std::uint32_t> read_group(Reader& input, unsigned count) {
    std::vector<std::uint32_t> words(count);
    const unsigned width = input.byte();
    if (width == 255) {
        for (auto& word : words) word = input.word();
        return words;
    }
    if (width > 8) throw std::runtime_error("invalid scale group tag");
    const unsigned minimum = input.byte();
    const unsigned lane_bits = 23 + width;
    const std::uint64_t mask = (std::uint64_t{1} << lane_bits) - 1;
    std::uint64_t buffer = 0;
    unsigned available = 0;
    for (auto& word : words) {
        while (available < lane_bits) {
            buffer |= static_cast<std::uint64_t>(input.byte()) << available;
            available += 8;
        }
        const auto lane = static_cast<std::uint32_t>(buffer & mask);
        const unsigned exponent = minimum + (lane >> 23);
        if (exponent == 0 || exponent >= 255) throw std::runtime_error("invalid exponent");
        word = (exponent << 23) | (lane & 0x7fffff);
        buffer >>= lane_bits;
        available -= lane_bits;
    }
    if (buffer != 0) throw std::runtime_error("nonzero scale padding");
    return words;
}

Bytes restore(const Bytes& packed) {
    Reader input(packed);
    const std::uint32_t rows = input.word(), dim = input.word();
    if (rows < 2 || dim == 0) throw std::runtime_error("invalid cache shape");
    Bytes fixed;
    append_word(fixed, rows);
    append_word(fixed, dim);
    const std::uint64_t code_bytes = (std::uint64_t{dim} + 1) / 2;
    std::uint32_t remaining = rows - 1;
    while (remaining) {
        const unsigned count = std::min<std::uint32_t>(remaining, 16);
        for (auto word : read_group(input, count)) {
            append_word(fixed, word);
            input.copy(fixed, code_bytes);
        }
        remaining -= count;
    }
    if (input.remaining() != std::uint64_t{dim} * 4)
        throw std::runtime_error("incorrect current key length");
    input.copy(fixed, input.remaining());
    return fixed;
}

Bytes file_bytes(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read " + path.string());
    Bytes bytes{std::istreambuf_iterator<char>(file), {}};
    if (file.bad()) throw std::runtime_error("read failed for " + path.string());
    return bytes;
}

void self_test() {
    // Four 25-bit lanes, little endian, with a nonzero mantissa in each word.
    const Bytes group{2,127,1,0,0,12,0,0,30,0,0,42,26,9,0};
    const std::vector<std::uint32_t> words{0x3f800001,0x40800006,0x40000007,0x3f812345};
    Reader reader(group);
    if (read_group(reader,4) != words || reader.remaining())
        throw std::runtime_error("packed scale check failed");
    const std::vector<std::uint32_t> special{0x80000000,0x00000001,0x7fc01234,0xff800000};
    Bytes raw{255};
    for (auto word : special) append_word(raw,word);
    Reader raw_reader(raw);
    if (read_group(raw_reader,4) != special || raw_reader.remaining())
        throw std::runtime_error("raw scale check failed");
    for (const Bytes& invalid : std::vector<Bytes>{{9}, {0,127}, {0,255,0,0,0}, {0,127,0,0,128}}) {
        Reader test(invalid);
        try {
            read_group(test,1);
        } catch (const std::runtime_error&) {
            continue;
        }
        throw std::runtime_error("invalid scale group accepted");
    }
    // Entire odd-head-dimension cache with a raw last group.
    Bytes packed, fixed;
    append_word(packed,18);
    append_word(packed,3);
    fixed = packed;
    packed.push_back(255);
    for (unsigned i = 0; i < 16; ++i) append_word(packed,i);
    for (unsigned i = 0; i < 16; ++i) {
        append_word(fixed,i);
        fixed.insert(fixed.end(), {0x10,0x02});
        packed.insert(packed.end(), {0x10,0x02});
    }
    packed.push_back(255);
    append_word(packed,special[0]);
    append_word(fixed,special[0]);
    packed.insert(packed.end(), {3,2});
    fixed.insert(fixed.end(), {3,2});
    packed.insert(packed.end(),12,0);
    fixed.insert(fixed.end(),12,0);
    if (restore(packed) != fixed) throw std::runtime_error("full cache mismatch");
    packed.pop_back();
    try {
        restore(packed);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("truncated current key accepted");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        if (argc < 2) throw std::runtime_error("usage: qozaki_scale_verify CAPTURE_DIR ...");
        std::cout << "capture,packed_key_bytes,restored_key_bytes,identical\n";
        for (int i = 1; i < argc; ++i) {
            const std::filesystem::path dir(argv[i]);
            const auto packed = file_bytes(dir/"packed.bin");
            const auto fixed = file_bytes(dir/"fixed4.bin");
            if (restore(packed) != fixed)
                throw std::runtime_error("full byte comparison failed for " + dir.string());
            std::cout << dir.filename().string() << ',' << packed.size() << ',' << fixed.size() << ",true\n";
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
