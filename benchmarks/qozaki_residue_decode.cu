#include "qozaki_residue_fixture.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <charconv>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct DeviceBuffer {
    T* p = nullptr;
    explicit DeviceBuffer(std::size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&p), n*sizeof(T))); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(p); }
    void upload(const std::vector<T>& v) { check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); }
};
struct Event {
    cudaEvent_t event;
    Event() { check(cudaEventCreate(&event)); }
    Event(const Event&) = delete;
    ~Event() { cudaEventDestroy(event); }
};

__device__ unsigned nibble(const std::uint8_t* stream, unsigned i) {
    return (stream[i/2] >> (4*(i%2))) & 15;
}

// One warp per tile, two signed residues per lane on full 64-element tiles.
__global__ void decode(const std::uint8_t* packed, const std::uint32_t* offsets,
                       std::int8_t* output, std::size_t tiles, std::size_t k) {
    const auto thread = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const auto tile = thread/32;
    if (tile >= tiles) return;
    const auto per_plane = (k+63)/64;
    const auto start = (tile%per_plane)*64;
    const unsigned n = static_cast<unsigned>(k-start < 64 ? k-start : 64);
    const auto* begin = packed + offsets[tile];
    const auto* low = begin + 1;
    const auto* extra = low + (n+1)/2;
    const unsigned mode = *begin;
    for (unsigned j = threadIdx.x%32; j < n; j += 32) {
        unsigned z = nibble(low, j);
        if (mode == 2) z |= nibble(extra, j) << 4;
        if (mode == 1 && (extra[j/8] & (1U << (j%8)))) {
            unsigned rank = 0;
            for (unsigned b = 0; b < j/8; ++b) rank += __popc(static_cast<unsigned>(extra[b]));
            rank += __popc(extra[j/8] & ((1U << (j%8))-1));
            z |= nibble(extra+(n+7)/8, rank) << 4;
        }
        const int mag = static_cast<int>(z/2);
        output[(tile/per_plane)*k + start+j] = static_cast<std::int8_t>((z&1) ? -mag-1 : mag);
    }
}

int positive(const char* arg) {
    std::string s(arg);
    int value = 0;
    auto conversion = std::from_chars(s.data(),s.data()+s.size(),value);
    if (conversion.ec != std::errc{} || conversion.ptr != s.data()+s.size() || value <= 0)
        throw std::invalid_argument("expected a positive integer");
    return value;
}

void measure(const char* input, int rounds, int launches) {
    const auto f = qozaki::make_decode_fixture(input);
    DeviceBuffer<std::int8_t> dense(f.dense.size()), out(f.dense.size());
    DeviceBuffer<std::uint8_t> packed(f.packed.size());
    DeviceBuffer<std::uint32_t> offsets(f.offsets.size());
    dense.upload(f.dense);
    packed.upload(f.packed);
    offsets.upload(f.offsets);
    int device;
    check(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,device));
    constexpr unsigned threads = 128;
    const auto blocks = (f.offsets.size()+3)/4;
    if (blocks > static_cast<std::size_t>(prop.maxGridSize[0]))
        throw std::length_error("fixture exceeds device launch dimensions");

    auto run = [&](bool unpack) {
        if (unpack) {
            decode<<<static_cast<unsigned>(blocks),threads>>>(packed.p,offsets.p,out.p,
                                                              f.offsets.size(),f.plane_length);
            check(cudaPeekAtLastError());
        } else {
            check(cudaMemcpyAsync(out.p,dense.p,f.dense.size(),cudaMemcpyDeviceToDevice));
        }
    };
    for (bool unpack : {false,true}) {
        // The poison guarantees that a skipped write cannot inherit a correct
        // value from the other implementation for this position.
        std::vector<std::int8_t> poison(f.dense);
        for (auto& x : poison) x = static_cast<std::int8_t>(~x);
        out.upload(poison);
        run(unpack);
        std::vector<std::int8_t> verified(f.dense.size());
        check(cudaMemcpy(verified.data(),out.p,verified.size(),cudaMemcpyDeviceToHost));
        if (verified != f.dense) throw std::runtime_error("GPU output differs from exact operand bytes");
        for (int k = 0; k < 5; ++k) run(unpack);
    }
    check(cudaDeviceSynchronize());
    Event start, end;
    std::cout << "input,device,round,position,path,launches,dense_bytes,packed_payload_bytes,"
                 "packed_offset_bytes,decoded_output_bytes,ms_per_launch\n";
    for (int round = 0; round < rounds; ++round) {
        for (int pos = 0; pos < 2; ++pos) {
            const bool unpack = (round%2) != pos;
            check(cudaEventRecord(start.event));
            for (int iter = 0; iter < launches; ++iter) run(unpack);
            check(cudaEventRecord(end.event));
            check(cudaEventSynchronize(end.event));
            float ms;
            check(cudaEventElapsedTime(&ms,start.event,end.event));
            std::cout << std::filesystem::path(input).filename().string() << ',' << prop.name << ','
                      << round << ',' << pos << ',' << (unpack ? "packed-decode" : "dense-device-copy")
                      << ',' << launches << ',' << f.dense.size() << ',' << f.packed.size()
                      << ',' << f.offsets.size()*sizeof(std::uint32_t) << ',' << f.dense.size()
                      << ',' << ms/launches << '\n';
        }
    }
}
} // namespace

int main(int argc,char** argv) {
    if (argc < 2 || argc > 4) {
        std::cerr << "usage: qozaki_residue_decode_gpu INPUT.bin [rounds=10] [launches_per_round=50]\n";
        return 2;
    }
    try {
        measure(argv[1],argc >= 3 ? positive(argv[2]) : 10,argc >= 4 ? positive(argv[3]) : 50);
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
