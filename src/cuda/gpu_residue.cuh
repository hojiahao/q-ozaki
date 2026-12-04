#ifndef OZAKI_LOCAL_GPU_RESIDUE_CUH
#define OZAKI_LOCAL_GPU_RESIDUE_CUH

#include <cuda_runtime.h>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace ozgpu {
constexpr int max_q = 54;
constexpr int limbs = 11;  // product of all primes <= 251 occupies 335 bits
struct Tables {
    int prime[max_q], inverse[max_q], radix[max_q], used[max_q + 1];
    unsigned product[max_q + 1][limbs], half[max_q + 1][limbs];
    unsigned char power2[max_q][251];
};
static __device__ __constant__ Tables tables;

inline cudaError_t setup() {
    Tables t{};
    t.product[0][0] = 1;
    t.used[0] = 1;
    int c = 0;
    for (int p = 251; p >= 2; --p) {
        bool prime = true;
        for (int d = 2; d * d <= p; ++d) {
            if (p % d == 0) { prime = false; break; }
        }
        if (!prime) continue;
        t.prime[c] = p;
        t.radix[c] = static_cast<int>((1ULL << 32) % p);
        unsigned rem = 0;
        for (int j = t.used[c] - 1; j >= 0; --j)
            rem = (rem * t.radix[c] + t.product[c][j] % p) % p;
        int inv = 1;
        while ((inv * rem) % p != 1) ++inv;
        t.inverse[c] = inv;
        unsigned v = 1;
        for (int j = 0; j < p; ++j) {
            t.power2[c][j] = static_cast<unsigned char>(v);
            v = v * 2 % p;
        }
        unsigned long long carry = 0;
        int used = 1;
        for (int j = 0; j < limbs; ++j) {
            const auto next = static_cast<unsigned long long>(t.product[c][j]) * p + carry;
            t.product[c+1][j] = static_cast<unsigned>(next);
            carry = next >> 32;
            if (t.product[c+1][j]) used = j + 1;
        }
        t.used[c+1] = used;
        for (int j = 0; j < limbs; ++j) {
            t.half[c+1][j] = t.product[c+1][j] >> 1;
            if (j+1 < limbs) t.half[c+1][j] |= t.product[c+1][j+1] << 31;
        }
        ++c;
    }
    if (c != max_q) return cudaErrorInvalidValue;
    return cudaMemcpyToSymbol(tables, &t, sizeof(t));
}

struct Value {
    unsigned long long sig;
    int exp;
    bool negative;
};
static __device__ __forceinline__ Value decompose(double x) {
    const auto bits = static_cast<unsigned long long>(__double_as_longlong(x));
    const int field = static_cast<int>((bits >> 52) & 2047);
    auto sig = bits & ((1ULL << 52) - 1);
    if (field) sig |= 1ULL << 52;
    return {sig, field ? field - 1075 : -1074, (bits >> 63) != 0};
}

static __global__ void scan_kernel(const double* x, int k, int* widths, int* scales) {
    constexpr int threads = 128;
    __shared__ int mins[threads], maxs[threads];
    const int row = blockIdx.x, lane = threadIdx.x;
    int lo = INT_MAX, hi = INT_MIN;
    for (unsigned j = lane; j < static_cast<unsigned>(k); j += threads) {
        const auto v = decompose(x[static_cast<std::size_t>(row) * k + j]);
        if (!v.sig) continue;
        lo = min(lo, v.exp + __ffsll(v.sig)-1);
        hi = max(hi, v.exp + 63 - __clzll(v.sig));
    }
    mins[lane] = lo;
    maxs[lane] = hi;
    __syncthreads();
    for (int offset = threads / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            mins[lane] = min(mins[lane], mins[lane + offset]);
            maxs[lane] = max(maxs[lane], maxs[lane + offset]);
        }
        __syncthreads();
    }
    if (!lane) {
        bool zero = maxs[0] < mins[0];
        widths[row] = zero ? 0 : maxs[0] - mins[0] + 1;
        scales[row] = zero ? 0 : mins[0];
    }
}

inline cudaError_t scan(const double* x, int rows, int k, int* width, int* scale,
                        cudaStream_t s = 0) {
    if (rows < 0 || k < 0) return cudaErrorInvalidValue;
    if (rows == 0) return cudaSuccess;
    scan_kernel<<<rows,128,0,s>>>(x,k,width,scale);
    return cudaGetLastError();
}

static __global__ void pack_kernel(const double* x, int k, const int* scales,
                                   const int* ids, int nr, int pr, int kpad, int q,
                                   signed char* dst) {
    const int c = blockIdx.y;
    const std::size_t plane_size = static_cast<std::size_t>(pr) * kpad;
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= plane_size || c >= q) return;
    const int row = index / kpad, col = index % kpad;
    int rem = 0;
    if (row < nr && col < k) {
        const int src = ids ? ids[row] : row;
        const auto v = decompose(x[static_cast<std::size_t>(src) * k + col]);
        if (v.sig) {
            const int trailing = __ffsll(v.sig)-1;
            const int shift = v.exp + trailing - scales[src]; // nonnegative for whole-row scan
            const unsigned long long sig = v.sig >> trailing;
            const unsigned p = tables.prime[c];
            if (p == 2) rem = shift == 0 ? static_cast<int>(sig & 1) : 0;
            else {
                const unsigned residue = (static_cast<unsigned>(sig >> 32) % p * tables.radix[c] +
                                          static_cast<unsigned>(sig) % p) % p;
                rem = residue * tables.power2[c][shift % (p - 1)] % p;
            }
            if (v.negative) rem = -rem;
            if (rem > static_cast<int>(p/2)) rem -= p;
            if (rem < -static_cast<int>(p/2)) rem += p;
        }
    }
    dst[static_cast<std::size_t>(c) * plane_size + index] = static_cast<signed char>(rem);
}

inline cudaError_t pack(const double* x, int k, const int* scale, const int* ids,
                        int nr, int padded_rows, int kpad, int q, signed char* out,
                        cudaStream_t s = 0) {
    if (q < 0 || q > max_q || k < 0 || nr < 0 || padded_rows < nr || kpad < k)
        return cudaErrorInvalidValue;
    if (!q || !padded_rows || !kpad) return cudaSuccess;
    const auto total = static_cast<std::size_t>(padded_rows) * kpad;
    dim3 grid(static_cast<unsigned>((total + 255) / 256), static_cast<unsigned>(q));
    pack_kernel<<<grid,256,0,s>>>(x,k,scale,ids,nr,padded_rows,kpad,q,out);
    return cudaGetLastError();
}

// Garner reconstruction in unsigned base 2^32. Each iteration extends a
// representative in [0, P_c) to [0, P_(c+1)), with exact integer carries.
static __device__ __forceinline__ bool centered_negative(const unsigned* x, int q) {
    for (int j = tables.used[q] - 1; j >= 0; --j) {
        if (x[j] != tables.half[q][j]) return x[j] > tables.half[q][j];
    }
    return false;
}
static __device__ __forceinline__ unsigned word(const unsigned* x, int i) {
    return (i >= 0 && i < limbs) ? x[i] : 0U;
}
static __device__ __forceinline__ unsigned long long round_bits(const unsigned* mag, int exponent,
                                                               bool negative) {
    const unsigned long long sign = static_cast<unsigned long long>(negative) << 63;
    constexpr unsigned long long inf = 0x7ff0000000000000ULL;
    int j = limbs - 1;
    while (j >= 0 && !mag[j]) --j;
    if (j < 0) return 0;
    int highest = 32*j + 31 - __clz(mag[j]) + exponent;
    if (highest > 1023) return sign | inf;
    if (highest < -1075) return sign;
    const int quantum = highest < -1022 ? -1074 : highest - 52;
    const int shift = quantum - exponent;
    unsigned long long out;
    if (shift <= 0) {
        out = (static_cast<unsigned long long>(mag[1]) << 32 | mag[0]) << -shift;
    } else {
        const int low = shift / 32, offset = shift % 32;
        out = (static_cast<unsigned long long>(word(mag,low+1)) << 32) | word(mag,low);
        out >>= offset;
        if (offset) out |= static_cast<unsigned long long>(word(mag,low+2)) << (64-offset);
        const int halfway = (shift-1)/32, bit = (shift-1)%32;
        const unsigned w = word(mag,halfway);
        if ((w >> bit) & 1U) {
            bool sticky = (w & ((1U << bit)-1)) != 0;
            for (int i = 0; i < halfway && !sticky; ++i) sticky = word(mag,i) != 0;
            if (sticky || (out & 1ULL)) ++out;
        }
    }
    if (highest < -1022) return sign | out;
    if (out == (1ULL << 53)) {
        out >>= 1;
        if (++highest > 1023) return sign | inf;
    }
    return sign | (static_cast<unsigned long long>(highest+1023) << 52) | (out - (1ULL << 52));
}

static __global__ void recover_kernel(const int* planes, int pm, int pn, int nr, int nc,
                                      int q, const int* rows, const int* cols,
                                      const int* ascale, const int* bscale, double* out,
                                      int out_cols) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(nr) * nc) return;
    const int r = i % nr, c = i / nr;
    const auto slot = static_cast<std::size_t>(c) * pm + r;
    const auto stride = static_cast<std::size_t>(pm) * pn;
    unsigned x[limbs]{};
    for (int t = 0; t < q; ++t) {
        const unsigned p = tables.prime[t];
        int target = planes[static_cast<std::size_t>(t)*stride + slot] % static_cast<int>(p);
        if (target < 0) target += p;
        unsigned prev = 0;
        for (int j = tables.used[t] - 1; j >= 0; --j)
            prev = (prev * tables.radix[t] + x[j] % p) % p;
        const unsigned delta = ((target + p - prev) * tables.inverse[t]) % p;
        unsigned long long carry = 0;
        for (int j = 0; j < tables.used[t+1]; ++j) {
            const auto next = static_cast<unsigned long long>(tables.product[t][j]) * delta +
                              x[j] + carry;
            x[j] = static_cast<unsigned>(next);
            carry = next >> 32;
        }
    }
    bool negative = centered_negative(x,q);
    if (negative) {
        unsigned long long borrow = 0;
        for (int j = 0; j < tables.used[q]; ++j) {
            const auto sub = static_cast<unsigned long long>(x[j]) + borrow;
            const unsigned a = tables.product[q][j];
            x[j] = static_cast<unsigned>(a - sub);
            borrow = a < sub;
        }
    }
    const int ri = rows ? rows[r] : r, ci = cols ? cols[c] : c;
    const auto bits = round_bits(x,ascale[ri]+bscale[ci],negative);
    out[static_cast<std::size_t>(ri)*out_cols + ci] = __longlong_as_double(static_cast<long long>(bits));
}

inline cudaError_t recover(const int* planes, int pm, int pn, int nr, int nc, int q,
                           const int* ids_r, const int* ids_c,
                           const int* scale_a, const int* scale_b, double* out,
                           int out_cols, cudaStream_t s = 0) {
    if (q < 0 || q > max_q || nr < 0 || nc < 0 || pm < nr || pn < nc)
        return cudaErrorInvalidValue;
    if (!nr || !nc) return cudaSuccess;
    const auto total = static_cast<std::size_t>(nr) * nc;
    recover_kernel<<<static_cast<unsigned>((total+127)/128),128,0,s>>>(
        planes,pm,pn,nr,nc,q,ids_r,ids_c,scale_a,scale_b,out,out_cols);
    return cudaGetLastError();
}
} // namespace ozgpu
#endif
