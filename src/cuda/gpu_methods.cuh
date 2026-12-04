#pragma once

#include "gpu_residue.cuh"
#include "gpu_wide.cuh"
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ozbench {

enum class Method { global, tile16, group8, native, automatic, group4, group16, group32 };

namespace detail {
inline void cuda_check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

inline void blas_check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(status));
}

class BlasHandle {
public:
    BlasHandle() { blas_check(cublasCreate(&value), "cublasCreate"); }
    ~BlasHandle() { cublasDestroy(value); }
    BlasHandle(const BlasHandle&) = delete;
    BlasHandle& operator=(const BlasHandle&) = delete;
    cublasHandle_t value{};
};

template <class T> class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (value) cudaFree(value); }
    void reserve(std::size_t count) {
        if (count <= capacity) return;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("device buffer exceeds size_t");
        T* fresh{};
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&fresh), count * sizeof(T)), "cudaMalloc");
        if (value) cudaFree(value);
        value = fresh;
        capacity = count;
    }
    T* value{};
private:
    std::size_t capacity{};
};

inline int padded(int n, int unit) {
    if (n <= 0 || n > std::numeric_limits<int>::max() - (unit - 1))
        throw std::range_error("dimensions must be positive and fit the padded cuBLAS int API");
    return (n + unit - 1) / unit * unit;
}

struct Group {
    int width{};
    int count{};
    int pad{};
    int id_start{};
    int channels{};
    std::size_t plane_start{};
};

struct Partition {
    std::vector<Group> groups;
    std::vector<int> ids;
    std::size_t elements{};
};

using ConfigCache = std::map<std::pair<int, int>, int>;

// Build the strict signed CRT bound 2*k*(2^a-1)*(2^b-1). The last
// word allows multiplication by 2*k without overflowing the comparison.
inline int channels(int a, int b, int k, const ozgpu::Tables& tables) {
    if (!a || !b) return 0;
    if (a + b > 32 * ozgpu::limbs ||
        static_cast<long long>(k) * 125 * 125 > std::numeric_limits<int>::max()) return -1;
    using Wide = std::array<std::uint32_t, ozgpu::limbs + 1>;
    Wide value{}, sub{};
    for (int i = 0; i < a; ++i) {
        value[(i+b)/32] |= 1u << ((i+b)%32);
        sub[i/32] |= 1u << (i%32);
    }
    std::uint64_t borrow = 0;
    for (std::size_t w = 0; w < value.size(); ++w) {
        const std::uint64_t minuend = value[w];
        const std::uint64_t subtrahend = static_cast<std::uint64_t>(sub[w]) + borrow;
        value[w] = static_cast<std::uint32_t>(minuend - subtrahend);
        borrow = minuend < subtrahend;
    }
    std::uint64_t carry = 0;
    for (auto& word : value) {
        const std::uint64_t product = word * (2ULL * k) + carry;
        word = static_cast<std::uint32_t>(product);
        carry = product >> 32;
    }
    if (value.back() || carry) return -1;
    for (int q = 1; q <= ozgpu::max_q; ++q) {
        for (int w = ozgpu::limbs-1; w >= 0; --w) {
            if (tables.product[q][w] > value[w]) return q;
            if (tables.product[q][w] < value[w]) break;
        }
    }
    return -1;
}

inline int get_channels(int a, int b, int k, ConfigCache& cache, const ozgpu::Tables& tables) {
    auto [it, inserted] = cache.emplace(std::make_pair(std::min(a,b), std::max(a,b)), 0);
    if (inserted) it->second = channels(a, b, k, tables);
    return it->second;
}

inline Partition partition(const std::vector<int>& widths, Method method) {
    int bucket_width = 0;
    switch (method) {
        case Method::group4: bucket_width = 4; break;
        case Method::group8: bucket_width = 8; break;
        case Method::group16: bucket_width = 16; break;
        case Method::group32: bucket_width = 32; break;
        default: break;
    }
    std::map<int, std::vector<int>> by_key;
    for (int i = 0; i < static_cast<int>(widths.size()); ++i) {
        int key = 0;
        if (method == Method::tile16) key = i / 16;
        if (bucket_width) key = (widths[i] + bucket_width - 1) / bucket_width;
        by_key[key].push_back(i);
    }
    Partition p;
    p.ids.reserve(widths.size());
    for (const auto& entry : by_key) {
        const auto& ids = entry.second;
        Group g;
        g.count = static_cast<int>(ids.size());
        // 16 rows per tile; hence all operand pointers for GEMM remain aligned.
        g.pad = padded(g.count, 16);
        g.id_start = static_cast<int>(p.ids.size());
        for (int index : ids) g.width = std::max(g.width, widths[index]);
        p.groups.push_back(g);
        p.ids.insert(p.ids.end(), ids.begin(), ids.end());
    }
    return p;
}

// Both costs use the padded dimensions actually sent to cuBLAS. Constants
// were frozen on the A100 controls before the held-out rectangles were run.
inline bool prefer_grouped(const Partition& rows, const Partition& cols,
                           int m, int n, int k, int kpad, ConfigCache& cache,
                           const ozgpu::Tables& basis) {
    const auto rectangles = rows.groups.size() * cols.groups.size();
    if (rectangles == 1) return false;
    const int wide = get_channels(rows.groups.back().width, cols.groups.back().width, k, cache, basis);
    if (wide <= 0) return false;
    const double uniform = static_cast<double>(padded(m,16)) * padded(n,16) * kpad * wide;
    double grouped = 0.0;
    for (const auto& r : rows.groups) {
        for (const auto& c : cols.groups) {
            const int q = get_channels(r.width,c.width,k,cache,basis);
            if (q < 0) return false;
            grouped += static_cast<double>(r.pad) * c.pad * kpad * q;
        }
    }
    return uniform - grouped > 0.06 * uniform + 350000000.0 * (rectangles - 1);
}

inline void assign_offsets(Partition& p, int kpad) {
    for (auto& g : p.groups) {
        g.plane_start = p.elements;
        p.elements += static_cast<std::size_t>(g.pad) * kpad * g.channels;
    }
}

struct Side {
    Buffer<int> width, scale, ids;
    Buffer<signed char> packed;
    std::vector<int> host_width;

    void reserve(int n) {
        width.reserve(n);
        scale.reserve(n);
        ids.reserve(n);
        host_width.resize(n);
    }
    void read_widths() {
        cuda_check(cudaMemcpy(host_width.data(), width.value, host_width.size() * sizeof(int),
                              cudaMemcpyDeviceToHost), "read exponent widths");
    }
    void upload_ids(const Partition& p) {
        cuda_check(cudaMemcpy(ids.value, p.ids.data(), p.ids.size() * sizeof(int),
                              cudaMemcpyHostToDevice), "upload row or column permutation");
    }
    void pack_group(const double* x, const Group& g, int k, int kpad) {
        if (!g.channels) return;
        cuda_check(ozgpu::pack(x, k, scale.value, ids.value + g.id_start,
                               g.count, g.pad, kpad, g.channels, packed.value + g.plane_start),
                   "permute and encode residues");
    }
    void pack_groups(const double* x, const Partition& p, int k, int kpad) {
        packed.reserve(std::max<std::size_t>(1, p.elements));
        upload_ids(p);
        for (const auto& g : p.groups) {
            pack_group(x,g,k,kpad);
        }
    }
};

}  // namespace detail

// Inputs remain device-resident, A stored row-major m x k and B-transpose
// row-major n x k. Every run rescans and replans; only storage is reusable.
// The caller should warm up each scheme before measuring the steady state.
class GpuMethods {
public:
    GpuMethods(int m, int n, int k, int max_slab_rows = std::numeric_limits<int>::max(),
               int panel_size = 0)
        : m_(m), n_(n), k_(k), kpad_(detail::padded(k,32)), max_slab_rows_(max_slab_rows),
          panel_size_(panel_size) {
        detail::padded(m,16);
        detail::padded(n,16);
        if (max_slab_rows_ != std::numeric_limits<int>::max() &&
            (max_slab_rows_ < 16 || max_slab_rows_ % 16))
            throw std::invalid_argument("slab rows must be a positive multiple of 16");
        if (panel_size_ < 0 || panel_size_ % 16 ||
            (panel_size_ && max_slab_rows_ != std::numeric_limits<int>::max()))
            throw std::invalid_argument("panel size must be a multiple of 16 and used without slab rows");
        detail::cuda_check(ozgpu::setup(), "initialize GPU CRT constants");
        detail::cuda_check(cudaMemcpyFromSymbol(&basis_, ozgpu::tables, sizeof(basis_)),
                           "read modulus products for host planner");
        left_.reserve(m);
        right_.reserve(n);
    }

    int fallback_rectangles() const { return fallback_count_; }
    Method selected() const { return selected_; }
    int batch_calls() const { return batch_calls_; }
    int low_precision_products() const { return low_precision_products_; }

    void run(Method method, const double* a, const double* bt, double* out) {
        selected_ = method;
        fallback_count_ = 0;
        batch_calls_ = 0;
        low_precision_products_ = 0;
        if (method == Method::native) {
            const double one = 1.0, zero = 0.0;
            // C row-major = C^T column-major. The two row storages are (k,n) and (k,m).
            detail::blas_check(cublasDgemm(blas_.value, CUBLAS_OP_T, CUBLAS_OP_N,
                                          n_, m_, k_, &one, bt, k_, a, k_, &zero, out, n_),
                               "native DGEMM");
            detail::cuda_check(cudaStreamSynchronize(nullptr), "finish native DGEMM");
            return;
        }
        detail::cuda_check(ozgpu::scan(a, m_, k_, left_.width.value, left_.scale.value), "scan A");
        detail::cuda_check(ozgpu::scan(bt, n_, k_, right_.width.value, right_.scale.value), "scan B");
        left_.read_widths();
        right_.read_widths();

        detail::ConfigCache cache;
        const bool evaluate_buckets = method == Method::automatic &&
            static_cast<double>(m_) * n_ * k_ >= 64000000.0;
        if (method == Method::automatic) selected_ = evaluate_buckets ? Method::group8 : Method::global;
        auto rows = detail::partition(left_.host_width, selected_);
        auto cols = detail::partition(right_.host_width, selected_);
        if (evaluate_buckets && !detail::prefer_grouped(rows,cols,m_,n_,k_,kpad_,cache,basis_)) {
            selected_ = Method::global;
            rows = detail::partition(left_.host_width, selected_);
            cols = detail::partition(right_.host_width, selected_);
        }
        std::vector<int> qplan;
        qplan.reserve(rows.groups.size() * cols.groups.size());
        std::size_t largest = 1;
        for (auto& r : rows.groups) {
            for (auto& c : cols.groups) {
                const int q = detail::get_channels(r.width, c.width, k_, cache, basis_);
                qplan.push_back(q);
                if (q <= 0) continue;
                r.channels = std::max(r.channels, q);
                c.channels = std::max(c.channels, q);
                const int slab_pad = std::min(r.pad, max_slab_rows_);
                largest = std::max(largest, static_cast<std::size_t>(slab_pad) * c.pad * q);
            }
        }
        if (panel_size_) {
            run_panels(a,bt,out,rows,cols,qplan);
            detail::cuda_check(cudaStreamSynchronize(nullptr), "finish panels");
            return;
        }
        // Prepare each input group once, to the largest q any of its CRT rectangles uses.
        detail::assign_offsets(rows, kpad_);
        detail::assign_offsets(cols, kpad_);
        left_.pack_groups(a, rows, k_, kpad_);
        right_.pack_groups(bt, cols, k_, kpad_);
        sums_.reserve(largest);
        std::size_t i = 0;
        for (const auto& r : rows.groups) {
            for (const auto& c : cols.groups) {
                int q = qplan[i++];
                if (q < 0) {
                    ++fallback_count_;
                    ozwide::rectangle(a, bt, out, m_, n_, k_,
                        left_.ids.value + r.id_start, right_.ids.value + c.id_start,
                        r.count, c.count);
                    continue;
                }
                // Slice only output rows. Packing and the CRT precision decision
                // span the original group; every inner product still uses all K terms.
                int first = 0;
                while (first < r.count) {
                    const int rows = std::min(r.count - first, max_slab_rows_);
                    const int pm = detail::padded(rows,16);
                    if (q) run_residue_gemm(r, c, q, first, pm);
                    detail::cuda_check(ozgpu::recover(sums_.value, pm, c.pad, rows, c.count,
                        q, left_.ids.value + r.id_start + first, right_.ids.value + c.id_start,
                        left_.scale.value, right_.scale.value, out, n_), "recover and scatter");
                    first += rows;
                }
            }
        }
        detail::cuda_check(cudaStreamSynchronize(nullptr), "finish residue GEMM and recovery");
    }

private:
    detail::Group panel(const detail::Group& g, int first) const {
        auto part = g;
        part.count = std::min(panel_size_, g.count-first);
        part.pad = detail::padded(part.count,16);
        part.id_start += first;
        part.plane_start = 0;
        return part;
    }

    void reserve_panel(detail::Side& side, const detail::Partition& p) {
        std::size_t elements = 1;
        for (const auto& g : p.groups)
            elements = std::max(elements, static_cast<std::size_t>(std::min(g.pad,panel_size_)) *
                                          kpad_ * g.channels);
        side.packed.reserve(elements);
        side.upload_ids(p);
    }

    void run_panels(const double* a, const double* bt, double* out, const detail::Partition& rows,
                    const detail::Partition& cols, const std::vector<int>& qplan) {
        reserve_panel(left_,rows);
        reserve_panel(right_,cols);
        // Allocate once for the largest actual panel pair. Each pair uses
        // that group's q, selected from the complete input before staging.
        std::size_t largest = 1, i = 0;
        for (const auto& r : rows.groups) {
            for (const auto& c : cols.groups) {
                const int q = qplan[i++];
                if (q > 0) largest = std::max(largest, static_cast<std::size_t>(std::min(r.pad,panel_size_)) *
                                               std::min(c.pad,panel_size_) * q);
            }
        }
        sums_.reserve(largest);
        for (std::size_t ri = 0; ri < rows.groups.size(); ++ri) {
            const auto& rg = rows.groups[ri];
            for (int row = 0; row < rg.count;) {
                auto r = panel(rg,row);
                left_.pack_group(a,r,k_,kpad_);
                for (std::size_t ci = 0; ci < cols.groups.size(); ++ci) {
                    const auto& cg = cols.groups[ci];
                    const int q = qplan[ri * cols.groups.size() + ci];
                    for (int col = 0; col < cg.count;) {
                        auto c = panel(cg,col);
                        col += c.count;
                        const int* rids = left_.ids.value + r.id_start;
                        const int* cids = right_.ids.value + c.id_start;
                        if (q < 0) {
                            ++fallback_count_;
                            ozwide::rectangle(a,bt,out,m_,n_,k_,rids,cids,r.count,c.count);
                            continue;
                        }
                        if (q) {
                            c.channels = q;
                            right_.pack_group(bt,c,k_,kpad_);
                            run_residue_gemm(r,c,q,0,r.pad);
                        }
                        detail::cuda_check(ozgpu::recover(sums_.value,r.pad,c.pad,r.count,c.count,
                            q,rids,cids,left_.scale.value,right_.scale.value,out,n_), "recover and scatter panel");
                    }
                }
                row += r.count;
            }
        }
    }

    void run_residue_gemm(const detail::Group& r, const detail::Group& c, int q,
                          int first, int pm) {
        ++batch_calls_;
        low_precision_products_ += q;
        static_assert(sizeof(int) == 4, "cuBLAS INT32 workspace needs a 32-bit int");
        const int one = 1, zero = 0;
        const long long stride_a = static_cast<long long>(kpad_) * r.pad;
        const long long stride_b = static_cast<long long>(kpad_) * c.pad;
        const long long stride_c = static_cast<long long>(pm) * c.pad;
        const std::size_t row_offset = static_cast<std::size_t>(first) * kpad_;
        // One independent INT8 x INT8 -> INT32 product per modulus, with
        // zero-extended K padding. Column-major output is pm x pn per plane.
        detail::blas_check(cublasGemmStridedBatchedEx(blas_.value, CUBLAS_OP_T, CUBLAS_OP_N,
            pm, c.pad, kpad_, &one,
            left_.packed.value + r.plane_start + row_offset, CUDA_R_8I, kpad_, stride_a,
            right_.packed.value + c.plane_start, CUDA_R_8I, kpad_, stride_b,
            &zero, sums_.value, CUDA_R_32I, pm, stride_c, q,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "modular strided-batched INT8 GEMM");
    }

    int m_, n_, k_, kpad_, max_slab_rows_, panel_size_;
    Method selected_{Method::global};
    int fallback_count_{}, batch_calls_{}, low_precision_products_{};
    ozgpu::Tables basis_{};
    detail::BlasHandle blas_;
    detail::Side left_, right_;
    detail::Buffer<int> sums_;
};

} // namespace ozbench
