# Build and run

## CPU correctness

The CPU build needs a C++17 compiler with GCC/Clang integer bit-count builtins, IEEE 754 binary64, CMake 3.18 or later, and Boost.Multiprecision. The tests also use the MPFR and GMP development packages. On Debian or Ubuntu the relevant packages are cmake, g++, make, libboost-dev, libmpfr-dev, and libgmp-dev. Run from the repository root.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
(cd build && ctest --output-on-failure)
```

The CPU verification environment was Ubuntu 26.04.1 LTS, x86-64, GNU C++ 15.2.0, CMake 4.2.3, Boost 1.90, MPFR 4.2.2, and GMP 6.3.0. Use `-DBUILD_TESTING=OFF` to build the CPU code without MPFR/GMP tests. The matched-input comparison covers A100, H100 NVL, H200, B200, B300 and RTX PRO 6000.

The `ozaki_gemm` CMake library exposes `ozaki::matmul` through `include/matmul.hpp`. Supply row-major A and B and the dimensions m, n, k for the product of an m-by-k and a k-by-n matrix. A bin width of 0 selects one uniform plan. Width 8 or 32 groups rows and columns in bins of that many bits. The width specifies the grouping rule. Each rectangle chooses enough CRT moduli to certify its signed dot products. The CPU driver falls back to exact multiprecision integer products if the available modulus basis is insufficient.

To replay a small self-contained case with every output checked, use a new output path.

```sh
mkdir -p runs
build/generate_rect runs/smoke.bin sparsehard 16 16 16 20261204 256
build/residue_replay runs/smoke.bin
```

The case file has four native little-endian uint32 values (m, n, k, reference count), row-major binary64 A, row-major binary64 B-transpose, and reference pairs of uint64 output index and once-rounded binary64 bits. Interpret an output index as i*n+j. The Gram examples elsewhere in the artifact have the same on-disk layout. Cross-platform regeneration of normal draws may depend on the C++ standard library's implementation.

## CUDA benchmark for the four-policy comparison

Use a CUDA toolkit with cuBLAS, a compatible NVIDIA GPU and driver, and a CUDA-supported host compiler. The historical experiments used an NVIDIA A100-SXM4-80GB and CUDA 12.8. The local CPU build machine had no nvcc and no NVIDIA device. The following commands select the historical A100 architecture. Set CMAKE_CUDA_ARCHITECTURES to 90 for H100 or H200, 100 for B200, 103 for B300, or 120 for RTX PRO 6000 Blackwell when using a toolkit that supports that target. They require a pre-existing case file, for example the smoke input above.

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DOZAKI_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-cuda --parallel 2 --target gpu_bench
CUDA_VISIBLE_DEVICES=0 build-cuda/gpu_bench 11 runs/smoke-timing.csv \
  --methods=global,group8,group32,auto --paired-warmup runs/smoke.bin
```

The benchmark accepts several binary inputs after the flags. Give each new run its own output CSV path. Each measured round randomizes method order and warms up the selected method immediately before timing it. The operands are already on the device. Host-side planning, device work, reconstruction and synchronization are inside the interval. The later sample check is outside the interval. Each CSV row records the shape, method, round, time in milliseconds, check count, mismatches, and selected plan. The full input archive and hardware details matter for comparing timings.

The CUDA dispatch also includes fixed 4- and 16-bit bins, 16-row/column tiles, and native cuBLAS DGEMM. The latter uses its native floating-point contract. The frozen selector chooses between uniform execution and fixed 8-bit bins. Fixed 32-bit bins are an independently selectable comparison. Source placement in this artifact does not affect the measured kernels.

## CUDA source identity

The original study recorded the base benchmark, methods header, residue and wide kernels, bin-width patch, and GPU executable. The original recipe copied the base files and applied `buckets/granularity.patch` before compiling for sm_80 with nvcc -O3 and cuBLAS. We reapplied this patch and compared its outputs byte for byte with the packaged benchmark and methods header. The two device arithmetic headers are byte-identical to the original unpatched files. The following file digests identify the packaged four-policy version.

| Path | SHA-256 |
| --- | --- |
| benchmarks/gpu_bench.cu | 3bf5ef9ff4568fefd9703e4395d8aba248af977cce6f49b67b44e8fcc9fe79be |
| src/cuda/gpu_methods.cuh | 234996d118f40c1a89353d236fca5eb0a3c760e36787de4a0eae362100fc43d6 |
| src/cuda/gpu_residue.cuh | 63a8a0a24ff26920d865d1b8f40e27a5fb6c1df401adf98ca19f33a52ec4579c |
| src/cuda/gpu_wide.cuh | 2f4f17a04ca068c407aa460cd0d2b5115c2050a8c3633c0d5396ee95cde01fdf |

The original benchmark executable has SHA-256 25524555a2f92e131da268a9413b05c22694afc7ef47204390f6af5b491bcc81. The base source digests are e3320700888baf59e8284153e315a8894df41e3ed571cd2218f85eeb3de9494a (benchmark), 99dc2a8cc30f49dbe0cb88db0062c592d017fbeb1541ed50d04fc22c152f9f3f (methods), and 5da1cd0b7f194b1c85bfe0e0960b3b05a103e3f6bea687f4157d6966e04e2c01 (patch). Compiler and toolkit differences can change a newly built binary’s digest.
