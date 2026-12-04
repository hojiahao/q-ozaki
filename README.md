# Vary the Width, Round Once

Research code for *Vary the Width, Round Once: Correctly Rounded FP64 Matrix Multiplication on GPUs*. For finite binary64 inputs, each matrix entry is the exact dot product rounded once to binary64, to nearest with ties to even. Rows of the left operand and columns of the right operand can occupy different integer widths after exact scaling by powers of two. Grouping them lets each output rectangle use enough CRT moduli for its own range. The GPU benchmark compares uniform execution, two fixed bin widths, and the paper's frozen selector.

## Build and test

On Linux, install a C++17 compiler, CMake 3.18 or newer, and Boost headers. The reference tests use the MPFR and GMP development libraries. Run these commands from the repository root.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
(cd build && ctest --output-on-failure)
mkdir -p runs
build/generate_rect runs/smoke.bin sparsehard 16 16 16 20261204 256
build/residue_replay runs/smoke.bin
```

The smoke test generates all 256 reference outputs and checks the computed bit patterns. GPU benchmarks also require the CUDA Toolkit, cuBLAS and a compatible NVIDIA driver. This example targets H100 and H200. For the other tested architectures use 80 (A100), 100 (B200), 103 (B300), or 120 (RTX PRO 6000). Choose a CUDA toolkit that supports the selected architecture.

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DOZAKI_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-gpu --parallel 2 --target gpu_bench
build-gpu/gpu_bench 11 runs/smoke-timing.csv \
  --methods=global,group8,group32,auto --paired-warmup runs/smoke.bin
```

## Source and experiments

| Question | Implementation or protocol |
| --- | --- |
| How is an exact dot product rounded? | [Exact dyadic accumulation](include/exact.hpp), [residue arithmetic and reconstruction](include/residue.hpp), [MPFR tests](tests/test_exact.cpp) |
| How does grouping change a matrix product? | [Public CPU interface](include/matmul.hpp), [implementation](src/matmul.cpp), [CUDA planning and dispatch](src/cuda/gpu_methods.cuh) |
| How does the GPU execute a plan? | [Modular INT8 operations](src/cuda/gpu_residue.cuh), [wide exact fallback](src/cuda/gpu_wide.cuh), [timing and result checks](benchmarks/gpu_bench.cu) |
| What do the six-device comparisons measure? | [Recreate the 51 matched inputs and compare four policies](runbooks/matched/README.md), [six-device results](runbooks/matched/six-device-display.csv) |
| How does the density of wide rows and columns affect timing? | [24-case input plan](docs/width-sweep-plan.csv), [generator](tools/generate_width_sweep.cpp), [replay protocol](runbooks/matched/README.md#width-density-experiment) |
| How does grouping affect a complete application? | [Generalized eigenspectrum solve and verification](runbooks/eigenspectrum/README.md) |
| How do rounded kernel matrices affect predictions? | [Handwritten-digit kernel-ridge audit](runbooks/digits/README.md) |

The CPU API takes row-major A and B. The GPU benchmark reads a binary case containing A and the transpose of B with contiguous dot-product operands. Each timing CSV records the method, repetition, selected plan and number of mismatches against saved output bits. [Input format and timing boundaries](docs/build.md)
