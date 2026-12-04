# Q-Ozaki: Joint Selection of Storage and Compute Precision for GPU Matrix Products

**Q-Ozaki：在精度约束下联合选择 GPU 矩阵乘的存储表示与计算精度**

Q-Ozaki studies which bytes a matrix product needs to read under a given accuracy and memory budget. For scientific products we study a user-specified error tolerance, with correctly rounded products of the original binary64 operands as a separate target and reference. For decode attention the relevant quantities are score error, attention-output error, cache size and latency. Each experiment reports the accuracy target it uses.

The existing CUDA backend groups rows and columns by occupied bit span and computes exact residues, with wide accumulation for out-of-range blocks. Six-device timings concern that backend. The new storage and attention pilots run on the CPU. GPU comparisons of compact codes, correction reads and full decode latency are planned.

### Research questions

1. When do compact codes contain enough information to round an exact dot product, and which blocks require corrections?
2. At a fixed memory budget, how much do materialized, regenerated, or packed residue planes cost to read and compute?
3. At a fixed attention error budget, when does a decoder benefit from reading only part of the key code? We compare ordinary scalar quantization, RaBitQ and the inner-product variant of TurboQuant under explicit byte budgets.

### Implementation

| Component | Code and reproducible example |
|---|---|
| Exact scientific products | [C++17 storage replay](tools/qozaki_residue_storage.cpp), [packed residue codec](include/qozaki_residue_codec.hpp) and [two public matrix cases](runbooks/residue-storage/) |
| Decode attention | [C++17 attention replay](tools/qozaki_attention_replay.cpp), [captured query, keys and values](runbooks/attention/fixture/) and [RaBitQ and TurboQuant reference implementations](runbooks/quantizer-reference/) |
| GPU microbenchmark | [CUDA plane decoding and dense-copy control](benchmarks/qozaki_residue_decode.cu), with a [host-side verifier and run commands](runbooks/residue-storage/) |
| Lossless packing of key scales | [Block format, decoder and paired validation](runbooks/attention/scale-packing.md) |

On two archived scientific products, all three CPU plans matched the reference bits at 4,996 output coordinates. The packed representation occupied 512,424 bytes versus 657,702 bytes of retained INT8 planes on the Digits input, before decoding workspace. On the breast cancer input it occupied 625,320 versus 614,520 bytes. In one real eight-dimensional attention head, a three-modulus computation and a direct integer dot product agreed for the same quantized queries and keys. The key payload occupied 992 and 544 bytes, respectively. [Scientific records](runbooks/residue-storage/expected.csv) · [Attention records](runbooks/attention/fixture/tolerance-2.csv)

In 32 CPU query-head replays from four prompts, lossless packing of the FP32 scales reduced total serialized key bytes from 16,768 to 15,222. Including the values, this saved 1.94%. All 1,968 scores and 256 head-output components matched the fixed INT4 baseline bit for bit. The pilot used eight-dimensional heads and counted each query head separately. A second method encoded selected key rows at two bits. At a row-error threshold of 0.25, it saved 0.65% of the combined key and value payload, and median relative attention-output error rose from 0.2454 to 0.3912. [Lossless control](runbooks/attention/scale-summary.csv) · [Mixed-width results](runbooks/attention/append-summary.csv)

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
