# Exact operand storage replay

The C++17 replay computes two complete feature Gram matrices in three ways. Every run uses the same 32-bit row/column width bins, channel assignment, exact CRT reconstruction and round-to-nearest, ties-to-even output rule. Each output is compared bitwise with the correctly rounded original binary64 dot product from the input file. A channel count of −1 uses the original operands and the wide integer fallback.

| Operand representation | What the replay actually reads |
|---|---|
| Retained INT8 | Each live vector/channel has a precomputed signed-byte plane. |
| On-demand INT8 | Read the original FP64 vectors for each required channel, compute one channel of centered integer residues, consume it, and release it. |
| Four-bit main code with correction | Keep a byte stream for each vector/channel. Decode its main codes and every necessary correction into signed INT8 scratch, then consume that plane. |

A tile contains up to 64 residues. Zigzag coding maps each signed residue to an unsigned byte. The low four bits form the main stream. Each tile has one mode byte. Tiles with nonzero upper nibbles store them densely or store a position mask and the packed exceptions, whichever takes fewer bytes. A tile with all upper nibbles zero needs only its tag and main stream. This arithmetic recovers the exact integer residue for every signed byte. The implementation currently expands one operand channel into INT8 for the dot product.

## Reproduce

The input generator uses the scikit-learn copies of Digits and Breast Cancer and Python 3.10 or newer. You can also pass an existing directory containing the two upstream CSV files with `--csv-dir`. The generator computes each reference with integer arithmetic and rounds a Python fraction to binary64.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target qozaki_residue_storage
build/qozaki_residue_storage --self-test
python3 runbooks/residue-storage/make_inputs.py inputs
build/qozaki_residue_storage --outputs entries.csv inputs/digits-call0.bin inputs/breast_cancer-call0.bin > summary.csv
diff -u runbooks/residue-storage/expected.csv summary.csv
```

The raw little-endian file contains four uint32 fields (output rows, output columns, inner dimension, number of reference outputs), row-major FP64 A, row-major FP64 transposed B, and one pair of uint64 values per output (linear index, reference bit pattern). Both matrices have references for every position. SHA-256 of the generated files follows.

```text
965b072c412f22a1f7b821d99f64f17fb77d5eb53f43ccd4e0458935d4736a27  digits-call0.bin
38c23b3c3b541bcd98789f21a9042b8a97f0eb949e42c794afd9c1d748f997ed  breast_cancer-call0.bin
```

## Interpret the counters

All modes retain the original FP64 operands. The summary reports these bytes separately. Stored plane payload counts the actual byte array lengths for both operands, including odd-nibble padding, mode tags, sparse masks and corrections. Peak compute plane scratch counts live generated/decoded INT8 operand bytes during the channel loop. The common planner, CRT accumulators, outputs, container/allocator overhead and temporary encoder storage fall outside these two operand counters. GPU kernels would need measured workspace, HBM traffic and full-call timing.

| Input | Checked outputs per mode | INT8 payload (bytes) | Packed payload (bytes) | Peak unpacked compute scratch for packed mode (bytes) |
|---|---:|---:|---:|---:|
| Digits | 4,096 | 657,702 | 512,424 | 219,234 |
| Breast Cancer | 900 | 614,520 | 625,320 | 34,140 |

On Digits the packed payload falls by 22.09%, yet packed payload plus compute scratch reaches 731,658 bytes. On Breast Cancer every packed tile uses corrections and the payload grows by 1.76%. The on-demand path needs no persistent plane payload and regenerates INT8 planes from FP64 as it proceeds. The paired comparison leaves all computed channels fixed and measures representation sizes. The recorded counters establish no timing or bandwidth result.

## CUDA materialization microbenchmark

The optional target `qozaki_residue_decode_gpu` reads the same inputs. It takes the exact planes selected by the row/column plan, packs them on the host, and builds a uint32 offset for every 64-element tile so warps can find tiles independently. It compares a device-to-device copy of retained dense INT8 planes with a kernel that decodes the compact planes to a separate dense INT8 destination. Both paths independently copy the result to the host and verify every byte against the original exact planes before the timed rounds.

Run on a machine with an NVIDIA driver, a CUDA development toolkit including nvcc and cuBLAS, CMake and Boost. Configure the architecture for the installed device and toolkit. The example uses SM100 (B200).

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DOZAKI_ENABLE_CUDA=ON -DBUILD_TESTING=OFF -DCMAKE_CUDA_ARCHITECTURES=100
cmake --build build-gpu --target qozaki_residue_decode_gpu qozaki_residue_storage -j4
build-gpu/qozaki_residue_storage inputs/digits-call0.bin inputs/breast_cancer-call0.bin
build-gpu/qozaki_residue_decode_gpu inputs/digits-call0.bin 10 50 > digits-decode-gpu.csv
build-gpu/qozaki_residue_decode_gpu inputs/breast_cancer-call0.bin 10 50 > breast-cancer-decode-gpu.csv
```

CUDA events measure the average device-stream time per materialization over repeated launches on the same buffers. Method order alternates each round. Matrix input reading, CPU encoding, table generation, allocations, host transfers, verification, GEMM and final rounding fall outside this time window. Device copy is the baseline for explicitly materializing an extra buffer. A retained-plane GEMM can consume the existing input directly. These small cases can fit in device cache. Measure HBM counters separately on larger independent workloads before making a bandwidth claim. The per-tile index costs a further 42,456 bytes on Digits and 38,880 bytes on Breast Cancer. GPU timings are pending.
