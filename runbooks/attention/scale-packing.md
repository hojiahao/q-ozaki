# Lossless scale packing for an INT4 key cache

The INT4 baseline stores one positive FP32 maximum for every historical key. A group of at most 16 adjacent maxima frequently spans a narrow exponent range. The format stores each positive normal FP32 word's original 23 mantissa bits, its exponent minus the group's minimum exponent, and a two-byte group header containing the exponent width and the minimum exponent. The delta width is the number of bits needed to represent the group's exponent range. Lanes are packed consecutively and rounded up to a whole byte per group. A raw group uses a one-byte sentinel followed by the original four-byte words. The encoder chooses raw for zero, subnormal, negative or nonfinite bit patterns and whenever raw is equally compact or smaller. The worst-case overhead relative to untagged FP32 maxima is one byte per group.

The outer cache includes its eight-byte shape header, all row-padded INT4 codes and the FP32 current key. All mantissas, quantized key nibbles and scales are recovered bit-for-bit. Evaluation compares the reconstructed byte stream, scores and pre-projection head output against the fixed-INT4 cache of the same inputs, then sums the actual serialized lengths. Each query head is an independent replay under grouped-query attention. The source prompts, upstream model, and capture method are recorded in the attention runbook.

```sh
python3 runbooks/attention/scale_packing.py results/scale-packing capture/prompt-*-head-*/qkv.txt
```

The 32 captures contain 1,936 historical keys. The fixed layout used 16,768 key bytes. Packing their scales reduced this to 15,222 bytes. The total across independent head replays fell from 79,744 to 78,198 bytes when adding the 62,976 bytes of FP32 values. All 1,968 attention scores and 256 output components matched the fixed INT4 run bit for bit. Among the 32 key payloads the smallest saving was 42 bytes and the largest was 53 bytes. All 128 groups took the packed path. Regression tests cover the raw representation and tag overhead, the smallest positive subnormal, zero, signed zero, nonfinite bit patterns, partial groups and odd head dimensions.

The model has head dimension eight and a relatively large per-row metadata cost. At head dimension 128 one four-byte maximum accompanies 64 INT4 code bytes, so even eliminating the maximum would save at most 4/68 of the historical key row. Production layouts can already share scales across groups or store them in FP16. Compare against their actual scale representation. The CPU evaluator checks the completed serialized cache. A GPU append kernel must account for open groups, alignment, working memory and the cost of unpacking scales when measuring cache footprint, HBM traffic and latency.

For this specific codec, a full group of 16 equal-exponent, positive normal scales occupies at least 48 bytes (16 original mantissas of 23 bits plus a two-byte header), down from 64 bytes. With 128-dimensional INT4 keys this saves at most 16 bytes out of 1,088 bytes for those 16 historical key rows, or 1.47%, before values and GPU alignment. This bound applies to the serialized group even if all exponents coincide.

An independent C++17 reader verifies restored cache bytes against each archived fixed4 payload. The regular test suite exercises packed exponent widths, raw IEEE 754 bit patterns, invalid padding and partial groups.

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --target qozaki_scale_verify
ctest --test-dir build --output-on-failure -R qozaki_scale_bits
build/qozaki_scale_verify results/scale-packing/input-* > cxx-verified.csv
```
