# Inner-product quantizer references for decode attention

`replay.py` evaluates RaBitQ and the product variant of TurboQuant on one causal query, past keys and values. It reads the same `QOZQKV1` capture as the C++17 attention replay. The current key and all values remain FP32. It evaluates compressed historical keys directly, using a dense CPU reference and float64 arithmetic. At 65 tokens and head dimension 8 the capture tests the scoring and storage accounting for one head and position. A serving latency or quality comparison requires more layers, prompts and contexts and timed device kernels.

## Reproduction

Install NumPy and SciPy in a Python environment. The archived pilot used NumPy 2.5.5 and SciPy 1.18.1. From the repository root, run

```sh
python3 runbooks/quantizer-reference/replay.py runbooks/attention/fixture/qkv.txt \
    --seeds 17 29 43 --turbo-bits 2 3 4 > quantizer-reference.csv
```

The input contains the ASCII header `QOZQKV1 T D`, one query of length `D`, then `T` row-major keys followed by `T` row-major values. The final row contains the current key. Input values are read as FP32. The capture SHA-256 and rotation seed appear on every CSV row. Seeds resample the quantizer while holding the query, keys and values fixed.

## What is implemented

- **RaBitQ.** A Gaussian QR draw with column sign correction samples an orthogonal rotation. The origin is the centering point for attention. For a unit key and its rotated sign code normalized by the square root of the dimension, the stored FP32 scalar combines the original key norm with the inverse alignment between the unit key and code. Scoring takes the dot product of the rotated query and sign code followed by this rescaling. This is the one-bit estimator with unquantized queries. [RaBitQ, Section 3.2 and Theorem 3.2](https://arxiv.org/abs/2405.12497)
- **TurboQuant-product.** The base quantizer computes symmetric Lloyd centroids from the coordinate distribution on the sphere using beta integrals. Of the total bits per coordinate one stores the sign of an independent Gaussian residual projection. The residual sketch contributes a query dot product scaled by the residual norm times the square root of pi over two, divided by the dimension. Two FP32 scalars per historical key store its original norm and the norm of the normalized residual. The source papers analyze ideal random transforms. These experiments store the draw and codebook in FP32 and use empirical errors. [TurboQuant, Algorithms 1 and 2](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5c802ef38ab6e366c2ea06eee554c088-Abstract-Conference.html)

Each code stream is packed into whole bytes separately per row. The script reads these packed bytes back for scoring. Key payload includes historical codes, per-key scalars and the full FP32 current key. Shared state counts the stored rotation and, for TurboQuant, its Gaussian projection and centroid table, once per capture. The CSV reports payload with and without these tables and the size of the unchanged values. Logical key payload read counts one full traversal, including the current key. Physical HBM traffic, temporary CPU decode arrays and serving memory allocations have separate meanings. A GPU experiment must measure actual device workspace, memory traffic and call time. Methods and widths here cover different byte budgets. Compare errors at matched total retained bytes and state the amortization across heads and sequences.

Scores are inner products divided by the square root of the head dimension. The reference uses the FP32 query, keys and values accumulated in FP64. Score errors use all causal positions including the current one. Weight L1 and output L2 compare the softmax vector and its weighted sum of values, respectively. Key reconstruction RMSE covers the compressed historical rows.
