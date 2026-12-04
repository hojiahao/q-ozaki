# Replaying one causal attention head with quantized historical keys

The C++17 executable `qozaki_attention_replay` accepts one final query, its matching keys and values through the current position, and an absolute tolerance for the difference between the coarse score and the full INT4 score. Each row is a single token in causal order. The last row is the current token. Only earlier keys are encoded. The query, all values and the current key remain in FP32. This convention applies to every method.

## Reproducing the captured TinyStories example

From the repository root, build the replay and use the pinned upstream inference implementation, trained weights, and tokenizer. The tiny FP32 Llama checkpoint has five layers, eight query heads, four key/value heads and head dimension eight. The adapter calls the upstream forward routine once for every token and copies the final-layer post-RoPE query and keys, values and original softmax weights.

```sh
cmake -S . -B build -DBUILD_TESTING=OFF
cmake --build build --target qozaki_attention_replay
mkdir -p attention-example
cd attention-example
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c -o run.c
model_base=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K
curl -fL "$model_base/stories260K.bin" -o stories260K.bin
curl -fL "$model_base/tok512.bin" -o tok512.bin
sha256sum -c ../runbooks/attention/upstream.sha256
cc -std=gnu11 -O2 -ffp-contract=off -I. ../runbooks/attention/capture_llama2c.c -lm -o capture
./capture stories260K.bin tok512.bin 'One morning a small fox found a blue cup by the river. He picked it up and carried it back to his little sister. She looked inside and said' 0 qkv.txt upstream-weights.txt 2>capture.log
../build/qozaki_attention_replay qkv.txt 2 upstream-weights.txt > tolerance-2.csv
```

On the pilot CPU the largest absolute difference between the upstream FP32 probabilities and the replay's FP64 evaluation on the same FP32 operands was 9.86e-8. The public fixture in `fixture/` contains the derived activations, model probabilities and provenance. The replay can read it directly. In this one prompt (65 positions, one head) the selector at tolerance 2 read 530 logical key bytes of the 544 retained. Direct INT4 read 544. Both used 2,080 bytes of unchanged values. Relative attention-output L2 error against the FP32-input reference was 0.09481 and 0.09429 respectively. The tolerance is defined in score units relative to full INT4. Model quality, measured HBM traffic and GPU latency require independent experiments.

## Capturing other Llama models

`capture_hf_llama.py` targets the eager Llama implementation in Hugging Face Transformers 4.51.3 and PyTorch. Supply a model ID, a full repository revision and plain UTF-8 prompt. For example, after installing the dependencies appropriate to the capture machine, run the commands below. Each call stores QKV, the upstream probability vector and metadata, including token IDs. The large-model adapter was syntax checked. The TinyStories adapter above was exercised end to end.

```sh
python runbooks/attention/capture_hf_llama.py MODEL_ID MODEL_COMMIT prompt.txt capture-001 --layer 5 --head 3 --tokens 512 --device cuda
build/qozaki_attention_replay capture-001/qkv.txt 0.125 capture-001/upstream-weights.txt
```

The adapter uses unpadded input, standard scaled dot-product attention and FP32 model execution. It evaluates a complete causal prefix and captures its last query as one decode position. Eager attention materializes the attention matrix. For long contexts collect selected queries in incremental decode or instrument the serving kernel directly, and separately account for phase-specific latency.

## File format and error reporting

`QOZQKV1 T D` begins an ASCII whitespace-delimited file with T time positions and D dimensions. It is followed by D query entries, T × D key entries and T × D value entries in row-major order. All operands are finite FP32. Write at least nine significant digits for decimal round trips. The final query and keys must already include the model's positional transform. Supply the corresponding KV head under grouped-query attention. Unpadded full causal attention uses the standard 1/sqrt(D) score scale.

The replay compares all scores, the entire softmax distribution and the head output before the output projection. Relative output L2 is blank for a zero reference norm. The optional third argument checks replay probabilities against matching upstream FP32 probabilities with a maximum absolute tolerance of 1e-5.

Each stored historical key in the scalar methods carries its FP32 maximum absolute value. The full 4-bit code rounds to a signed level in [-7,7] and adds eight for packing. The split format uses two packed 2-bit planes. The midpoint decoder replaces the lower two bits by 1.5. Its score differs from the full 4-bit result by at most 1.5 × (row maximum/7) × ||q||₁ / sqrt(D) in real arithmetic. The selective policy reads the low plane when this upper bound exceeds the chosen tolerance. This controls the extra error due to skipping the low plane. Output errors in the CSV use the FP32-input reference.

`key_store_bytes` counts every retained code byte, row padding, scale and the exact FP32 current key. `key_logical_read_bytes` counts the representation bytes required by one query, assuming each required payload and scale is read once. Query, V, allocation headers, caches, actual memory transactions and kernel workspace are outside the key count. The unchanged V footprint is reported separately. The instrument produces logical byte counts, and uses double-precision reference arithmetic. GPU timings and hardware counters belong in a separate run. The uniform and split scalar codecs are ablations of the storage/read policy.

## Does residue-domain arithmetic benefit a quantized dot?

`int4_qk_dot` quantizes the query and each historical key independently to symmetric signed integers in [-7, 7], with an FP32 absolute maximum per vector, and accumulates the integer dot. `rns_int4_qk_dot` uses precisely the same quantized operands. Each stored key channel contains its packed least nonnegative residues for one modulus. The replay takes modular dot products and reconstructs the centered integer before applying the original query/key scales. The current-token score uses the original FP32 operands in both variants. The replay checks the two score vectors entry by entry for exact equality.

For head dimension D, the integer dot has absolute value at most 49D. Starting with 13, 11, 7, 5, 3, 2 and then larger distinct primes, the replay takes moduli until their product exceeds 98D. This is one reproducible admissible choice. On the D=8 fixture it uses 13, 11, and 7, with four, four, and three packed bits per key coordinate. Relative output L2 was 0.12405 for both paths. The modulus representation read and stored 992 key bytes and required 192 historical modular dots. The matched integer control used 544 bytes and 64 historical integer dots. `history_dot_products` counts whole per-row passes, and excludes the current token, quantization, softmax and CRT instructions. The two methods also share the 2,080-byte value footprint. This result quantifies the extra information and passes for this modulus set and this head. It does not establish a speed comparison.

## Discarding correction bits permanently when appending keys

`append_packing.py` applies four fixed admission thresholds to stored historical K. It compares each row's signed INT4 levels with the four codebook values (-7, -2, 0, 7) indexed by its two most significant bits. A row uses two bits per dimension when the L2 distance between these levels is at most the threshold times the INT4 level norm. All other rows use four bits. This decision uses only the arriving key. An accepted row stores a single 2-bit code per coordinate. An eight-row group uses one type bitmap. A sequential stream of rows stores the FP32 maximum and rounded-up code bytes for each row. Each payload includes an eight-byte shape header and the uncompressed current key. The baseline uses the same header and scaling and can omit the type bitmap. The decoder consumes the byte stream directly and skips products with a zero decoded coefficient in both methods. The recorded scalar product count excludes tests, unpacking, encoding, and common per-row scaling, softmax and value operations.

For a row satisfying the test, Cauchy–Schwarz bounds its additional score error against the matched INT4 row by the threshold times the product of the query norm and the INT4 row norm divided by the square root of the head dimension. This per-row statement compares two representations on the same scale. The CSV reports full head output errors against the original FP32-input calculation.

To recreate the 32-input sweep, use the pinned upstream capture binary, checkpoint and tokenizer above with each text in `append-prompts.json` and each query head numbered 0 through 7. Give each capture its own directory. Run from the repository root, pointing at all saved capture files. The first argument must name a new output directory.

```sh
python3 runbooks/attention/append_packing.py results/append capture/prompt-*-head-*/qkv.txt
```

`append-summary.csv` gives the paired outcomes on those 32 replays. At threshold 0 the row test preserved every baseline score, and the type bitmaps increased the combined key payload from 16,768 to 17,016 bytes. At threshold 0.25 the stored and logically read keys occupied 16,248 bytes, the number of nonzero coefficient products fell from 12,394 to 12,040, and the median head output relative L2 error versus the floating reference rose from 0.2454 to 0.3912. Every method also consumed 62,976 bytes of values. The sums are across individual query-head replays, including GQA heads sharing the same KV head. The 32 replays come from four prompts in one model layer. GPU latency and physical memory traffic need their own measurements.
