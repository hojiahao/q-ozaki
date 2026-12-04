# Handwritten-digit kernel ridge regression

The [protocol](protocol.md) captures the six training and prediction kernel products executed by scikit-learn across three folds. Each fold fits the feature scaling on its training data. The input is the scikit-learn distribution of the 1,797-example test subset from the UCI Optical Recognition of Handwritten Digits dataset (Alpaydin and Kaynak, CC BY 4.0). [Dataset](https://doi.org/10.24432/C50P49)

Install NumPy, SciPy, scikit-learn and threadpoolctl. Run these commands from the repository root after building the CUDA benchmark. Each process writes into its own copy under `runs/`.

```sh
mkdir -p runs
cp -R runbooks/digits runs/digits
python3 runs/digits/capture.py
c++ -std=c++17 -O3 -Iinclude runs/digits/all_kernel_products.cpp -o runs/digits/all-products
runs/digits/all-products runs/digits/exact-products runs/digits/inputs/*.bin
python3 runs/digits/decision_replay.py
build-gpu/gpu_bench 11 runs/digits/timings.csv --methods=global,group8,group32,auto,native \
  --paired-warmup runs/digits/inputs/*.bin
python3 runs/digits/summarize_gpu.py runs/digits/timings.csv runs/digits/medians.csv
```
