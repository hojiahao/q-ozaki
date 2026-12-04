# End-to-end electronic eigenspectrum

This experiment solves each symmetric definite generalized eigenproblem on the CPU, then verifies the computed eigensystem with outward-rounded sparse operations and two correctly rounded dense GPU products. The two ELSES Hamiltonian/overlap matrix pairs are identified by URL, immutable source revision and SHA-256 in the [input manifest](scientific-inputs.json). The [protocol](protocol.md) specifies the four policies, warmup, seven paired rounds, timed stages and numerical checks.

On a Linux CUDA host, install NumPy, SciPy and threadpoolctl. The following commands run from the repository root. Use a fresh run directory for each process. Choose an SM target supported by the installed toolkit and GPU. The example uses H100.

```sh
mkdir -p runs
cp -R runbooks/eigenspectrum runs/eigen
c++ -std=c++17 -O3 -fPIC -shared -frounding-math -fno-fast-math -ffp-contract=off \
  runs/eigen/outward.cpp -o runs/eigen/outward.so
nvcc -std=c++17 -O3 -arch=sm_90 -shared -Xcompiler=-fPIC -Isrc/cuda \
  runs/eigen/certified_gpu.cu -lcublas -o runs/eigen/libcertified.so
python3 runs/eigen/fetch.py
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
python3 runs/eigen/experiment.py PPE354
python3 runs/eigen/experiment.py PPE3594
python3 runs/eigen/summarize.py PPE354 PPE3594
python3 runs/eigen/audit.py PPE354
python3 runs/eigen/audit.py PPE3594
```

Each case writes the full per-round timings, plan choices, interval endpoints and operand checksums. In `summary.csv`, `total_ms` includes the CPU solve and GPU verification. `verify_ms` covers the verifier. Median time saved is computed from within-round differences.
