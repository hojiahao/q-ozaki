"""Capture Gram matrix calls executed by scikit-learn's KernelRidge."""
import csv
from fractions import Fraction
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import platform
import shutil
import struct
import sys
from unittest.mock import patch

import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_digits
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import pairwise
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def binary64_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def save_kernel(out, name, left, right, original):
    m, k = left.shape
    n = right.shape[1]
    left = np.ascontiguousarray(left, dtype="<f8")
    right_t = np.ascontiguousarray(right.T, dtype="<f8")
    path = out / "inputs" / (name + ".bin")
    records = []
    with path.open("wb") as stream:
        stream.write(struct.pack("<4I", m, n, k, 512))
        left.tofile(stream)
        right_t.tofile(stream)
        for sample in range(512):
            linear = sample * (m * n - 1) // 511
            i, j = divmod(linear, n)
            exact = sum(Fraction.from_float(float(x)) * Fraction.from_float(float(y))
                        for x, y in zip(left[i], right_t[j], strict=True))
            expected = binary64_bits(float(exact))
            observed = binary64_bits(original[i, j])
            stream.write(struct.pack("<QQ", linear, expected))
            records.append(dict(case=name, index=linear, row=i, col=j,
                                reference_hex=f"{expected:016x}", cpu_blas_hex=f"{observed:016x}"))
    cpu_path = out / "cpu-products" / (name + ".npy.gz")
    with cpu_path.open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=1, mtime=0) as compressed:
            np.save(compressed, original, allow_pickle=False)
    return dict(case=name, m=m, n=n, k=k, observed_calls=1, witnesses=len(records),
                cpu_blas_mismatches=sum(r["reference_hex"] != r["cpu_blas_hex"] for r in records),
                input_sha256=file_hash(path), cpu_product_sha256=file_hash(cpu_path)), records


def capture(out):
    for section in ["inputs", "application", "cpu-products"]:
        (out / section).mkdir(parents=True, exist_ok=True)
    dataset = load_digits()
    features, labels = dataset.data, dataset.target
    source = Path(inspect.getfile(sklearn)) .parent / "datasets" / "data" / "digits.csv.gz"
    shutil.copyfile(source, out / "application" / source.name)
    original_dot = pairwise.safe_sparse_dot
    trace, checks, folds = [], [], []
    split_predictions = np.empty_like(labels)
    all_scores = np.empty((len(labels), 10))

    for fold, (train, test) in enumerate(StratifiedKFold(3, shuffle=True, random_state=41701)
                                          .split(features, labels), start=1):
        scaler = StandardScaler()
        x = scaler.fit_transform(features[train])
        z = scaler.transform(features[test])
        model = KernelRidge(alpha=1.0, kernel="linear")

        def record(a, b, **kwargs):
            caller = sys._getframe(1).f_code.co_name
            if caller != "linear_kernel" or a.dtype != np.float64 or b.dtype != np.float64:
                raise RuntimeError(f"unexpected kernel dispatch in {caller}")
            product = original_dot(a, b, **kwargs)
            tag = f"digits-fold{fold}-{phase}"
            if any(entry["case"] == tag for entry in trace):
                raise RuntimeError(f"duplicate kernel call {tag}")
            entry, selected = save_kernel(out, tag, a, b, product)
            trace.append(entry)
            checks.extend(selected)
            print(tag, entry["m"], entry["n"], entry["k"], entry["cpu_blas_mismatches"], flush=True)
            return product

        with patch.object(pairwise, "safe_sparse_dot", new=record):
            phase = "fit"
            model.fit(x, np.eye(10)[labels[train]])
            phase = "predict"
            scores = model.predict(z)
        all_scores[test] = scores
        split_predictions[test] = scores.argmax(axis=1)
        folds.append(dict(fold=fold, train=len(train), test=len(test),
                          correct=int((split_predictions[test] == labels[test]).sum())))
        np.savez_compressed(out / "application" / f"fold{fold}.npz", train=train, test=test,
                            mean=scaler.mean_, scale=scaler.scale_)
    assert len(trace) == 6 and len(checks) == 3072
    np.savez_compressed(out / "application" / "held-out-scores.npz", scores=all_scores,
                        predictions=split_predictions, labels=labels)
    save_csv(out / "trace.csv", trace)
    save_csv(out / "witnesses.csv", checks)
    save_csv(out / "folds.csv", folds)
    meta = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "threadpools": threadpool_info(),
            "digits_sha256": file_hash(source), "protocol_sha256": file_hash(out / "protocol.md")}
    (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Correct held-out digit predictions", sum(f["correct"] for f in folds), "of", len(labels))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        capture(Path(__file__).resolve().parent)
