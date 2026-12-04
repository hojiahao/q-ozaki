"""Secondary audit. Replace only the two linear-kernel matrices in each fold."""
import csv
import gzip
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.datasets import load_digits
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import pairwise
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def save_rows(path, rows):
    with path.open("w", newline="") as out:
        table = csv.DictWriter(out, fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)


def run(out):
    dataset = load_digits()
    y = np.eye(10)[dataset.target]
    saved = np.load(out / "application" / "held-out-scores.npz")
    guessed = np.empty_like(saved["predictions"])
    exact_scores = np.empty_like(saved["scores"])
    product_rows, folds = [], []
    for fold in range(1, 4):
        data = np.load(out / "application" / f"fold{fold}.npz")
        train, test = data["train"], data["test"]
        scaler = StandardScaler()
        x = scaler.fit_transform(dataset.data[train])
        z = scaler.transform(dataset.data[test])
        matrix = {"cpu": {}, "exact": {}}
        for phase, a in [("fit", x), ("predict", z)]:
            tag = f"digits-fold{fold}-{phase}"
            with gzip.open(out / "cpu-products" / (tag + ".npy.gz"), "rb") as source:
                cpu = np.load(source)
            correctly_rounded = np.fromfile(out / "exact-products" / (tag + ".f64"), dtype="<f8")
            correctly_rounded = correctly_rounded.reshape(a.shape[0], len(train))
            matrix["cpu"][phase], matrix["exact"][phase] = cpu, correctly_rounded
            mismatches = (cpu.view("<u8") != correctly_rounded.view("<u8")).sum()
            product_rows.append(dict(case=tag, entries=cpu.size, different_bits=int(mismatches),
                                     max_abs_error=float(np.abs(cpu-correctly_rounded).max())))
        replayed = {}
        for policy, products in matrix.items():
            def replay(a, b, **kwargs):
                np.testing.assert_array_equal(a, expected_a)
                np.testing.assert_array_equal(b.T, x)
                return products[phase].copy(order="C")
            with patch.object(pairwise, "safe_sparse_dot", new=replay):
                phase, expected_a = "fit", x
                estimator = KernelRidge(alpha=1.0, kernel="linear").fit(x, y[train])
                phase, expected_a = "predict", z
                replayed[policy] = estimator.predict(z)
        baseline, rounded = replayed["cpu"], replayed["exact"]
        np.testing.assert_array_equal(baseline.view("<u8"), saved["scores"][test].view("<u8"))
        exact_scores[test] = rounded
        guessed[test] = rounded.argmax(axis=1)
        folds.append(dict(fold=fold, test=len(test), changed_labels=int((baseline.argmax(axis=1) != guessed[test]).sum()),
                          baseline_correct=int((baseline.argmax(axis=1) == dataset.target[test]).sum()),
                          exact_correct=int((guessed[test] == dataset.target[test]).sum()),
                          score_bit_differences=int((rounded.view("<u8") != baseline.view("<u8")).sum()),
                          max_abs_score_difference=float(np.abs(rounded-baseline).max())))
    np.savez_compressed(out / "application" / "exact-held-out.npz", scores=exact_scores, predictions=guessed)
    save_rows(out / "entrywise-cpu.csv", product_rows)
    save_rows(out / "decisions.csv", folds)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(Path(__file__).resolve().parent)
