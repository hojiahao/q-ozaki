"""Regenerate both complete feature Gram products from the scikit-learn data files."""
import argparse
import csv
from fractions import Fraction
import gzip
from importlib import resources
from pathlib import Path
import struct


def make(source, output, compressed):
    opener = gzip.open if compressed else open
    with opener(source, "rt", newline="", encoding="ascii") as stream:
        records = csv.reader(stream)
        if not compressed:
            next(records)  # Breast Cancer dataset header
        samples = [[float(x) for x in row[:-1]] for row in records if row]
    columns = list(zip(*samples, strict=True))
    exact = []
    for column in columns:
        ratios = [x.as_integer_ratio() for x in column]
        denominator = max(q for _, q in ratios)
        exact.append(([p * (denominator // q) for p, q in ratios], denominator))
    n, k = len(columns), len(samples)
    with output.open("wb") as stream:
        stream.write(struct.pack("<4I", n, n, k, n*n))
        for side in (columns, columns):
            for column in side:
                stream.write(struct.pack(f"<{k}d", *column))
        for i, (left, lden) in enumerate(exact):
            for j, (right, rden) in enumerate(exact):
                integer = sum(a*b for a, b in zip(left, right, strict=True))
                rounded = float(Fraction(integer, lden*rden))
                stream.write(struct.pack("<Qd", i*n+j, rounded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--csv-dir", type=Path,
                        help="directory containing scikit-learn digits.csv.gz and breast_cancer.csv")
    args = parser.parse_args()
    data = args.csv_dir
    if data is None:
        data = Path(str(resources.files("sklearn.datasets.data")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    make(data / "digits.csv.gz", args.output_dir / "digits-call0.bin", True)
    make(data / "breast_cancer.csv", args.output_dir / "breast_cancer-call0.bin", False)


if __name__ == "__main__":
    main()
