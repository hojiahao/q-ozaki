#!/usr/bin/env python3
"""Regenerate the hashed width suite and measure logical and padded channel work."""
import argparse
import csv
import io
from pathlib import Path
import subprocess
import tempfile

from width_witnesses import sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--generator", type=Path, default=ROOT / "build/generate_width_sweep")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.inputs.open(newline="") as src:
        expected = list(csv.DictReader(src))
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        auditor = scratch / "selector-audit"
        subprocess.run(["c++","-O3","-std=c++17","-I",str(ROOT / "include"),str(ROOT / "tools/selector_features.cpp"),
                        "-o",str(auditor)],check=True)
        results = []
        for entry in expected:
            case = scratch / (entry["id"] + ".bin")
            keys = ("m","n","k","wide_rows","wide_cols","layout","seed","reference_outputs")
            subprocess.run([str(args.generator), str(case)] + [entry[k] for k in keys],check=True)
            if sha256(case) != entry["sha256"]:
                raise ValueError(f"input mismatch for {entry['id']}")
            raw = subprocess.check_output([str(auditor),str(case)],text=True)
            record, = csv.DictReader(io.StringIO(raw))
            if record["case"] != entry["id"] or record["fallback"] != "0":
                raise ValueError(f"unexpected audit result {record}")
            for field in ("wide_rows","wide_cols","layout","seed","sha256"):
                record[field] = entry[field]
            record["logic_saving_fraction"] = str(1 - int(record["grouped"]) / int(record["uniform"]))
            results.append(record)
            case.unlink()
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
