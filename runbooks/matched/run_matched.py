#!/usr/bin/env python3
"""Recreate the original A100 inputs, verify their bytes, run or validate paired timings."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import median
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SPLITS = ("rect-v1", "rect-v2", "rect-shape-test")
METHODS = ("global", "group8", "group32", "auto")
ROUNDS = 11
MANIFEST_SHA = "907eec1ad076e98598f644acac9ca8faae639a9f29e15e188eeeb5f6812ecca4"


def digest(path):
    hash_object = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hash_object.update(chunk)
    return hash_object.hexdigest()


def write_csv(path, rows, fields=None):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_manifest():
    path = HERE / "matched-inputs.csv"
    if digest(path) != MANIFEST_SHA:
        raise ValueError("manifest digest does not match original 51 inputs")
    with path.open() as stream:
        return list(csv.DictReader(stream))


def validate_case_rows(path, cases):
    expected = {(c["case"], r, m) for c in cases for r in range(ROUNDS) for m in METHODS}
    by_name = {c["case"]: c for c in cases}
    seen = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = (row["case"], int(row["rep"]), row["method"])
            if key in seen or key not in expected:
                raise ValueError(f"{path}: duplicate or unexpected timing {key}")
            c = by_name[key[0]]
            if any(row[x] != c[x] for x in ("m", "n", "k")) or row["checked"] != c["references"]:
                raise ValueError(f"{path}: incorrect dimensions or check count for {key}")
            if any(int(row[x]) for x in ("mismatches", "max_finite_ulp", "nonfinite_mismatches")):
                raise ValueError(f"{path}: incorrect arithmetic for {key}")
            selected = ("group8", "global") if key[-1] == "auto" else (key[-1],)
            if row["selected"] not in selected or not math.isfinite(float(row["ms"])) or float(row["ms"]) <= 0:
                raise ValueError(f"{path}: invalid choice or time for {key}")
            seen[key] = row
    if set(seen) != expected:
        raise ValueError(f"{path}: missing {len(expected-set(seen))} timings")
    return list(seen.values())


def prepare_one(c, directory, generator):
    casefile = directory / (c["case"] + ".bin")
    if not casefile.exists():
        if not generator:
            raise FileNotFoundError(casefile)
        subprocess.run([str(generator), str(casefile), c["distribution"], c["m"], c["n"],
                        c["k"], c["seed"], c["references"]], check=True)
    if digest(casefile) != c["sha256"]:
        raise ValueError(f"materialized input differs from A100 archive: {casefile}")
    return casefile


def run(args, manifest):
    args.output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        cases = sorted((c for c in manifest if c["split"] == split), key=lambda c: c["case"])
        final = args.output / (split + ".csv")
        if final.exists():
            raise FileExistsError(f"existing raw timings: {final}; choose a fresh output")
        parent = args.scratch
        if parent:
            parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as staging:
            input_dir = (args.inputs / split) if args.inputs else Path(staging)
            paths = [prepare_one(c, input_dir, args.generator) for c in cases]
            write_csv(args.output / (split + "-inputs.csv"), cases)
            temporary = final.with_suffix(".inprogress.csv")
            with (args.output / (split + ".log")).open("w") as log:
                subprocess.run([str(args.benchmark), str(ROUNDS), str(temporary),
                                "--methods=" + ",".join(METHODS), "--paired-warmup",
                                *map(str, paths)], stdout=log, stderr=subprocess.STDOUT, check=True)
            validate_case_rows(temporary, cases)
            temporary.replace(final)
            print(f"validated {len(cases)} cases in {split}", flush=True)


def summarize(args, manifest):
    all_rows = []
    for split, file_name in zip(SPLITS, args.files):
        cases = [c for c in manifest if c["split"] == split]
        all_rows.extend(validate_case_rows(file_name, cases))
    lookup = {(row["case"], int(row["rep"]), row["method"]): row for row in all_rows}
    medians = []
    for c in manifest:
        case_key = c["case"]
        times = {method: median(float(lookup[case_key, r, method]["ms"])
                                for r in range(ROUNDS)) for method in METHODS}
        choices = {lookup[case_key, r, "auto"]["selected"] for r in range(ROUNDS)}
        if len(choices) != 1:
            raise ValueError(f"inconsistent frozen selection: {case_key}")
        medians.append(dict(c, **{m + "_ms": f"{t:.6f}" for m, t in times.items()},
                            auto_selected=choices.pop()))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "rounds.csv", all_rows)
    write_csv(args.output / "case-medians.csv", medians)
    families = []
    for family in ("all", "plain", "rowscaled", "sparsehard"):
        rows = [r for r in medians if family == "all" or r["distribution"] == family]
        totals = {m: sum(float(r[m + "_ms"]) for r in rows) for m in METHODS}
        families.append(dict(family=family, cases=len(rows),
                             **{m + "_ms": f"{t:.6f}" for m, t in totals.items()},
                             auto_saved_vs_group32_pct=f"{100*(1-totals['auto']/totals['group32']):.6f}",
                             auto_saved_vs_global_pct=f"{100*(1-totals['auto']/totals['global']):.6f}"))
    write_csv(args.output / "family-totals.csv", families)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("run")
    measure.add_argument("--generator", type=Path, help="generate_rect executable; validates each generated file against its original SHA-256")
    measure.add_argument("--inputs", type=Path, help="existing split directories, if using archived bytes")
    measure.add_argument("--benchmark", type=Path, required=True)
    measure.add_argument("--scratch", type=Path, help="temporary workspace for one split")
    summary = commands.add_parser("summarize")
    summary.add_argument("files", type=Path, nargs=3, metavar="SPLIT_CSV")
    for command in (measure, summary):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_manifest()
    if args.command == "run":
        if not args.generator and not args.inputs:
            parser.error("supply --generator or --inputs")
        args.benchmark = args.benchmark.resolve()
        if args.generator:
            args.generator = args.generator.resolve()
        run(args, manifest)
    else:
        summarize(args, manifest)


if __name__ == "__main__":
    main()
