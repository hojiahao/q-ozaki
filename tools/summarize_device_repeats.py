"""Summarize matched timing runs for device-level manuscript figures and tables.

Runs of the same device receive equal weight. The paired bootstrap conditions on
these runs and inputs. Add other models with --device-run MODEL ROUNDS_CSV.
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


METHODS = ("global", "group8", "group32", "auto")
RAW_SPLITS = ("rect-v1.csv", "rect-v2.csv", "rect-shape-test.csv")


def load_run(paths):
    cases = defaultdict(dict)
    for path in paths:
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                case = cases[row["case"]]
                key = (int(row["rep"]), row["method"])
                ms = float(row["ms"])
                if key in case or not (math.isfinite(ms) and ms > 0):
                    raise ValueError(f"Invalid timing for {row['case']}, {key} in {path}")
                if (int(row["checked"]) != 512 or int(row["mismatches"]) != 0
                        or int(row["nonfinite_mismatches"]) != 0 or int(row["max_finite_ulp"]) != 0):
                    raise ValueError(f"Failed sampled-reference check in {path}: {row['case']}, {key}")
                case[key] = ms
    expected = {(rep, method) for rep in range(11) for method in METHODS}
    if len(cases) != 51 or any(case.keys() != expected for case in cases.values()):
        raise ValueError(f"Incomplete matched timing panel in {paths}")
    return {name: [[case[r, m] for r in range(11)] for m in METHODS]
            for name, case in sorted(cases.items())}


def savings(baseline, alternative):
    return 100 * (1 - alternative / baseline)


def summarize_runs(runs):
    totals = [0.0] * len(METHODS)
    hindsight = heldout_fixed = heldout_selected = 0.0
    bootstrap_pairs = []
    for cases in runs:
        for timings in cases.values():
            medians = [median(samples) for samples in timings]
            for method, ms in enumerate(medians):
                totals[method] += ms
            hindsight += min(medians[:3])
            for train in (0, 1):
                choice = min(range(3), key=lambda i: median(timings[i][train::2]))
                heldout_selected += median(timings[choice][1 - train::2])
                heldout_fixed += median(timings[2][1 - train::2])
            bootstrap_pairs.append((timings[2], timings[3]))
    uniform, _, fixed, selector = (t / len(runs) for t in totals)
    hindsight /= len(runs)

    # Draw each input/run's rounds independently, using the same indices for both plans.
    # The common factor 1 / len(runs) cancels in the ratio of device means.
    rng = random.Random(817020)
    bootstrap = []
    for _ in range(5000):
        fixed_trial = selector_trial = 0.0
        for fixed_times, selector_times in bootstrap_pairs:
            sample = rng.choices(range(len(fixed_times)), k=len(fixed_times))
            fixed_trial += median(fixed_times[i] for i in sample)
            selector_trial += median(selector_times[i] for i in sample)
        bootstrap.append(savings(fixed_trial, selector_trial))
    percentiles = quantiles(bootstrap, n=200, method="inclusive")
    return [fixed, selector, hindsight, savings(fixed, selector), savings(fixed, hindsight),
            savings(heldout_fixed, heldout_selected), percentiles[4], percentiles[194]], uniform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path, help="archived RTX core directory")
    parser.add_argument("output", nargs="+", type=Path)
    parser.add_argument("--device-run", nargs=2, action="append", default=[],
                        metavar=("MODEL", "ROUNDS_CSV"), help="repeat for each additional timing run")
    args = parser.parse_args()
    device_runs = {"rtxpro6000": [load_run([args.core / "results" / name / file for file in RAW_SPLITS])
                                  for name in ("matched51", "matched51-repeat")]}
    with (args.core / "four-device-summary.csv").open(newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        other_rows = [row for row in reader if row[0] in ("a100", "h200", "b300")]
    if [row[0] for row in other_rows] != ["a100", "h200", "b300"]:
        raise ValueError("Expected published rows for A100, H200 and B300")
    for model, path in args.device_run:
        if model in {row[0] for row in other_rows}:
            parser.error(f"Already using a published row for {model}")
        device_runs.setdefault(model, []).append(load_run([Path(path)]))
    reference_ids = device_runs["rtxpro6000"][0].keys()
    rows = list(other_rows)
    for model, runs in device_runs.items():
        if any(run.keys() != reference_ids for run in runs):
            raise ValueError(f"Unmatched input IDs for {model}")
        summary, uniform = summarize_runs(runs)
        rows.append([model, *(f"{v:.6f}" for v in summary)])
        print(f"{model}: uniform {uniform:.6f} ms, selector savings vs uniform {savings(uniform, summary[1]):.6f}%")
    for path in args.output:
        with path.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
