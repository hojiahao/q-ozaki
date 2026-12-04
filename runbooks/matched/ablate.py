"""Recompute the selector ablation from per-case costs and measured endpoint times."""
import argparse
import csv
import sys
from pathlib import Path


def select(row, variant):
    if int(row["fallback"]) or int(row["rectangles"]) == 1:
        return "global"
    if variant != "no_small_gate" and int(row["m"]) * int(row["n"]) * int(row["k"]) < 64_000_000:
        return "global"
    prefix = "" if variant == "no_padding" else "padded_"
    uniform, grouped = (int(row[prefix + name]) for name in ("uniform", "grouped"))
    margin = 0 if variant == "no_fraction_margin" else 0.06 * uniform
    overhead = 0 if variant == "no_launch_penalty" else 350_000_000 * (int(row["rectangles"]) - 1)
    return "group8" if uniform - grouped > margin + overhead else "global"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="?",
                        default=Path(__file__).with_name("a100-ablation-inputs.csv"))
    args = parser.parse_args()
    with args.cases.open(newline="") as source:
        rows = list(csv.DictReader(source))
    output = csv.writer(sys.stdout)
    output.writerow(["policy", "cases", "hits", "chosen_endpoint_ms"])
    for variant in ("frozen", "no_padding", "no_launch_penalty", "no_fraction_margin", "no_small_gate"):
        hits, total = 0, 0.0
        for row in rows:
            policy = select(row, variant)
            if variant == "frozen" and policy != row["selected"]:
                raise ValueError(f"Frozen rule disagrees with logged choice for {row['case']}")
            hits += policy == row["best_fixed"]
            total += float(row[policy + "_ms"])
        output.writerow([variant, len(rows), hits, f"{total:.6f}"])


if __name__ == "__main__":
    main()
