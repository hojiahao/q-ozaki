#!/usr/bin/env python3
"""Verify all four paired policies and emit the per-case data for the width figure."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from run_width_study import METHODS, REPS, checked_rows, read_csv, write_csv
from width_witnesses import sha256


def extract(inputs, timed):
    references = read_csv(inputs / "inputs.csv")
    observed = read_csv(timed / "inputs.csv")
    if len(references) != 24 or observed != references:
        raise ValueError("GPU manifest differs from the complete 24-input CPU manifest")
    work = {r["case"]:r for r in read_csv(inputs / "channel-work.csv")}
    data = []
    for case in references:
        name = case["id"]
        folder = timed / name
        info = json.loads((folder / "case.json").read_text())
        if info["input"] != case or work[name]["sha256"] != case["sha256"]:
            raise ValueError(f"case metadata disagrees for {name}")
        for file, checksum in info["files"].items():
            if sha256(folder / file) != checksum:
                raise ValueError(f"raw file hash mismatch for {folder / file}")
        measured = checked_rows(folder / "certified.csv",case,METHODS,REPS,512)
        native = checked_rows(folder / "native.csv",case,["native"],REPS,512)
        checked_rows(folder / "supplemental-checks.csv",case,METHODS,1,32)
        r = {"case":name, **{field:case[field] for field in ("m","n","k","wide_rows","wide_cols","layout","seed")},
             "sha256":case["sha256"],"uniform_work":work[name]["uniform"],"grouped_work":work[name]["grouped"]}
        for method in METHODS + ["native"]:
            values = [float(row["ms"]) for row in measured + native if row["method"] == method]
            r[method + "_ms"] = median(values)
        choices = {row["selected"] for row in measured if row["method"] == "auto"}
        if len(choices) != 1:
            raise ValueError(f"selector changed its plan on {name}")
        r["selected"] = choices.pop()
        r["native_mismatches"] = max(int(row["mismatches"]) for row in native)
        data.append(r)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--timings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = extract(args.inputs,args.timings)
    write_csv(args.output,data)
    groups = defaultdict(list)
    for row in data:
        groups[int(row["m"]),int(row["m"])//int(row["wide_rows"])].append(row)
    for (m,denom), rows in groups.items():
        savings = [100*(1-r["group8_ms"]/r["global_ms"]) for r in rows]
        print(f"{m}, 1/{denom}: median saving {median(savings):.3f}%, range {min(savings):.3f} to {max(savings):.3f}")
    totals={m:sum(r[m+"_ms"] for r in data) for m in METHODS+["native"]}
    print("sum of per-input medians, ms",totals)
    print("8-bit grouping wins:",sum(r["group8_ms"]<r["global_ms"] for r in data),"/ 24")
    print("auto plans", {p:sum(r["selected"]==p for r in data) for p in ["global","group8"]})
    print("native mismatch count",sum(r["native_mismatches"] for r in data))


if __name__ == "__main__":
    main()
