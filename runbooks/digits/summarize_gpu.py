"""Summarize each issued product once, using the median of its paired rounds."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def main(raw, output):
    entries = list(csv.DictReader(raw.open()))
    cells = defaultdict(list)
    for entry in entries:
        cells[entry["case"], entry["method"]].append(entry)
    cases = {name for name, _ in cells}
    expected = {f"digits-fold{fold}-{phase}" for fold in range(1, 4) for phase in ("fit", "predict")}
    if expected != cases:
        raise ValueError("unexpected application trace")
    summary = []
    for method in ("global", "group8", "group32", "auto", "native"):
        times = defaultdict(float)
        wrong_count = checked_count = 0
        plans = set()
        for case in sorted(cases):
            rows = cells[case, method]
            if sorted(int(r["rep"]) for r in rows) != list(range(11)):
                raise ValueError("invalid round set")
            counts = {(int(r["mismatches"]), int(r["checked"]), r["selected"]) for r in rows}
            if len(counts) != 1:
                raise ValueError("rounds disagree on selected plan or correctness counts")
            wrong, count, choice = counts.pop()
            if count != 512:
                raise ValueError("expected 512 witnesses")
            plans.add(choice)
            wrong_count += wrong
            checked_count += count
            times[case.rsplit("-", 1)[1]] += median(float(r["ms"]) for r in rows)
        summary.append(dict(method=method, fit_sum_ms=round(times["fit"], 6),
                            predict_sum_ms=round(times["predict"], 6),
                            six_call_sum_ms=round(sum(times.values()), 6),
                            wrong=wrong_count, checked=checked_count, plans="+".join(sorted(plans))))
    if len(entries) != 330:
        raise ValueError("unexpected extra trials")
    with output.open("w", newline="") as stream:
        write = csv.DictWriter(stream, fieldnames=summary[0].keys())
        write.writeheader()
        write.writerows(summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
