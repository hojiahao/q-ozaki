"""Produce one summary row per device from any collection of matched timing runs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from tools.summarize_device_repeats import load_run, summarize_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, action="append", required=True,
                        metavar=("MODEL", "ROUNDS_CSV"), help="repeat for each independent run")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    device_runs = defaultdict(list)
    input_ids = None
    for model, filename in args.run:
        timings = load_run([Path(filename)])
        if input_ids is None:
            input_ids = set(timings)
        elif input_ids != timings.keys():
            raise ValueError(f"different input IDs in {filename}")
        device_runs[model].append(timings)

    with (Path(__file__).with_name("six-device-display.csv")).open(newline="") as source:
        header = next(csv.reader(source))
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for model, runs in device_runs.items():
            statistics, _ = summarize_runs(runs)
            writer.writerow([model, *(f"{value:.6f}" for value in statistics)])


if __name__ == "__main__":
    main()
