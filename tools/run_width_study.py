#!/usr/bin/env python3
"""Regenerate the width inputs one at a time; optionally run the frozen CUDA benchmark."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time

from width_witnesses import HEADER, PAIR, inspect_case, sha256

ROOT = Path(__file__).resolve().parents[1]
PLAN_FIELDS = ["id","m","n","k","wide_rows","wide_cols","layout","seed","reference_outputs"]
METHODS = ["global","group8","group32","auto"]
REPS = 11


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    if not records:
        return
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    Path(tmp.name).replace(path)


def checked_rows(path, case, methods, reps, count):
    records = read_csv(path)
    expected = {(method,rep) for method in methods for rep in range(reps)}
    seen = set()
    for row in records:
        method = row["method"]
        key = method, int(row["rep"])
        ms = float(row["ms"])
        wrong = int(row["mismatches"])
        if (key not in expected or key in seen or row["case"] != case["id"]
            or any(row[f] != case[f] for f in ("m","n","k"))
            or int(row["checked"]) != count or not math.isfinite(ms) or ms <= 0
            or not 0 <= wrong <= count or (method != "native" and wrong)
            or row["selected"] not in (["global","group8"] if method == "auto" else [method])):
            raise ValueError(f"invalid timing record {path}: {row}")
        seen.add(key)
    if seen != expected:
        raise ValueError(f"incomplete paired rounds in {path}")
    return records


def measure(gpu, casefile, result, label, case, methods, reps, count):
    path = result / (label + ".csv")
    if not path.exists():
        attempt = result / (label + "-" + str(time.time_ns()))
        csv_path = attempt.with_suffix(".csv")
        cmd = [str(gpu), str(reps), str(csv_path), "--methods=" + ",".join(methods),
               "--paired-warmup", str(casefile)]
        with attempt.with_suffix(".log").open("x") as log:
            log.write(json.dumps(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        checked_rows(csv_path, case, methods, reps, count)
        csv_path.replace(path)
    return checked_rows(path, case, methods, reps, count)


def run_case(args, case, reference, result):
    result.mkdir(exist_ok=True)
    done = result / "case.json"
    count = int(case["reference_outputs"])
    if done.exists():
        saved = json.loads(done.read_text())
        for name, digest in saved["files"].items():
            if sha256(result / name) != digest:
                raise ValueError(f"stored case checksum mismatch: {result / name}")
        if reference and saved["input"] != reference:
            raise ValueError(f"reference mismatch in resumed {case['id']}")
        return saved
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        path = Path(temp) / (case["id"] + ".bin")
        subprocess.run([str(args.generator),str(path)] + [case[f] for f in PLAN_FIELDS[1:]], check=True)
        witness = result / "witnesses.csv"
        tmp_witness = Path(temp) / "witnesses.csv"
        extra = inspect_case(path, case, tmp_witness)
        input_info = {**case, "bytes":str(path.stat().st_size), "sha256":sha256(path),
                      "witnesses_sha256":sha256(tmp_witness)}
        if reference and input_info != reference:
            raise ValueError(f"regenerated input or independent witnesses differ for {case['id']}")
        if witness.exists() and sha256(witness) != input_info["witnesses_sha256"]:
            raise ValueError(f"partial witness file changed: {witness}")
        shutil.copyfile(tmp_witness, witness)
        if args.keep_inputs:
            saved_input = args.keep_inputs / path.name
            if saved_input.exists():
                if sha256(saved_input) != input_info["sha256"]:
                    raise ValueError(f"retained file checksum mismatch: {saved_input}")
            else:
                with tempfile.NamedTemporaryFile(dir=args.keep_inputs, delete=False) as tmp_input, path.open("rb") as src:
                    shutil.copyfileobj(src, tmp_input, length=1 << 20)
                Path(tmp_input.name).replace(saved_input)
        summary = []
        files = [witness]
        if args.gpu_bench:
            paired = measure(args.gpu_bench,path,result,"certified",case,METHODS,REPS,count)
            native = measure(args.gpu_bench,path,result,"native",case,["native"],REPS,count)
            # The timed run retains its preregistered witnesses and randomized schedule.
            # Reuse the scratch file's operands for a separate correctness-only run.
            m,n,k = (int(case[f]) for f in ("m","n","k"))
            extra_count = len(extra) // PAIR.size
            with path.open("r+b") as data:
                data.write(HEADER.pack(m,n,k,extra_count))
                data.seek(HEADER.size + (m+n)*k*8)
                data.write(extra)
                data.truncate()
            measure(args.gpu_bench,path,result,"supplemental-checks",case,METHODS,1,extra_count)
            files.extend(result / f for f in ["certified.csv","native.csv","supplemental-checks.csv"])
            for method in METHODS + ["native"]:
                rows = [row for row in paired + native if row["method"] == method]
                summary.append({"id":case["id"],"method":method,"rounds":len(rows),
                                "median_ms":statistics.median(float(row["ms"]) for row in rows),
                                "checked_per_round":count,
                                "max_mismatches":max(int(row["mismatches"]) for row in rows),
                                "selected":",".join(sorted({row["selected"] for row in rows}))})
        data = {"input":input_info,"timings":summary,"files":{f.name:sha256(f) for f in files}}
        tmp = result / "case.pending.json"
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(done)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plan", type=Path, default=ROOT / "docs/width-sweep-plan.csv")
    parser.add_argument("--generator", type=Path, default=ROOT / "build/generate_width_sweep")
    parser.add_argument("--gpu-bench", type=Path, help="enable GPU timing with this executable")
    parser.add_argument("--expect-inputs", type=Path, help="input manifest to match exactly")
    parser.add_argument("--scratch", type=Path, help="transient location for a single generated case")
    parser.add_argument("--keep-inputs", type=Path, help="retain all original .bin files in this directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.keep_inputs:
        args.keep_inputs.mkdir(parents=True, exist_ok=True)
    args.generator = args.generator.resolve()
    if args.gpu_bench:
        args.gpu_bench = args.gpu_bench.resolve()
    plan = read_csv(args.plan)
    ids = [row["id"] for row in plan]
    if (not plan or list(plan[0]) != PLAN_FIELDS or len(set(ids)) != len(ids)
        or not all(re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in ids)):
        raise ValueError("invalid plan")
    expected = {}
    if args.expect_inputs:
        reference_rows = read_csv(args.expect_inputs)
        expected = {row["id"]:row for row in reference_rows}
        if len(expected) != len(reference_rows) or set(ids) != set(expected):
            raise ValueError("expected manifest does not cover exactly the plan")
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args, plan, expected)


def run_locked(args, plan, expected):
    sources = ["tools/generate_width_sweep.cpp","tools/width_witnesses.py","tools/run_width_study.py",
               "benchmarks/cases.hpp","include/exact.hpp","benchmarks/gpu_bench.cu",
               "src/cuda/gpu_methods.cuh","src/cuda/gpu_residue.cuh","src/cuda/gpu_wide.cuh"]
    spec = {"plan":sha256(args.plan),"source":{p:sha256(ROOT / p) for p in sources},
            "generator":sha256(args.generator),"gpu_bench":None,"rounds":REPS,"methods":METHODS,
            "expect_inputs":sha256(args.expect_inputs) if args.expect_inputs else None,
            "keep_inputs":str(args.keep_inputs.resolve()) if args.keep_inputs else None}
    if args.gpu_bench:
        spec["gpu_bench"] = sha256(args.gpu_bench)
        spec["CUDA_VISIBLE_DEVICES"] = os.getenv("CUDA_VISIBLE_DEVICES")
        spec["GPU"] = subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version",
                                               "--format=csv,noheader"],text=True).splitlines()
    metadata = args.out / "protocol.json"
    if metadata.exists() and json.loads(metadata.read_text()) != spec:
        raise ValueError("changed protocol or binary; select a new output directory")
    if not metadata.exists():
        metadata.write_text(json.dumps(spec,indent=2) + "\n")
        for path in sources:
            target = args.out / "source" / path
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT / path,target)
        shutil.copyfile(args.plan, args.out / "plan.csv")
    inputs, summary = [], []
    for i, case in enumerate(plan, 1):
        print(f"[{i}/{len(plan)}] {case['id']}", flush=True)
        result = run_case(args,case,expected.get(case["id"]),args.out / case["id"])
        inputs.append(result["input"])
        summary.extend(result["timings"])
        write_csv(args.out / "inputs.csv", inputs)
        write_csv(args.out / "timing-summary.csv", summary)


if __name__ == "__main__":
    main()
