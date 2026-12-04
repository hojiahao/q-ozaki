#!/usr/bin/env python3
"""Store common binary64 row bytes once and restore the original width-study input files."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from width_witnesses import HEADER, PAIR, sha256

ROOT = Path(__file__).resolve().parents[1]


def pack_case(case, entry, stage, index, bank):
    with case.open("rb") as stream, (stage / (entry["id"] + ".map")).open("xb") as dst:
        header = stream.read(HEADER.size)
        dst.write(header)
        m,n,k,count = HEADER.unpack(header)
        for _ in range(m+n):
            row = stream.read(k*8)
            if len(row) != k*8:
                raise ValueError("truncated input row")
            digest = hashlib.sha256(row).digest()
            row_id = index.get(digest)
            if row_id is None:
                row_id = len(index)
                bank.write(row)
                index[digest] = row_id
            dst.write(struct.pack("<I",row_id))
        checks = stream.read()
        if len(checks) != PAIR.size*count:
            raise ValueError("incorrect reference tail length")
        dst.write(checks)


def unpack(archive, entry, output=None):
    case_id = entry["id"]
    data = (archive / (case_id + ".map")).read_bytes()
    m,n,k,count = HEADER.unpack_from(data)
    pattern = struct.Struct(f"<{m+n}I")
    row_ids = pattern.unpack_from(data,HEADER.size)
    refs = data[HEADER.size + pattern.size:]
    if len(refs) != count * PAIR.size:
        raise ValueError("corrupt reference tail")
    digest = hashlib.sha256()
    def send(chunk):
        if output:
            output.write(chunk)
        digest.update(chunk)
    send(data[:HEADER.size])
    with (archive / f"rows-k{k}.bin").open("rb") as bank:
        for row_id in row_ids:
            bank.seek(row_id*k*8)
            row = bank.read(k*8)
            if len(row) != k*8:
                raise ValueError("truncated row bank")
            send(row)
    send(refs)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"restored input digest differs for {case_id}")


def create(manifest, archive, generator):
    if archive.exists():
        raise FileExistsError(archive)
    with manifest.open(newline="") as src:
        entries = list(csv.DictReader(src))
    with tempfile.TemporaryDirectory(dir=archive.parent) as temp, tempfile.TemporaryDirectory() as scratch:
        stage = Path(temp) / "raw-inputs"
        stage.mkdir()
        ks = sorted({int(e["k"]) for e in entries})
        indices = {k:{} for k in ks}
        banks = {k:(stage / f"rows-k{k}.bin").open("xb") for k in ks}
        try:
            for entry in entries:
                case = Path(scratch) / (entry["id"] + ".bin")
                keys = ("m","n","k","wide_rows","wide_cols","layout","seed","reference_outputs")
                subprocess.run([str(generator),str(case)] + [entry[s] for s in keys],check=True)
                if sha256(case) != entry["sha256"]:
                    raise ValueError(f"generator differs for {entry['id']}")
                k = int(entry["k"])
                pack_case(case,entry,stage,indices[k],banks[k])
                case.unlink()
        finally:
            for bank in banks.values():
                bank.close()
        records = [{key:r[key] for key in ("id","bytes","sha256")} for r in entries]
        (stage / "index.json").write_text(json.dumps(records, indent=2) + "\n")
        for entry in records:
            unpack(stage,entry)
        stage.rename(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    pack = sub.add_parser("pack")
    pack.add_argument("manifest",type=Path)
    pack.add_argument("archive",type=Path)
    pack.add_argument("--generator",type=Path,default=ROOT / "build/generate_width_sweep")
    restore = sub.add_parser("restore")
    restore.add_argument("archive",type=Path)
    restore.add_argument("case")
    restore.add_argument("output",type=Path)
    args = parser.parse_args()
    if args.mode == "pack":
        create(args.manifest,args.archive,args.generator.resolve())
    else:
        entries = json.loads((args.archive / "index.json").read_text())
        entry, = (r for r in entries if r["id"] == args.case)
        with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
            unpack(args.archive,entry,tmp)
            tmp.flush()
            os.link(tmp.name,args.output)


if __name__ == "__main__":
    main()
