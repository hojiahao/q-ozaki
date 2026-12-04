"""Encode keys at cache append and score later queries from serialized mixed-width rows."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import statistics
import struct

# Each successive interval contains four shifted INT4 levels.
COARSE = (-7, -2, 0, 7)
THRESHOLDS = (0, 0.125, 0.25, 0.5)


def read_capture(path):
    fields = path.read_text().split()
    if fields[0] != "QOZQKV1":
        raise ValueError("invalid capture header")
    rows, dim = map(int, fields[1:3])
    # Decimal tokens were emitted with 9 significant digits from upstream FP32.
    values = [struct.unpack("<f", struct.pack("<f", float(s)))[0] for s in fields[3:]]
    if rows < 2 or dim < 1 or len(values) != (1+2*rows)*dim or not all(map(math.isfinite,values)):
        raise ValueError("invalid FP32 capture")
    vectors = [values[i:i+dim] for i in range(0, len(values), dim)]
    return vectors[0], vectors[1:1+rows], vectors[1+rows:]


def packed(codes, bits):
    data = bytearray((len(codes)*bits + 7)//8)
    for i, code in enumerate(codes):
        data[i*bits//8] |= code << ((i*bits) % 8)
    return data


def encode(keys, threshold):
    """Uses only keys. Groups of eight consecutive rows share one tag byte."""
    rows, dim = len(keys), len(keys[0])
    data = bytearray(struct.pack("<II", rows, dim))
    coarse_count = 0
    for start in range(0, rows-1, 8):
        tag_offset = len(data)
        if threshold is not None:
            data.append(0)
        for j, key in enumerate(keys[start:min(start+8, rows-1)]):
            maximum = max(map(abs, key))
            step = maximum/7
            codes = [8 + int(math.copysign(math.floor(abs(x)/step + 0.5), x))
                     if maximum else 8 for x in key]
            coarse = [c >> 2 for c in codes]
            # Distance to the matched INT4 row, in integer-level units.
            delta2 = sum((COARSE[h]-(c-8))**2 for h,c in zip(coarse,codes))
            norm2 = sum((c-8)**2 for c in codes)
            short = threshold is not None and delta2 <= threshold**2 * norm2
            if short:
                data[tag_offset] |= 1 << j
                coarse_count += 1
            data.extend(struct.pack("<f", maximum))
            data.extend(packed(coarse,2) if short else packed(codes,4))
    data.extend(struct.pack(f"<{dim}f", *keys[-1]))
    return bytes(data), coarse_count


def scores(data, query, tagged):
    rows, dim = struct.unpack_from("<II",data)
    if dim != len(query):
        raise ValueError("key and query dimensions disagree")
    offset, products, result = 8, 0, []
    scale = math.sqrt(dim)
    for start in range(0, rows-1, 8):
        tag = data[offset] if tagged else 0
        offset += int(tagged)
        for j in range(min(8,rows-1-start)):
            short = (tag >> j) & 1
            bits = 2 if short else 4
            maximum, = struct.unpack_from("<f", data, offset)
            offset += 4
            total = 0.0
            for i,q in enumerate(query):
                code = (data[offset+i*bits//8] >> ((i*bits)%8)) & ((1<<bits)-1)
                coeff = COARSE[code] if short else code-8
                if coeff:
                    total += q*coeff
                    products += 1
            offset += (dim*bits+7)//8
            result.append(total*(maximum/7)/scale)
    current = struct.unpack_from(f"<{dim}f",data,offset)
    if offset+dim*4 != len(data):
        raise ValueError("incorrect payload length")
    result.append(sum(q*k for q,k in zip(query,current))/scale)
    return result, products


def output(logits, values):
    mx = max(logits)
    p = [math.exp(x-mx) for x in logits]
    den = sum(p)
    return [sum(x*y for x,y in zip(p,col))/den for col in zip(*values)]


def evaluate(path, outdir):
    query, keys, values = read_capture(path)
    dim = len(query)
    truth = [sum(q*k for q,k in zip(query,key))/math.sqrt(dim) for key in keys]
    reference = output(truth,values)
    base_scores = None
    records = []
    for threshold in (None, *THRESHOLDS):
        payload, shortened = encode(keys, threshold)
        mode = "fixed4" if threshold is None else f"append_{threshold:g}"
        (outdir/f"{mode}.bin").write_bytes(payload)
        result, products = scores(payload,query,threshold is not None)
        if base_scores is None:
            base_scores = result
        if threshold == 0 and result != base_scores:
            raise ArithmeticError("lossless mode changed a score")
        value = output(result, values)
        ref_norm = math.sqrt(sum(x*x for x in reference))
        error = math.sqrt(sum((a-b)**2 for a,b in zip(value,reference)))
        records.append(dict(mode=mode,capture=path.parent.name,history_rows=len(keys)-1,
                            coarse_rows=shortened,tag_bytes=0 if threshold is None else (len(keys)+6)//8,
                            key_bytes=len(payload),key_logical_read_bytes=len(payload),value_bytes=4*dim*len(values),
                            history_nonzero_products=products,max_score_delta_vs_fixed=max(abs(x-y) for x,y in zip(result,base_scores)),
                            output_l2=error,output_relative_l2=error/ref_norm if ref_norm else None))
    return records


def save(path, records):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("inputs",type=Path,nargs="+")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    records=[]
    for i,path in enumerate(args.inputs):
        dest = args.out / f"input-{i:03d}"
        dest.mkdir()
        records.extend(evaluate(path,dest))
    save(args.out/"paired.csv",records)
    totals=[]
    for mode in dict.fromkeys(x["mode"] for x in records):
        group = [x for x in records if x["mode"] == mode]
        sums = {k:sum(x[k] for x in group) for k in ("history_rows","coarse_rows","tag_bytes",
                 "key_bytes","key_logical_read_bytes","value_bytes","history_nonzero_products")}
        errors = [x["output_relative_l2"] for x in group if x["output_relative_l2"] is not None]
        totals.append(dict(mode=mode,captures=len(group),**sums,median_rel_l2=statistics.median(errors) if errors else None,
                           max_rel_l2=max(errors) if errors else None))
    save(args.out/"summary.csv",totals)
    with (args.out/"inputs.sha256").open("w") as f:
        for path in args.inputs:
            print(hashlib.sha256(path.read_bytes()).hexdigest(),path,file=f)
    with (args.out/"SHA256SUMS").open("w") as f:
        for p in sorted(args.out.rglob("*")):
            if p.is_file() and p.name!="SHA256SUMS":
                print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(args.out),file=f)


if __name__ == "__main__":
    main()
