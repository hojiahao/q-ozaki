"""Input hashes and independent exact witnesses for the width-distribution experiment."""
import csv
import hashlib
import mmap
from math import gcd
from fractions import Fraction
from pathlib import Path
import random
import struct

HEADER = struct.Struct("<4I")
PAIR = struct.Struct("<QQ")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def supplemental_indices(case, main):
    m, n = int(case["m"]), int(case["n"])
    stride = 17 if case["layout"] == "scattered" else 1
    wide_rows = {(stride * i) % m for i in range(int(case["wide_rows"]))}
    wide_cols = {(stride * i) % n for i in range(int(case["wide_cols"]))}
    rows = (sorted(set(range(m)) - wide_rows), sorted(wide_rows))
    cols = (sorted(set(range(n)) - wide_cols), sorted(wide_cols))
    # Rank candidates by a fixed RNG within each of the four width rectangles.
    rng = random.Random(int(case["seed"]) ^ 63749)
    for ri, row_group in enumerate(rows):
        for ci, col_group in enumerate(cols):
            # Probe a permutation prefix of the Cartesian product via an odd coprime stride.
            size = len(row_group) * len(col_group)
            if not size:
                raise ValueError("supplementary experiment needs two nonempty width classes")
            step = rng.randrange(1, size + 1)
            while gcd(step, size) != 1:
                step = step % size + 1
            start = rng.randrange(size)
            accepted = 0
            for t in range(size):
                r, c = divmod((start + t * step) % size, len(col_group))
                index = row_group[r] * n + col_group[c]
                if index in main:
                    continue
                yield index, ("narrow", "wide")[ri], ("narrow", "wide")[ci]
                accepted += 1
                if accepted == 8:
                    break
            if accepted < 8:
                raise ValueError("insufficient distinct supplemental coordinates for this plan")


def exact_dot_bits(data, m, n, k, index):
    i, j = divmod(index, n)
    row = struct.Struct(f"<{k}d")
    a = row.unpack_from(data, HEADER.size + i * row.size)
    b = row.unpack_from(data, HEADER.size + (m + j) * row.size)
    # The synthetic generator uses binary64 significands times 2^-52 or
    # 2^-116. Scale each operand exactly to the common integer grid.
    def grid(x):
        p, q = x.as_integer_ratio()
        shift = 117 - q.bit_length()
        if shift < 0:
            raise ValueError("input outside the generator's exact grid")
        return p << shift
    total = sum(grid(x) * grid(y) for x, y in zip(a, b))
    return struct.unpack("<Q", struct.pack("<d", float(Fraction(total, 1 << 232))))[0]


def inspect_case(path, case, witness_csv):
    m, n, k, count = (int(case[name]) for name in ("m", "n", "k", "reference_outputs"))
    tail = HEADER.size + (m+n)*k*8
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if HEADER.unpack_from(data) != (m, n, k, count) or len(data) != tail + count * PAIR.size:
            raise ValueError("generator output length or header mismatch")
        main = list(PAIR.iter_unpack(data[tail:]))
        indices = {i for i, _ in main}
        if len(indices) != count or any(i >= m*n for i in indices):
            raise ValueError("invalid reference indices")
        for index, bits in (main[0], main[-1]):
            if exact_dot_bits(data, m, n, k, index) != bits:
                raise ValueError("independent exact dot disagrees with generator")
        extra = [(i, exact_dot_bits(data,m,n,k,i),row,col)
                 for i,row,col in supplemental_indices(case, indices)]
        wide_rows = int(case["wide_rows"])
        wide_cols = int(case["wide_cols"])
        stride = 17 if case["layout"] == "scattered" else 1
        wr = {(stride*i) % m for i in range(wide_rows)}
        wc = {(stride*j) % n for j in range(wide_cols)}
        with witness_csv.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["set","row","column","row_class","column_class","binary64_bits_hex"])
            for i, bits in main:
                r, c = divmod(i,n)
                writer.writerow(["preregistered",r,c,"wide" if r in wr else "narrow",
                                 "wide" if c in wc else "narrow",f"{bits:016x}"])
            for i,bits,row,col in extra:
                writer.writerow(["supplemental",i//n,i%n,row,col,f"{bits:016x}"])
        return b"".join(PAIR.pack(i,bits) for i,bits,_,_ in extra)
