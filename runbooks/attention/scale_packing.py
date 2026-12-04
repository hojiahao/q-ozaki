"""Losslessly pack the per-row FP32 maxima of a symmetric INT4 key cache."""
import argparse
import hashlib
from pathlib import Path
import struct

from append_packing import encode, output, read_capture, save, scores

GROUP = 16
RAW = 255
MANTISSA = (1 << 23) - 1


def pack_scales(words):
    """Accept FP32 bit patterns and return one independently decodable group."""
    raw = bytes([RAW]) + struct.pack(f"<{len(words)}I", *words)
    exponents = [(word >> 23) & 255 for word in words]
    if not all(0 < exp < 255 and word < 1 << 31 for exp,word in zip(exponents,words)):
        return raw
    low = min(exponents)
    width = (max(exponents) - low).bit_length()
    lane_bits = 23 + width
    size = (len(words) * lane_bits + 7) // 8
    if size + 2 >= len(raw):
        return raw
    payload = 0
    for i,word in enumerate(words):
        lane = ((exponents[i] - low) << 23) | (word & MANTISSA)
        payload |= lane << (i * lane_bits)
    return bytes([width, low]) + payload.to_bytes(size, "little")


def read_scales(data, offset, count):
    tag = data[offset]
    if tag == RAW:
        return struct.unpack_from(f"<{count}I", data, offset+1), offset + 1 + 4 * count
    if tag > 8:
        raise ValueError("unknown exponent-width tag")
    low = data[offset+1]
    lane_bits = 23 + tag
    size = (count * lane_bits + 7) // 8
    end = offset + 2 + size
    if end > len(data):
        raise ValueError("truncated scale group")
    packed = int.from_bytes(data[offset+2:end], "little")
    words = []
    for _ in range(count):
        lane = packed & ((1 << lane_bits) - 1)
        exponent = low + (lane >> 23)
        if not 0 < exponent < 255:
            raise ValueError("invalid exponent in packed group")
        words.append((exponent << 23) | (lane & MANTISSA))
        packed >>= lane_bits
    if packed:
        raise ValueError("nonzero scale group padding")
    return words, end


def transcode(fixed):
    rows, dim = struct.unpack_from("<II", fixed)
    stride = 4 + (dim+1)//2
    encoded = bytearray(fixed[:8])
    offset, packed_groups, raw_groups = 8, 0, 0
    for start in range(0, rows-1, GROUP):
        count = min(GROUP, rows-1-start)
        words = [struct.unpack_from("<I",fixed,offset+i*stride)[0] for i in range(count)]
        scales = pack_scales(words)
        encoded.extend(scales)
        packed_groups += scales[0] != RAW
        raw_groups += scales[0] == RAW
        for _ in words:
            encoded.extend(fixed[offset+4:offset+stride])
            offset += stride
    encoded.extend(fixed[offset:])
    return bytes(encoded), packed_groups, raw_groups


def restore(encoded):
    rows, dim = struct.unpack_from("<II",encoded)
    rebuilt = bytearray(encoded[:8])
    offset, width = 8, (dim+1)//2
    for start in range(0,rows-1,GROUP):
        count = min(GROUP,rows-1-start)
        words,offset = read_scales(encoded,offset,count)
        for word in words:
            rebuilt.extend(struct.pack("<I",word))
            rebuilt.extend(encoded[offset:offset+width])
            offset += width
    if len(encoded) - offset != 4 * dim:
        raise ValueError("invalid current key size")
    rebuilt.extend(encoded[offset:])
    return bytes(rebuilt)


def self_test():
    for words in ([0,1,0x7fc01234,0xff800000], [0x80000000], [0x7f7fffff]*16,
                  [0x3f800000+i*163+((i%4)<<23) for i in range(16)],
                  [0x3f800001], [0x01000000,0x6f000000]*8):
        data = pack_scales(words)
        restored, end = read_scales(data,0,len(words))
        if list(restored) != words or end != len(data) or len(data) > len(words)*4+1:
            raise RuntimeError("scale test failed")
    for dim in [1,3,7,8,64]:
        for rows in [2,16,17,18,32,33,34]:
            operands = [[float(i+j) for i in range(dim)] for j in range(rows)]
            fixed,_ = encode(operands,None)
            packed,_,_ = transcode(fixed)
            if restore(packed) != fixed or len(packed)-len(fixed) > (rows-2)//GROUP+1:
                raise RuntimeError("key block boundary test failed")


def bits(values):
    return struct.pack(f"<{len(values)}d", *values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("inputs",type=Path,nargs="+")
    args=parser.parse_args()
    self_test()
    args.out.mkdir(parents=True,exist_ok=False)
    records=[]
    for i,path in enumerate(args.inputs):
        query,keys,values = read_capture(path)
        fixed,_ = encode(keys,None)
        packed,compressed,raw = transcode(fixed)
        rebuilt = restore(packed)
        if rebuilt != fixed:
            raise ArithmeticError("key nibble, FP32 scale, or current key changed")
        a,_ = scores(fixed,query,False)
        b,_ = scores(rebuilt,query,False)
        if bits(a) != bits(b) or bits(output(a,values)) != bits(output(b,values)):
            raise ArithmeticError("score or attention output changed")
        dest = args.out/f"input-{i:03d}"
        dest.mkdir()
        (dest/"fixed4.bin").write_bytes(fixed)
        (dest/"packed.bin").write_bytes(packed)
        records.append(dict(capture=path.parent.name,history_rows=len(keys)-1,
                            fixed_key_bytes=len(fixed),packed_key_bytes=len(packed),
                            value_bytes=4*len(keys)*len(query),packed_blocks=compressed,raw_blocks=raw,
                            checked_scales=len(keys)-1,checked_scores=len(a),checked_outputs=len(query),
                            fixed_key_sha256=hashlib.sha256(fixed).hexdigest()))
    save(args.out/"paired.csv",records)
    totals = {key:sum(x[key] for x in records) for key in list(records[0])[1:-1]}
    deltas = [x['fixed_key_bytes']-x['packed_key_bytes'] for x in records]
    save(args.out/"summary.csv",[dict(captures=len(records),**totals,
                                       smallest_key_saving_B=min(deltas),largest_key_saving_B=max(deltas))])
    with (args.out/"inputs.sha256").open("w") as f:
        for path in args.inputs:
            print(hashlib.sha256(path.read_bytes()).hexdigest(),path,file=f)
    with (args.out/"SHA256SUMS").open("w") as f:
        for path in sorted(args.out.rglob("*")):
            if path.is_file() and path.name!="SHA256SUMS":
                print(hashlib.sha256(path.read_bytes()).hexdigest(),path.relative_to(args.out),file=f)


if __name__ == "__main__":
    main()
