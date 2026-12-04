#!/usr/bin/env python3
"""Replay the RaBitQ and TurboQuant inner-product estimators on one attention head."""
import argparse
import csv
import hashlib
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import betaincc, betaincinv, gammaln


def load_capture(path):
    with path.open() as source:
        magic, rows, width = source.readline().split()
        t, d = int(rows), int(width)
        if magic != "QOZQKV1" or t < 2 or d < 2:
            raise ValueError("Expected QOZQKV1, at least two tokens and two coordinates")
        data = np.array(source.read().split(), dtype=np.float32).astype(np.float64)
    if data.size != (1 + 2 * t) * d or not np.isfinite(data).all():
        raise ValueError("Invalid QKV dimensions or nonfinite data")
    return data[:d], data[d:(1+t)*d].reshape(t, d), data[(1+t)*d:].reshape(t, d)


@lru_cache(maxsize=None)
def sphere_codebook(d, bits):
    """Lloyd centroids for an axis of a uniform point on the unit sphere."""
    alpha = (d - 1) / 2
    half = 2 ** (bits - 1)
    probabilities = (np.arange(half) + 0.5) / half
    centroids = np.sqrt(betaincinv(0.5, alpha, probabilities))
    norm = np.exp(gammaln(d / 2) - gammaln(alpha)) / np.sqrt(np.pi)
    for _ in range(10000):
        edges = np.r_[0, (centroids[:-1] + centroids[1:]) / 2, 1]
        # Integrals of f and x*f on each positive interval. Symmetry supplies
        # all negative centers and fixes the boundary at zero.
        tail = 0.5 * betaincc(0.5, alpha, edges ** 2)
        mass = tail[:-1] - tail[1:]
        power = (1 - edges ** 2) ** alpha
        moment = norm * (power[:-1] - power[1:]) / (d - 1)
        updated = moment / mass
        if np.max(np.abs(updated - centroids)) < 1e-12:
            return np.r_[-updated[::-1], updated].astype(np.float32)
        centroids = updated
    raise RuntimeError("Lloyd centroids failed to converge")


def pack_rows(indices, bits):
    shifts = np.arange(bits, dtype=np.uint8)
    planes = (indices[:, :, None].astype(np.uint8) >> shifts) & 1
    return np.packbits(planes.reshape(len(indices), -1), axis=1, bitorder="little")


def unpack_rows(payload, d, bits):
    flags = np.unpackbits(payload, axis=1, count=d * bits, bitorder="little")
    planes = flags.reshape(len(payload), d, bits)
    return planes @ (1 << np.arange(bits))


def positive_sign(values):
    return np.where(values >= 0, 1., -1.)


def orthogonal_draw(rng, d):
    matrix, upper = np.linalg.qr(rng.standard_normal((d, d)))
    return (matrix * positive_sign(np.diag(upper))).astype(np.float32)


def rabitq(query, units, norms, rotation):
    d = len(query)
    rotated = units @ rotation
    signs = pack_rows(rotated >= 0, 1)
    signed_unit_code = (2 * unpack_rows(signs, d, 1) - 1) / np.sqrt(d)
    align = np.einsum("ij,ij->i", rotated, signed_unit_code)
    # One stored scalar folds key norm and the reciprocal alignment together.
    scale = np.divide(norms, align, out=np.zeros_like(norms), where=norms > 0).astype(np.float32)
    scores = (signed_unit_code @ (query @ rotation)) * scale
    reconstruction = (signed_unit_code * scale[:, None]) @ rotation.T
    return scores, reconstruction, signs.nbytes, scale.nbytes, rotation.nbytes


def turboquant(query, units, norms, rotation, projection, total_bits):
    d = len(query)
    base_bits = total_bits - 1
    book = sphere_codebook(d, base_bits)
    midpoints = (book[:-1].astype(np.float64) + book[1:]) / 2
    indices = np.searchsorted(midpoints, units @ rotation)
    codes = pack_rows(indices, base_bits)
    centers = book[unpack_rows(codes, d, base_bits)].astype(np.float64)
    coarse = centers @ rotation.T
    residual = units - coarse
    flags = pack_rows((residual @ projection.T) >= 0, 1)
    signs = 2 * unpack_rows(flags, d, 1) - 1
    key_norms = norms.astype(np.float32)
    residual_norms = np.linalg.norm(residual, axis=1).astype(np.float32)
    factor = math.sqrt(math.pi / 2) / d
    scale = residual_norms.astype(np.float64) * factor
    scores = (centers @ (query @ rotation) + (signs @ (query @ projection.T)) * scale) * key_norms
    reconstruction = (coarse + (signs @ projection) * scale[:, None]) * key_norms[:, None]
    return (scores, reconstruction, codes.nbytes + flags.nbytes,
            key_norms.nbytes + residual_norms.nbytes,
            rotation.nbytes + projection.nbytes + book.nbytes)


def softmax(values):
    weights = np.exp(values - values.max())
    return weights / weights.sum()


def evaluate(name, seed, bits, encoded, query, keys, values):
    dots, reconstructed, codes, metadata, shared = encoded
    t, d = keys.shape
    reference = keys @ query / np.sqrt(d)
    scores = np.r_[dots, keys[-1] @ query] / np.sqrt(d)
    distortion = scores - reference
    weights = softmax(scores)
    reference_weights = softmax(reference)
    ref_output = reference_weights @ values
    output_error = np.linalg.norm((weights - reference_weights) @ values)
    ref_norm = np.linalg.norm(ref_output)
    key_payload = codes + metadata + 4 * d
    return {
        "method": name, "seed": seed, "bits_per_code_coordinate": bits,
        "tokens": t, "head_dim": d, "history_codes_bytes": codes,
        "history_metadata_bytes": metadata, "current_key_fp32_bytes": 4 * d,
        "key_payload_bytes": key_payload, "shared_state_bytes": shared,
        "key_payload_plus_shared_bytes": key_payload + shared,
        "unchanged_values_fp32_bytes": t * 4 * d,
        "logical_key_payload_read_bytes": key_payload,
        "history_key_rmse": np.sqrt(np.mean((reconstructed - keys[:-1]) ** 2)),
        "scaled_score_rmse": np.sqrt(np.mean(distortion ** 2)),
        "scaled_score_max_abs": np.max(np.abs(distortion)),
        "attention_weight_l1": np.sum(np.abs(weights - reference_weights)),
        "output_error_l2": output_error,
        "output_error_relative_l2": output_error / ref_norm if ref_norm else "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--turbo-bits", nargs="+", type=int, choices=range(2, 7), default=[2, 3, 4])
    args = parser.parse_args()
    q, k, v = load_capture(args.capture)
    norms = np.linalg.norm(k[:-1], axis=1)
    units = np.divide(k[:-1], norms[:, None], out=np.zeros_like(k[:-1]), where=norms[:, None] > 0)
    results = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        rotation = orthogonal_draw(rng, len(q))
        projection = rng.standard_normal((len(q), len(q))).astype(np.float32)
        ra = rabitq(q, units, norms, rotation)
        results.append(evaluate("rabitq_1", seed, 1, ra, q, k, v))
        for bits in args.turbo_bits:
            turbo = turboquant(q, units, norms, rotation, projection, bits)
            results.append(evaluate(f"turboquant_product_{bits-1}+1", seed, bits, turbo, q, k, v))
    digest = hashlib.sha256(args.capture.read_bytes()).hexdigest()
    for row in results:
        row["capture_sha256"] = digest
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
