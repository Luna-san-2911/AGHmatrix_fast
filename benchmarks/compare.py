"""Compare labelled square matrices; fail on ordering or numerical disagreement."""
import argparse
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    ids = rows[0][1:]
    if len(set(ids)) != len(ids) or [row[0] for row in rows[1:]] != ids:
        raise ValueError(f"{path}: row and column IDs differ or are duplicated")
    matrix = np.asarray([row[1:] for row in rows[1:]], dtype=np.float64)
    if matrix.shape != (len(ids), len(ids)) or not np.isfinite(matrix).all():
        raise ValueError(f"{path}: invalid relationship matrix")
    return ids, matrix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("gpu")
    args = p.parse_args()
    ids, a = load(args.reference)
    ids2, b = load(args.gpu)
    if ids != ids2:
        raise SystemExit("Sample IDs/order differ; do not compare unaligned matrices")
    diff = a - b
    denom = np.linalg.norm(a)
    report = {"samples": len(ids), "max_abs_error": float(np.max(np.abs(diff))),
              "relative_frobenius_error": float(np.linalg.norm(diff) / denom),
              "trace_reference": float(np.trace(a)), "trace_gpu": float(np.trace(b)),
              "max_symmetry_error": float(np.max(np.abs(b - b.T)))}
    print(json.dumps(report, indent=2))
    if report["max_abs_error"] > 1e-8 or report["relative_frobenius_error"] > 1e-10:
        raise SystemExit("FP64 acceptance thresholds not met")


if __name__ == "__main__":
    main()
