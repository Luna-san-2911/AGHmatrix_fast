"""Minimal command-line interface for the GPU-native VanRaden implementation."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile


def write_matrix(path, names, matrix):
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, prefix=".aghmatrix-",
                                         delete=False) as handle:
            tmp = Path(handle.name)
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["", *names])
            for sample, row in zip(names, matrix):
                writer.writerow([sample, *(format(float(x), ".17g") for x in row)])
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="GPU-native tetraploid VanRaden from BGZIP VCF")
    parser.add_argument("--vcf", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-blocks", type=int, default=2048,
                        help="BGZF members per batch (default: 2048; range: 1-8192)")
    args = parser.parse_args(argv)
    try:
        if not args.vcf.is_file():
            raise ValueError("Input VCF does not exist or is not a regular file")
        if args.vcf.resolve() == args.output.resolve() or (
            args.output.exists() and os.path.samefile(args.vcf, args.output)
        ):
            raise ValueError("Output must not overwrite input VCF")
        if not args.output.parent.is_dir():
            raise ValueError("Output directory does not exist")
        from .pipeline import compute
        names, matrix, stats = compute(args.vcf, args.gpu, args.batch_blocks)
        write_matrix(args.output, names, matrix)
        print(json.dumps(stats, sort_keys=True), file=sys.stderr)
    except Exception as exc:
        print(f"aghmatrix-fast: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
