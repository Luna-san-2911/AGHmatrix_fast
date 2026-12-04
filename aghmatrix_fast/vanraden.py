"""GPU-resident VCF framing, decoding, centering and FP64 VanRaden."""
from importlib.resources import files
import numpy as np

MAX_LINE_BYTES = 64 * 1024**2
CENTER_BYTES = 256 * 1024**2
HEADER = b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT"


class GpuVanRaden:
    def __init__(self, cp):
        self.cp = cp
        self.tail = cp.empty(0, dtype=cp.uint8)
        self.samples = None
        self.c = None
        self.markers = 0
        self.header_lines = 0
        self.stats = cp.zeros(2, dtype=cp.uint64)
        source = files("aghmatrix_fast").joinpath("kernels", "parse_vcf.cu").read_text()
        self.kernel = cp.RawKernel(source, "decode_center")

    def _header(self, line):
        raw = line.get().tobytes().rstrip(b"\r")
        fields = raw.split(b"\t")
        if b"\t".join(fields[:9]) != HEADER or len(fields) < 11:
            raise ValueError("Expected #CHROM header with at least two samples and FORMAT")
        samples = [field.decode("utf-8") for field in fields[9:]]
        if any(not s or any(c.isspace() for c in s) for s in samples) or len(set(samples)) != len(samples):
            raise ValueError("VCF sample IDs must be nonempty, unique and contain no whitespace")
        if len(samples) > 2**29 - 1:
            raise ValueError("Too many samples")
        self.samples = samples
        self.c = self.cp.zeros((len(samples), len(samples)), dtype=self.cp.float64)

    def feed(self, text):
        cp = self.cp
        if self.tail.size:
            text = cp.concatenate((self.tail, text))
        ends = cp.flatnonzero(text == 10).astype(cp.int64, copy=False)
        if not ends.size:
            if text.size > MAX_LINE_BYTES:
                raise ValueError("VCF line exceeds 64 MiB")
            self.tail = text
            return
        last = int(ends[-1].item()) + 1
        self.tail = text[last:].copy()
        if self.tail.size > MAX_LINE_BYTES:
            raise ValueError("VCF line exceeds 64 MiB")
        starts = cp.empty_like(ends)
        starts[0] = 0
        starts[1:] = ends[:-1] + 1
        if bool(cp.any(ends - starts > MAX_LINE_BYTES).item()):
            raise ValueError("VCF line exceeds 64 MiB")
        if self.samples is None:
            # All metadata remains on the GPU except the single sample header.
            nonmeta = cp.flatnonzero((text[starts] != 35) |
                                     (ends - starts < 2) |
                                     (text[cp.minimum(starts + 1, ends)] != 35))
            first = int(nonmeta[0].item()) if nonmeta.size else len(ends)
            self.header_lines += first
            if first == len(ends):
                return
            if int(text[starts[first]].item()) != 35:
                raise ValueError("VCF data before #CHROM header")
            self._header(text[int(starts[first].item()):int(ends[first].item())])
            self.header_lines += 1
            starts, ends = starts[first+1:], ends[first+1:]
        if not starts.size:
            return
        # Global GPU delimiter scan; no per-record Python loops.
        first = int(starts[0].item())
        tabs = cp.flatnonzero(text[first:last] == 9).astype(cp.int64, copy=False) + first
        n = len(self.samples)
        tile = max(1, CENTER_BYTES // (8 * n))
        for begin in range(0, int(starts.size), tile):
            a, b = starts[begin:begin+tile], ends[begin:begin+tile]
            m = int(a.size)
            z = cp.empty((m, n), dtype=cp.float64)
            errors = cp.zeros(m, dtype=cp.int32)
            self.kernel((m,), (256,),
                        (text, a, b, tabs, np.int64(tabs.size), np.int32(n),
                         z, errors, self.stats))
            invalid = cp.flatnonzero(errors)
            if invalid.size:
                row = int(invalid[0].item())
                code = int(errors[row].item())
                reason = {1: "invalid column count or unexpected header",
                          2: "not a biallelic variant",
                          3: "GT must be the first FORMAT field",
                          4: "expected unphased tetraploid biallelic GT or missing"}
                raise ValueError(f"VCF data record {self.markers+row+1}: {reason[code]}")
            # CuPy dispatches FP64 GEMM to cuBLAS. Never normalize per batch.
            self.c += z.T @ z
            self.markers += m

    def finish(self):
        cp = self.cp
        if self.tail.size:
            # Accept a final data line without a newline.
            self.feed(cp.asarray([10], dtype=cp.uint8))
        if self.samples is None:
            raise ValueError("Missing #CHROM header")
        if not self.markers:
            raise ValueError("No VCF data records")
        trace = float(cp.trace(self.c).item())
        if not np.isfinite(trace) or trace <= 0:
            raise ValueError("VanRaden denominator is zero or nonfinite")
        self.c *= (len(self.samples) - 1) / trace
        # BLAS floating-point summation order can differ between triangles.
        self.c = (self.c + self.c.T) * 0.5
        stats = self.stats.get()
        return self.samples, self.c.get(), {
            "markers": self.markers, "all_missing_markers": int(stats[0]),
            "missing_calls_nonempty_markers": int(stats[1]),
            "samples": len(self.samples), "denominator": trace / (len(self.samples)-1),
        }
