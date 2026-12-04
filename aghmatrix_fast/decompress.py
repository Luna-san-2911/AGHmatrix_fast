"""Thin adapter around NVIDIA nvCOMP 6's RAW batched Gzip API."""
from importlib.resources import files

import numpy as np

from .bgzf import BLOCK_BYTES


class GpuDecompressor:
    def __init__(self, cp, nvcomp, batch_blocks, stream, device):
        self.cp, self.nvcomp, self.stream = cp, nvcomp, stream
        self.codec = nvcomp.Codec(algorithm="Gzip",
                                  bitstream_kind=nvcomp.BitstreamKind.RAW,
                                  device_id=device, cuda_stream=stream.ptr)
        alignment = self.codec.get_required_decompression_alignment()
        if 16 % alignment:
            raise RuntimeError("nvCOMP requires unsupported input alignment")
        self.raw = cp.empty(batch_blocks * BLOCK_BYTES, dtype=cp.uint8)
        source = files("aghmatrix_fast").joinpath("kernels", "parse_vcf.cu").read_text()
        self.compact = cp.RawKernel(source, "compact_members")

    def decode(self, packed, batch):
        """Return contiguous decompressed bytes on-device. Never decode on CPU."""
        cp, nvcomp, stream = self.cp, self.nvcomp, self.stream
        offsets = [i * BLOCK_BYTES for i in range(batch.count)]
        src = nvcomp.as_arrays(packed, list(batch.offsets),
                               list(batch.compressed_sizes), cuda_stream=stream.ptr)
        out = nvcomp.as_arrays(self.raw, offsets, [BLOCK_BYTES] * batch.count,
                               cuda_stream=stream.ptr)
        result = self.codec.decode(src, out=out)
        # nvCOMP currently synchronizes for RAW metadata / output sizes.
        # Check the actual member lengths before compaction; no VCF data is copied.
        if tuple(result.buffer_sizes) != batch.uncompressed_sizes:
            raise ValueError("nvCOMP output lengths disagree with BGZF ISIZE")
        sizes = np.asarray(batch.uncompressed_sizes, dtype=np.int32)
        starts = np.zeros(batch.count, dtype=np.int64)
        if batch.count > 1:
            np.cumsum(sizes[:-1], dtype=np.int64, out=starts[1:])
        text = cp.empty(int(sizes.sum(dtype=np.int64)), dtype=cp.uint8)
        self.compact((batch.count,), (256,),
                     (self.raw, cp.asarray(starts), cp.asarray(sizes), text))
        return text
