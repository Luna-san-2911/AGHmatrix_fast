import gzip
import io
import struct
import numpy as np
import pytest

from aghmatrix_fast.bgzf import BGZFReader, BLOCK_BYTES, EOF_MEMBER
from conftest import bgzf_member


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_exact_members_and_alignment(batch_size):
    payloads = [b"a" * 65536, b"second\nline", b"last", bytes(range(256))]
    compressed = b"".join(map(bgzf_member, payloads)) + EOF_MEMBER
    reader = BGZFReader(io.BytesIO(compressed), batch_size)
    host = np.empty(batch_size * BLOCK_BYTES, dtype=np.uint8)
    recovered = []
    while (batch := reader.fill(host)) is not None:
        assert batch.used <= host.size
        for off, size, raw_size in zip(batch.offsets, batch.compressed_sizes,
                                        batch.uncompressed_sizes):
            assert off % 16 == 0
            value = gzip.decompress(host[off:off+size].tobytes())
            assert len(value) == raw_size
            recovered.append(value)
    assert recovered == payloads
    assert reader.finished


@pytest.mark.parametrize("data", [
    b"plain text",
    gzip.compress(b"ordinary gzip"),
    bgzf_member(b"partial")[:-2],
    bgzf_member(b"no eof"),
    bgzf_member(b"extra") + EOF_MEMBER + b"x",
])
def test_invalid_input(data):
    reader = BGZFReader(io.BytesIO(data), 2)
    with pytest.raises(ValueError):
        while reader.fill(bytearray(2 * BLOCK_BYTES)) is not None:
            pass


def test_invalid_isize():
    raw = bytearray(bgzf_member(b"data") + EOF_MEMBER)
    size = struct.unpack_from("<H", raw, 16)[0] + 1
    struct.pack_into("<I", raw, size - 4, 65537)
    with pytest.raises(ValueError, match="ISIZE"):
        BGZFReader(io.BytesIO(raw), 2).fill(bytearray(2 * BLOCK_BYTES))


def test_eof_only():
    reader = BGZFReader(io.BytesIO(EOF_MEMBER), 1)
    assert reader.fill(bytearray(BLOCK_BYTES)) is None
