import struct
import zlib
import pytest

from aghmatrix_fast.bgzf import EOF_MEMBER


def bgzf_member(data):
    # Construct an independent standard BGZF member (raw DEFLATE + gzip trailer).
    compressor = zlib.compressobj(level=6, wbits=-15)
    payload = compressor.compress(data) + compressor.flush()
    size = 18 + len(payload) + 8
    assert 0 < len(data) <= 65536 and size <= 65536
    header = (b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff"
              + struct.pack("<H", 6) + b"BC" + struct.pack("<HH", 2, size-1))
    return header + payload + struct.pack("<II", zlib.crc32(data), len(data))


def write_bgzf(path, payload, chunk_size=128, eof=True):
    with path.open("wb") as f:
        for offset in range(0, len(payload), chunk_size):
            f.write(bgzf_member(payload[offset:offset+chunk_size]))
        if eof:
            f.write(EOF_MEMBER)
    return path


@pytest.fixture
def make_vcf(tmp_path):
    def create(records, chunk_size=61, newline=True):
        header = ("##fileformat=VCFv4.3\n"
                  "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
                  "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS3\tS1\tS2\tS4\n")
        text = header + "\n".join(records) + ("\n" if newline else "")
        return write_bgzf(tmp_path / "fixture.vcf.gz", text.encode(), chunk_size)
    return create
