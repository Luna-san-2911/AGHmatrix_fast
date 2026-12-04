"""BGZF member framing only. No genotype decoding or decompression on the CPU."""
from dataclasses import dataclass
import struct
from typing import BinaryIO

BLOCK_BYTES = 65536
ALIGNMENT = 16
EOF_MEMBER = bytes.fromhex(
    "1f8b08040000000000ff0600424302001b0003000000000000000000"
)


@dataclass(frozen=True)
class Batch:
    offsets: tuple[int, ...]
    compressed_sizes: tuple[int, ...]
    uncompressed_sizes: tuple[int, ...]
    used: int

    @property
    def count(self):
        return len(self.offsets)


def read_exact(stream: BinaryIO, n: int) -> bytes:
    value = stream.read(n)
    if len(value) != n:
        raise ValueError("Truncated BGZF member")
    return value


def read_into(stream: BinaryIO, target: memoryview) -> None:
    while target:
        size = stream.readinto(target)
        if not size:
            raise ValueError("Truncated BGZF payload")
        target = target[size:]


class BGZFReader:
    """Sequential buffered reader; packs whole gzip members at aligned offsets."""

    def __init__(self, stream: BinaryIO, batch_blocks: int):
        if batch_blocks < 1:
            raise ValueError("batch_blocks must be positive")
        self.stream = stream
        self.batch_blocks = batch_blocks
        self.finished = False

    def fill(self, buffer) -> Batch | None:
        if self.finished:
            return None
        view = memoryview(buffer).cast("B")
        if len(view) < self.batch_blocks * BLOCK_BYTES:
            raise ValueError("BGZF host buffer is too small")
        offsets, compressed, uncompressed = [], [], []
        used = 0
        while len(offsets) < self.batch_blocks:
            head = self.stream.read(12)
            if not head:
                raise ValueError("Missing BGZF EOF marker; input may be truncated")
            if len(head) != 12 or head[:4] != b"\x1f\x8b\x08\x04":
                raise ValueError("Expected BGZF (not ordinary gzip or plain VCF)")
            xlen = struct.unpack_from("<H", head, 10)[0]
            if xlen < 6 or xlen > BLOCK_BYTES - 20:
                raise ValueError("Invalid BGZF extra field length")
            extra = read_exact(self.stream, xlen)
            pos, size = 0, None
            while pos < xlen:
                if pos + 4 > xlen:
                    raise ValueError("Malformed BGZF extra subfield")
                tag = extra[pos:pos + 2]
                length = struct.unpack_from("<H", extra, pos + 2)[0]
                pos += 4
                if pos + length > xlen:
                    raise ValueError("Malformed BGZF extra subfield length")
                if tag == b"BC":
                    if length != 2 or size is not None:
                        raise ValueError("Invalid or duplicate BGZF BC subfield")
                    size = struct.unpack_from("<H", extra, pos)[0] + 1
                pos += length
            header_size = 12 + xlen
            if size is None or not header_size + 10 <= size <= BLOCK_BYTES:
                raise ValueError("Invalid BGZF BSIZE")
            start = (used + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
            view[used:start] = b"\0" * (start - used)
            view[start:start + 12] = head
            view[start + 12:start + header_size] = extra
            read_into(self.stream, view[start + header_size:start + size])
            raw_size = struct.unpack_from("<I", view, start + size - 4)[0]
            if raw_size > BLOCK_BYTES:
                raise ValueError("Invalid BGZF ISIZE")
            if size == len(EOF_MEMBER) and bytes(view[start:start + size]) == EOF_MEMBER:
                if self.stream.read(1):
                    raise ValueError("Unexpected data after BGZF EOF marker")
                self.finished = True
                break
            if raw_size == 0:
                raise ValueError("Unsupported noncanonical empty BGZF member")
            offsets.append(start)
            compressed.append(size)
            uncompressed.append(raw_size)
            used = start + size
        if not offsets:
            return None
        return Batch(tuple(offsets), tuple(compressed), tuple(uncompressed), used)
