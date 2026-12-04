"""Two application threads, three pinned slots and an ordered CUDA pipeline."""
from collections import deque
from dataclasses import dataclass
from queue import Queue, Empty
from threading import Event, Thread
from time import perf_counter

import numpy as np

from .bgzf import BGZFReader, BLOCK_BYTES
from .decompress import GpuDecompressor
from .vanraden import GpuVanRaden

SLOTS = 3


@dataclass
class Slot:
    owner: object
    host: np.ndarray
    device: object
    copied: object


def compute(path, device=0, batch_blocks=2048):
    """Return sample names, the FP64 relationship matrix and performance counters."""
    if not 1 <= batch_blocks <= 8192:
        raise ValueError("--batch-blocks must be between 1 and 8192")
    try:
        import cupy as cp
        from nvidia import nvcomp
    except ImportError as exc:
        raise RuntimeError("Install the CUDA dependencies with pip install '.[gpu]'") from exc
    if device < 0 or device >= cp.cuda.runtime.getDeviceCount():
        raise ValueError("Requested CUDA device is unavailable")
    started = perf_counter()
    with cp.cuda.Device(device):
        capacity = batch_blocks * BLOCK_BYTES
        copy_stream = cp.cuda.Stream(non_blocking=True)
        compute_stream = cp.cuda.Stream(non_blocking=True)
        free, ready = Queue(), Queue()
        stop = Event()
        slots = []
        for _ in range(SLOTS):
            owner = cp.cuda.alloc_pinned_memory(capacity)
            host = np.frombuffer(owner, dtype=np.uint8, count=capacity)
            slot = Slot(owner, host, cp.empty(capacity, dtype=cp.uint8), cp.cuda.Event())
            slots.append(slot)
            free.put(slot)
        timings = {"cpu_read_seconds": 0.0, "queue_wait_seconds": 0.0,
                   "gpu_upload_ms": 0.0, "gpu_decompress_ms": 0.0,
                   "gpu_vanraden_ms": 0.0, "compressed_bytes": 0,
                   "uncompressed_bytes": 0, "batches": 0}

        def reader():
            try:
                with open(path, "rb", buffering=8 * 1024**2) as stream:
                    source = BGZFReader(stream, batch_blocks)
                    while not stop.is_set():
                        try:
                            slot = free.get(timeout=0.1)
                        except Empty:
                            continue
                        t = perf_counter()
                        batch = source.fill(slot.host)
                        timings["cpu_read_seconds"] += perf_counter() - t
                        if batch is None:
                            free.put(slot)
                            break
                        ready.put((slot, batch))
                    ready.put(None)
            except BaseException as exc:
                ready.put(exc)

        with compute_stream:
            dec = GpuDecompressor(cp, nvcomp, batch_blocks, compute_stream, device)
            engine = GpuVanRaden(cp)
        worker = Thread(target=reader, name="bgzf-reader", daemon=True)
        worker.start()
        pending = deque()
        done = False

        def schedule(item):
            nonlocal done
            if item is None:
                done = True
                return
            if isinstance(item, BaseException):
                raise item
            slot, batch = item
            begin = cp.cuda.Event()
            begin.record(copy_stream)
            cp.cuda.runtime.memcpyAsync(slot.device.data.ptr, slot.host.ctypes.data,
                                       batch.used, cp.cuda.runtime.memcpyHostToDevice,
                                       copy_stream.ptr)
            slot.copied.record(copy_stream)
            pending.append((slot, batch, begin))

        try:
            while not done or pending:
                if not pending:
                    t = perf_counter()
                    schedule(ready.get())
                    timings["queue_wait_seconds"] += perf_counter() - t
                # Queue available future transfers before computing the oldest batch.
                while not done and len(pending) < SLOTS:
                    try:
                        schedule(ready.get_nowait())
                    except Empty:
                        break
                if not pending:
                    continue
                slot, batch, upload_begin = pending.popleft()
                compute_stream.wait_event(slot.copied)
                with compute_stream:
                    a, b, c = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()
                    a.record(compute_stream)
                    text = dec.decode(slot.device[:batch.used], batch)
                    b.record(compute_stream)
                    engine.feed(text)
                    c.record(compute_stream)
                # One ordered accumulator; no races. Slot can only be reused after
                # both copy and compute have finished. nvCOMP RAW metadata and
                # CuPy delimiter/error scans introduce synchronization points.
                c.synchronize()
                timings["gpu_upload_ms"] += cp.cuda.get_elapsed_time(upload_begin, slot.copied)
                timings["gpu_decompress_ms"] += cp.cuda.get_elapsed_time(a, b)
                timings["gpu_vanraden_ms"] += cp.cuda.get_elapsed_time(b, c)
                timings["compressed_bytes"] += sum(batch.compressed_sizes)
                timings["uncompressed_bytes"] += sum(batch.uncompressed_sizes)
                timings["batches"] += 1
                free.put(slot)
            with compute_stream:
                names, matrix, stats = engine.finish()
            compute_stream.synchronize()
        finally:
            stop.set()
            worker.join()
            copy_stream.synchronize()
            compute_stream.synchronize()
        timings.update(stats)
        timings["elapsed_seconds"] = perf_counter() - started
        timings["batch_blocks"] = batch_blocks
        timings["application_cpu_threads"] = 2
        timings["gpu_device"] = device
        return names, matrix, timings
