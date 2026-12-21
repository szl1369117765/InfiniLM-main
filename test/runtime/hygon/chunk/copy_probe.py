"""H2D copy provenance for Hygon's separate activity trace window."""
import ctypes
from contextlib import contextmanager

import torch


class CopyProbe:
    """Match the source and destination as well as the issuing HIP stream."""

    def __init__(self, timer, stream, host, device):
        self.timer = timer
        self.stream = stream
        self.host = host
        self.device = device
        self.nbytes = None
        timer.beginCopy8.argtypes = [ctypes.c_void_p] * 3
        timer.beginCopy8.restype = None
        timer.endCopy8.argtypes = [ctypes.c_uint]
        timer.endCopy8.restype = ctypes.c_size_t

    @contextmanager
    def observe(self):
        self.timer.beginCopy8(self.stream.cuda_stream, self.host.data_ptr(), self.device.data_ptr())
        try:
            yield
        finally:
            self.nbytes = self.timer.endCopy8(1)
        if self.nbytes != self.host.nbytes or self.nbytes != self.device.nbytes:
            raise RuntimeError(f"HIP copy size mismatch or ambiguous submission: "
                               f"{self.nbytes} bytes, host={self.host.nbytes}, device={self.device.nbytes}")

    def capture_graph(self):
        # Capture the actual memcpy argument once. The executable graph is
        # immutable, keeps both allocations alive and is replayed as-is.
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.device.copy_(self.host, non_blocking=True)
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            with self.observe():
                self.device.copy_(self.host, non_blocking=True)
        return graph

    def clock_anchor(self, channel, ident, drain):
        """Bracket an actual HIP_OPS end stamp between submit and callback.

        The host roctracer_get_timestamp API need not share the offset
        of DMA activity records. Use a private, unscored H2D on this same
        producer stream, separate from all four chunks and the pressure.
        """
        import time

        stamps = list(channel.measure(0, 1))
        self.stream.synchronize()
        activities = []
        deadline = time.monotonic() + 3
        while not activities:
            if time.monotonic() >= deadline:
                raise RuntimeError("Missing clock calibration copy")
            activities.extend(row for row in drain() if row[3:5] == ident)
            if not activities:
                time.sleep(0.001)
        if len(activities) != 1 or self.nbytes != self.host.nbytes:
            raise RuntimeError("Ambiguous clock calibration copy")
        begin, end, _, queue, kind, _ = activities[0]
        submit, callback, visible = stamps
        if not (0 < begin < end and 0 < submit < callback < visible):
            raise RuntimeError("Invalid H2D clock calibration timestamps")
        # Keep the raw interval, without any host/device subtraction.
        return [submit, end, callback], [submit, callback, visible, begin, end,
                                         queue, kind, self.nbytes]
