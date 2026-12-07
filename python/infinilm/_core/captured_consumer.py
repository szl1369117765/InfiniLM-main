"""Owner-thread submission of a captured, fixed-storage consumer."""
from threading import get_ident


class CapturedConsumer:
    """Capture a consumer once and replay after its stream dependency is queued.

    The callback must enqueue capture-safe work on stream. All input and output
    storage referenced by it must be retained in owners and stay at fixed
    addresses. The caller establishes the producer-to-consumer dependency before
    submit(), then completes this consumer before modifying captured storage.
    As with fixed-context notifications, submit() requires stream and its device
    to be selected as the current PyTorch stream by the caller.
    """

    def __init__(self, stream, enqueue, owners, *, target):
        import torch
        from .device import device
        from .lib import _infinicore

        if not callable(enqueue) or not owners:
            raise ValueError("capture requires a callback and explicit storage owners")
        self._thread = get_ident()
        self._stream = stream
        self._owners = tuple(owners)
        self._enqueue = enqueue
        self._state = "capturing"
        self._graph = torch.cuda.CUDAGraph()
        try:
            stream.synchronize()
            with torch.cuda.graph(self._graph, stream=stream):
                enqueue()
            self._launch = _infinicore._bind_consumer_graph(
                device(target)._underlying, self._graph.raw_cuda_graph_exec(),
                stream.cuda_stream, self._graph, stream, self._owners)
            self._state = "ready"
        except BaseException:
            self._state = "failed"
            self.close()
            raise

    def _check_thread(self):
        if get_ident() != self._thread:
            raise RuntimeError("captured consumer requires its recording thread")

    def submit(self):
        self._check_thread()
        if self._state != "ready":
            raise RuntimeError("complete the captured consumer before reuse")
        self._state = "in_flight"
        try:
            self._launch()
        except BaseException:
            self._state = "failed"
            raise

    def complete(self):
        self._check_thread()
        if self._state == "ready":
            return
        if self._state != "in_flight":
            raise RuntimeError("captured consumer is failed or closed")
        try:
            self._stream.synchronize()
        except BaseException:
            self._state = "failed"
            raise
        self._state = "ready"

    def close(self):
        self._check_thread()
        if self._state == "closed":
            return
        # Retain graph, stream and storage on a failed drain.
        self._stream.synchronize()
        self._launch = None
        self._graph.reset()
        self._state = "closed"
        self._enqueue = None
        self._owners = ()
        self._stream = None

    def __enter__(self):
        self._check_thread()
        if self._state != "ready":
            raise RuntimeError("captured consumer is unavailable")
        return self

    def __exit__(self, *_):
        self.close()


class CapturedHandoff(CapturedConsumer):
    """Capture producer-to-consumer dependencies and consumption as one graph.

    Communication remains outside this graph and must be queued on producer
    before submit(). Native graph dependency edges replay the recorded event
    handoff and join. Complete drains producer through the joined consumer work.
    """

    def __init__(self, producer, consumer, consume, owners, *, target):
        import torch

        if producer.cuda_stream == consumer.cuda_stream:
            raise ValueError("handoff requires two different streams")
        handoff = torch.cuda.Event(enable_timing=False)
        joined = torch.cuda.Event(enable_timing=False)

        def enqueue():
            handoff.record(producer)
            with torch.cuda.stream(consumer):
                consumer.wait_event(handoff)
                consume()
                joined.record(consumer)
            producer.wait_event(joined)

        super().__init__(producer, enqueue,
                         (*owners, producer, consumer, handoff, joined, consume),
                         target=target)
