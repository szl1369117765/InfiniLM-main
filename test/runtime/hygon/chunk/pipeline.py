"""Exercise the production chunk coordinator with real H2D and dependent compute."""

import ctypes

import torch
from infinilm._core.graph_chunked_transfer import GraphCompletionMailbox


class HygonGraphPipeline:
    """Join producer and compute streams in one captured communication pipeline."""

    def __init__(self, producer, consumer, output, chunks, sizes=None):
        self.producer = producer
        self.consumer = consumer
        self.output = output
        self.mailbox = torch.zeros(chunks, dtype=torch.int32, pin_memory=True)
        self.graph = torch.cuda.CUDAGraph()
        self.capture = None
        self.edges = [torch.cuda.Event() for _ in range(chunks)]
        for edge in self.edges:
            edge.record(producer)
        producer.synchronize()
        # The reusable capture writes the last element of each computed chunk.
        areas = output.split(sizes) if sizes is not None else output.chunk(chunks)
        self.computed_tail = [chunk[-1:].view(torch.int32) for chunk in areas]
        self.slots = [self.mailbox[i:i+1] for i in range(chunks)]
        signals = [ctypes.c_int32.from_address(slot.data_ptr()) for slot in self.slots]
        self.observers = [
            GraphCompletionMailbox(lambda signal=signal: signal.value,
                                   lambda signal=signal: setattr(signal, "value", 0))
            for signal in signals
        ]

    def begin(self, count):
        assert count == len(self.edges)
        self.capture = torch.cuda.graph(self.graph, stream=self.producer)
        self.capture.__enter__()

    def handoff(self, index):
        self.edges[index].record(self.producer)
        self.consumer.wait_event(self.edges[index])

    def record_completion(self, index):
        with torch.cuda.stream(self.consumer):
            self.slots[index].copy_(self.computed_tail[index], non_blocking=True)

    def end(self):
        self.producer.wait_stream(self.consumer)
        self.capture.__exit__(None, None, None)
        self.capture = None

    def abort(self):
        capture = self.capture
        self.capture = None
        if capture is not None:
            capture.__exit__(None, None, None)

    def reset_completion(self):
        for observer, value in zip(self.observers, self.generation, strict=True):
            observer.prepare(value)

    def launch(self):
        # Replay launches on the *current* stream, independent of capture.
        # complete() and close() drain the producer, including the final
        # consumer-to-producer edge that publishes the four mailboxes.
        with torch.cuda.stream(self.producer):
            self.graph.replay()

    def ready(self, index):
        return bool(self.timestamp(index))

    def timestamp(self, index):
        return self.observers[index].completion_timestamp_ns

    def complete(self):
        self.producer.synchronize()
        missing = [i for i, observer in enumerate(self.observers)
                   if not observer.completion_timestamp_ns]
        if missing:
            raise RuntimeError(f"Graph completion not observed for chunks {missing}")

    def close(self):
        self.producer.synchronize()
        self.graph.reset()
