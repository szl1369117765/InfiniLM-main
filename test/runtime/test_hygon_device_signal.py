"""DTK same-device notification lifecycle. Uses a real producer and consumer."""
import pytest


def test_hygon_wait_only_device_signal():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
        pytest.skip("requires a Hygon HIP device")
    from infinilm._core.notification import stream_notification
    import threading

    p, q = torch.cuda.Stream(), torch.cuda.Stream()
    target = "hygon:" + str(torch.cuda.current_device())

    def make(a=p, b=q, **opts):
        return stream_notification(target, a.cuda_stream, b.cuda_stream, 2, a, b, **opts)

    with make() as normal:
        assert not normal.enable_device_signal()
    with make(fixed_context=True, reuse_event=False) as ephemeral:
        assert not ephemeral.enable_device_signal()

    x = torch.empty(65536, device="cuda")
    dst = torch.empty_like(x)
    torch.cuda.synchronize()
    with make(fixed_context=True) as signal:
        if not signal.enable_device_signal():
            pytest.skip("InfiniLM built without DTK stream signal support")
        with pytest.raises(RuntimeError):
            signal.enable_device_signal()
        emit = signal.bind_submit(wait_only=True)
        errors = []

        def wrong_thread():
            try:
                emit()
            except RuntimeError as exc:
                errors.append(str(exc))

        t = threading.Thread(target=wrong_thread)
        t.start()
        t.join()
        assert len(errors) == 1
        for i in range(128):
            with torch.cuda.stream(p):
                x.fill_(i)
            emit()
            if i == 0:
                with pytest.raises(RuntimeError):
                    emit()
            with torch.cuda.stream(q):
                torch.add(x, 1, out=dst)
            signal.complete()
            assert (dst == i + 1).all().item()
        # Closing the binding itself must drain any dependency still in flight.
        emit()
    with pytest.raises(RuntimeError):
        emit()
