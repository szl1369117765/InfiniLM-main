"""CPU placement for the standalone Hygon chunk latency process only."""
import ctypes as C
import os
from pathlib import Path
import threading
import time


def configure_waits():
    # Call before loading HIP. Avoid a scheduler wakeup on each completion.
    # Explicit settings supplied by the operator always take precedence.
    os.environ.setdefault("HSA_ENABLE_INTERRUPT", "0")
    os.environ.setdefault("HSA_OVERRIDE_CPU_AFFINITY_DEBUG", "0")


def _cpu_list(text):
    cpus = set()
    for item in text.strip().split(","):
        lo, _, hi = item.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def _local_cpus(runtime, device):
    bus = C.create_string_buffer(32)
    if runtime.hipDeviceGetPCIBusId(bus, len(bus), device) != 0:
        return "", set()
    address = bus.value.decode("ascii").lower()
    path = Path("/sys/bus/pci/devices") / address / "local_cpulist"
    try:
        return address, _cpu_list(path.read_text())
    except (OSError, ValueError):
        return address, set()


def _cpu_ticks():
    # /proc/stat reports per-core cumulative counters, including IRQ/softirq.
    out = {}
    for row in Path("/proc/stat").read_text().splitlines():
        fields = row.split()
        if not fields or not fields[0].startswith("cpu") or not fields[0][3:].isdigit():
            continue
        v = [int(x) for x in fields[1:9]]
        out[int(fields[0][3:])] = (sum(v) - v[3] - v[4], v[5] + v[6])
    return out


def _siblings(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    try:
        return _cpu_list(path.read_text())
    except (OSError, ValueError):
        return {cpu}


def _select_cores(allowed, local):
    # Decide once before either arm warms up. Keep the polling and HIP
    # callback workers off the first housekeeping cores when possible.
    try:
        first = _cpu_ticks()
        time.sleep(0.35)
        last = _cpu_ticks()
    except OSError:
        first = last = {}
    def score(cpu):
        a, b = first.get(cpu, (0, 0)), last.get(cpu, (0, 0))
        # Include the historical IRQ count. A short idle interval on a
        # housekeeping CPU is a poor predictor of long polling latency.
        noisy = cpu in (0, 1) or b[1] > 2 * irq_floor
        return (cpu not in local, noisy, b[0]-a[0], b[1]-a[1], b[0], cpu)
    irq_floor = min((last[c][1] for c in (local & allowed or allowed) if c in last), default=0)
    cpus = sorted(allowed, key=score)
    submit = cpus[0]
    poll_core = _siblings(submit)
    worker = next((c for c in cpus if c not in poll_core), None)
    if worker is None and len(cpus) > 1:
        worker = cpus[1]
    reserved = poll_core | (_siblings(worker) if worker is not None else set())
    assistants = allowed - reserved or allowed - {submit, worker} or allowed - {submit} or {submit}
    return submit, worker, assistants


def _isolate_helpers(submit_tid, callback_tid, assistants):
    # HIP and PyTorch may have created helpers before identify(). Change
    # only threads in this process and respect any narrower affinity mask.
    changed = 0
    for task in Path("/proc/self/task").iterdir():
        tid = int(task.name)
        if tid in (submit_tid, callback_tid):
            continue
        try:
            current = os.sched_getaffinity(tid)
            subset = current & assistants
            if subset and subset != current:
                os.sched_setaffinity(tid, subset)
                changed += 1
        except ProcessLookupError:
            pass
    return changed


def place_workers(runtime, producer, allowed):
    """Identify the actual HIP callback worker before warmup, outside all timing."""
    bus, local = _local_cpus(runtime, producer.device.index)
    submit, worker, assistants = _select_cores(allowed, local)
    tids = []

    @C.CFUNCTYPE(None, C.c_void_p)
    def identify(_):
        tids.append(threading.get_native_id())

    rc = runtime.hipLaunchHostFunc(C.c_void_p(producer.cuda_stream), identify, None)
    if rc:
        raise RuntimeError(f"Cannot identify the HIP completion worker (rc={rc})")
    producer.synchronize()
    if len(tids) != 1:
        raise RuntimeError(f"Expected one HIP host callback, observed {len(tids)}")
    tid = tids[0]
    if worker is not None and tid != threading.get_native_id():
        os.sched_setaffinity(tid, {worker})
    else:
        worker = None
    moved = _isolate_helpers(threading.get_native_id(), tid, assistants)
    os.sched_setaffinity(0, assistants)
    info = dict(bus=bus, isolated_helpers=moved, submit_cpu=submit, callback_cpu=worker, callback_tid=tid,
                assistants=sorted(assistants), allowed=sorted(allowed),
                hsa_interrupt=os.environ.get("HSA_ENABLE_INTERRUPT"),
                hsa_affinity=os.environ.get("HSA_OVERRIDE_CPU_AFFINITY_DEBUG"))
    return submit, assistants, info
