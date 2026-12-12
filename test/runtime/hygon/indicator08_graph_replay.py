"""Prepare independent Indicator 8 request workers for concurrent GPU pressure.

The foreground InfiniLM engine and the background PyTorch worker submit graph
operations from different threads. Protect the host calls with one lock while
leaving device work on independent streams. Each round uses a fresh process.
"""

from textwrap import indent


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected Indicator 8 worker source near {old!r}")
    return source.replace(old, new, 1)


def _prepare_model(source):
    source = _replace(
        source,
        "from pathlib import Path\nreference=json.loads",
        "from sustained_pressure1203 import GRAPH_SUBMIT_LOCK\n"
        "from pathlib import Path\nreference=json.loads",
    )
    return _replace(
        source,
        "    did_work=engine.engine.step();stamp=time.perf_counter_ns()",
        """    with GRAPH_SUBMIT_LOCK if a.mode=='graph' and pressure else nullcontext():
     did_work=engine.engine.step()
    stamp=time.perf_counter_ns()""",
    )


def _prepare_pressure(source):
    source = _replace(
        source, "import torch\n",
        "import torch\n\nGRAPH_SUBMIT_LOCK = threading.Lock()\n",
    )
    start = source.index("                    state = states[index]\n")
    end = source.index("                if len(ready)", start)
    return (
        source[:start]
        + "                    with GRAPH_SUBMIT_LOCK:\n"
        + indent(source[start:end], "    ")
        + source[end:]
    )


def prepare_workers(directory):
    """Update the fresh worker copies, leaving the frozen fixtures intact."""
    model = directory / "model.py"
    pressure = directory / "sustained_pressure1203.py"
    models = {
        model: _prepare_model(model.read_text(encoding="utf-8")),
        pressure: _prepare_pressure(pressure.read_text(encoding="utf-8")),
    }
    for path, source in models.items():
        compile(source, str(path), "exec")
    for path, source in models.items():
        path.write_text(source, encoding="utf-8")
