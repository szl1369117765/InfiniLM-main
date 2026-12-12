"""Carry forward complete publication rounds from the same recorded protocol."""

import json
from itertools import product


def reuse_valid_rounds(previous, output, manifest):
    if json.loads((previous / "sampling.json").read_text()) != manifest:
        raise ValueError(f"Sampling configuration differs in {previous}")
    if (previous / "measure.py").read_bytes() != (output / "measure.py").read_bytes():
        raise ValueError(f"Measuring code differs in {previous}")
    (output / "resume-origin.txt").write_text(f"{previous}\n")
    groups = set(product(("eager", "graph"),
                         ("saturated", "communication", "long_kernel"),
                         (4096, 524288)))
    raw = set(range(manifest["warmup"], manifest["warmup"] + manifest["samples"]))
    labels = {f"{trial}|{chunk}" for trial, chunk in product(raw, range(4))}
    expected = {(mode, load, size, label) for mode, load, size in groups for label in labels}
    for i in range(1, 6):
        round_file = previous / f"round-{i}.json"
        if not round_file.is_file():
            continue
        rows = json.loads(round_file.read_text())
        actual = {(row["mode"], row["load"], row["elements"], row["sample"]) for row in rows}
        if len(rows) != len(expected) or actual != expected:
            continue
        traces = [previous / f"{i}-{mode}-{load}-{size}-trace.json" for mode, load, size in groups]
        if not all(trace.is_file() for trace in traces):
            continue
        for original in (round_file, *traces, previous / f"round-{i}.log"):
            (output / original.name).symlink_to(original)
        (output / f"reused-round-{i}").touch()
