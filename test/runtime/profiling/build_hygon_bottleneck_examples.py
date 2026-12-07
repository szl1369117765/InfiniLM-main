#!/usr/bin/env python3
"""Build two annotated Hygon bottleneck examples from the qualified diagnostics."""

import argparse
import json
from pathlib import Path

from link_hygon_trace import DeviceTrace, load_capture, ns, require


def to_event(name, begin, end, layer, thread, marker_id):
    require(end >= begin, f"invalid interval {name}")
    return {"name": name, "ph": "X", "pid": layer, "tid": thread,
            "raw_begin": begin, "dur": (end - begin) / 1000,
            "args": {"marker_id": marker_id}}


def export(path, events):
    origin = min(row["raw_begin"] for row in events)
    for row in events:
        row["ts"] = (row.pop("raw_begin") - origin) / 1000
    path.write_text(json.dumps({"traceEvents": events}) + "\n")


def load_linked(capture, path):
    head, rows = load_capture(capture)
    tool = DeviceTrace([path], head["pid"])
    return tool, {row["marker_id"]: row for row in rows}


def graph_example(root, out):
    tool, rows = load_linked(root / "shape-qualified-markers.ndjson", root / "shape-qualified-trace.json")
    records = [row for row in rows.values() if row["type"] == "hygon_graph_launch"]
    intervals = []
    events = []
    for row in records:
        marker, apis, kernels = tool.associate(row)
        api = apis[0]
        start = ns(api, "BeginNs")
        end = ns(api, "EndNs")
        first = min(ns(x, "BeginNs") for x in kernels)
        last = max(ns(x, "EndNs") for x in kernels)
        tag = row["marker_id"]
        events.append(to_event(api["name"], start, end, 1, row["tid"], tag))
        if end < first:
            events.append(to_event("API return to first kernel", end, first, 2, row["tid"], tag))
        for activity in kernels:
            events.append(to_event(activity["name"], ns(activity, "BeginNs"), ns(activity, "EndNs"),
                                   10 + activity["args"]["devId"], activity["args"]["queueId"], tag))
        intervals.append({"marker": tag, "host_api_ns": end-start,
                          "api_return_to_device_ns": first-end, "device_span_ns": last-first})
    require(len(intervals) == 4, "four checked graph replays are required")
    export(out / "graph-submit-device.json", events)
    return intervals


def communication_example(root, out):
    tool, rows = load_linked(root / "comm-markers.ndjson", root / "comm-trace.json")
    evidence = json.loads((root / "comm-evidence.json").read_text())
    events = []
    for edge in evidence["cross_stream_dependencies"]:
        rank = edge["rank"]
        p_id, w_id, c_id = (edge[key] for key in ("producer_marker", "wait_marker", "consumer_marker"))
        for identifier in (p_id, w_id, c_id):
            _, apis, kernels = tool.associate(rows[identifier])
            for call in apis:
                events.append(to_event(call["name"], ns(call, "BeginNs"), ns(call, "EndNs"),
                                       1, rows[identifier]["tid"], identifier))
            for activity in kernels:
                events.append(to_event(activity["name"], ns(activity, "BeginNs"), ns(activity, "EndNs"),
                                       10 + rank, activity["args"]["queueId"], identifier))
        _, _, producers = tool.associate(rows[p_id])
        _, _, consumers = tool.associate(rows[c_id])
        last = max(ns(event, "EndNs") for event in producers)
        first = min(ns(event, "BeginNs") for event in consumers)
        events.append(to_event("Collective completion to consumer start", last, first, 20, rank, w_id))
    require(len(evidence["cross_stream_dependencies"]) == 2, "two rank dependencies are required")
    export(out / "rccl-wait-consumer.json", events)
    return evidence["cross_stream_dependencies"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage3", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"graph": graph_example(args.stage3, args.output),
              "communication": communication_example(args.stage3, args.output),
              "clock": "hipprof trace nanoseconds from the diagnostic acquisition",
              "scope": "Illustrative diagnostic runs; intentionally excluded from overhead scores"}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
