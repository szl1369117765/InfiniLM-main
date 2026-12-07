#!/usr/bin/env python3
"""Extract qualified Hygon operator and runtime evidence for profiling indicator 11."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from link_hygon_trace import DeviceTrace, arg_address, load_capture, ns, require


NATIVE_OPS = {
    "hygon_flash_mla", "hygon_moe_route", "hygon_nsa", "hygon_nsa_index",
    "hygon_mamba_update", "hygon_low_precision_dispatch", "hygon_quantize",
    "hygon_dequantize", "hygon_cache_write", "hygon_relu",
}
RUNTIME_APIS = {
    "hygon_event_record": "hipEventRecord",
    "hygon_event_query": "hipEventQuery",
    "hygon_event_synchronize": "hipEventSynchronize",
    "hygon_stream_wait_event": "hipStreamWaitEvent",
}


def read_native(path, trace_path):
    header, records = load_capture(path)
    require(not header["dropped"], "native trace overflow")
    trace = DeviceTrace([trace_path], header["pid"])
    results = []
    for record in records:
        marker_id = record["marker_id"]
        candidates = trace.markers.get(marker_id, [])
        require(len(candidates) == 1, f"missing or nonunique span {marker_id}")
        marker = candidates[0]
        fields = marker["args"]
        require(fields["tid"] == record["tid"], f"span {marker_id} has the wrong thread")
        first, last = fields["BeginIndex"], fields["EndIndex"]
        calls = [api for api in trace.apis[record["tid"]] if first <= api["args"]["index"] <= last]
        kind = record["type"]
        host_ns = record["end_ns"] - record["begin_ns"]
        row = {"id": marker_id, "type": kind, "variant": record["variant"],
               "count": record["count"], "stream": record["stream"], "object": record["object"],
               "submit_begin_ns": ns(marker, "BeginNs"), "host_range_ns": host_ns,
               "status": record["status"]}
        if kind in NATIVE_OPS:
            require(record["status"] == 0, f"{kind} status {record['status']}")
            launches = [api for api in calls if "LaunchKernel" in api["name"]]
            kernels = [device for api in launches for device in trace.device[api["args"]["index"]]
                       if device["cat"] == "HIPOPS"]
            require(bool(kernels), f"{kind} lacks matching device activities")
            row.update({
                "launch_calls": len(launches),
                "launch_api_ns": [ns(api, "EndNs") - ns(api, "BeginNs") for api in launches],
                "device_begin_ns": min(ns(device, "BeginNs") for device in kernels),
                "device_end_ns": max(ns(device, "EndNs") for device in kernels),
                "active_kernel_ns": sum(ns(device, "EndNs") - ns(device, "BeginNs") for device in kernels),
                "kernels": [device["name"] for device in kernels],
            })
        elif kind in RUNTIME_APIS:
            require(record["status"] == 0 or (kind == "hygon_event_query" and record["variant"] == 1),
                    f"{kind} status {record['status']}")
            calls = [api for api in calls if api["name"] == RUNTIME_APIS[kind]
                     and arg_address(api, "event") == record["object"]]
            require(len(calls) == 1, f"{kind} lacks the expected API and event handle")
            if kind in ("hygon_event_record", "hygon_stream_wait_event"):
                require(arg_address(calls[0], "stream") == record["stream"], f"{kind} stream mismatch")
            row["api_begin_ns"] = ns(calls[0], "BeginNs")
            row["api_end_ns"] = ns(calls[0], "EndNs")
        else:
            raise ValueError(f"unexpected trace type {kind}")
        results.append(row)
    return sorted(results, key=lambda row: row["submit_begin_ns"])


def paired_runtime(rows):
    """Qualify the probe's same-process, explicitly marked dependency chain."""
    relus = [row for row in rows if row["type"] == "hygon_relu"]
    waits = [row for row in rows if row["type"] == "hygon_stream_wait_event"]
    require(len(relus) == 2 and len(waits) == 1, "expected one producer and one dependent ReLU")
    producer, consumer = relus
    wait = waits[0]
    require(producer["stream"] != consumer["stream"] == wait["stream"], "expected separate streams")
    submit = [row for row in rows if row["type"] == "hygon_event_record"
              and row["object"] == wait["object"] and row["stream"] == producer["stream"]]
    complete = [row for row in rows if row["type"] == "hygon_event_record"
                and row["stream"] == consumer["stream"]]
    observations = [row for row in rows if row["type"] == "hygon_event_synchronize"
                    and row["object"] == complete[0]["object"]] if len(complete) == 1 else []
    require(len(submit) == len(complete) == len(observations) == 1, "could not pair event lifetimes")
    require(submit[0]["api_begin_ns"] <= wait["api_begin_ns"], "wait preceded its event record")
    require(producer["device_end_ns"] <= consumer["device_begin_ns"], "stream dependency violated")
    require(consumer["device_end_ns"] <= observations[0]["api_end_ns"], "completion preceded device work")
    return {
        "runtime_wait_api_ns": wait["api_end_ns"] - wait["api_begin_ns"],
        "dependency_gap_ns": consumer["device_begin_ns"] - producer["device_end_ns"],
        "async_submit_to_observed_ns": observations[0]["api_end_ns"] - consumer["submit_begin_ns"],
        "device_end_to_observed_ns": observations[0]["api_end_ns"] - consumer["device_end_ns"],
        "producer_marker": producer["id"], "consumer_marker": consumer["id"], "wait_marker": wait["id"],
    }


def read_shapes(capture, raw):
    header, records = load_capture(capture)
    require(not header["dropped"], "shape capture lost profiling data")
    trace = DeviceTrace([raw], header["pid"])
    def mark(row):
        matches = trace.markers[row["marker_id"]]
        require(len(matches) == 1 and matches[0]["args"]["tid"] == row["tid"],
                "missing or invalid shape marker")
        return matches[0]
    result = []
    for shape in (row for row in records if row["type"] == "hygon_dynamic_shape"):
        require(shape["status"] == 0, "shape case did not finish")
        outer = mark(shape)
        begin, end = ns(outer, "BeginNs"), ns(outer, "EndNs")
        operation = "hygon_graph_instantiate" if shape["variant"] == 5 else "hygon_graph_launch"
        matching = []
        for row in records:
            if row["type"] != operation or row["tid"] != shape["tid"]:
                continue
            marker = mark(row)
            if begin <= ns(marker, "BeginNs") and ns(marker, "EndNs") <= end:
                matching.append(row)
        require(len(matching) == 1, "could not locate one Hygon Graph operation under the shape")
        inner = matching[0]
        if shape["variant"] == 5:
            marker = mark(inner)["args"]
            apis = [row for row in trace.apis[inner["tid"]]
                    if marker["BeginIndex"] <= row["args"]["index"] <= marker["EndIndex"]
                    and row["name"].startswith("hipGraphInstantiate")]
            require(len(apis) == 1, "missing Hygon graph instantiation API")
            result.append({"shape": shape["count"], "mode": "cold_build",
                           "host_ns": end - begin, "instantiate_api_ns": ns(apis[0], "EndNs") - ns(apis[0], "BeginNs")})
        else:
            require(shape["variant"] == 1, "unsupported shape mode")
            _, _, kernels = trace.associate(inner)
            result.append({"shape": shape["count"], "mode": "replay",
                           "host_ns": end - begin, "device_span_ns": max(ns(x, "EndNs") for x in kernels)
                           - min(ns(x, "BeginNs") for x in kernels)})
    require(Counter((row["shape"], row["mode"]) for row in result) ==
            {(16, "cold_build"): 1, (32, "cold_build"): 1, (16, "replay"): 2, (32, "replay"): 2},
            "missing cold or steady dynamic-shape case")
    return {"shapes": result}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("device_trace", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--shape-case", action="store_true")
    args = cli.parse_args()
    try:
        if args.shape_case:
            report = read_shapes(args.capture, args.device_trace)
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return
        rows = read_native(args.capture, args.device_trace)
        types = Counter(row["type"] for row in rows)
        variants = defaultdict(Counter)
        for row in rows:
            variants[row["type"]][row["variant"]] += 1
        evidence = {
            "observation_points": dict(types),
            "variants": {name: dict(counts) for name, counts in variants.items()},
            "observed_launches": sum(row.get("launch_calls", 0) for row in rows),
            "runtime_dependency": paired_runtime(rows),
            "video_nsa_selection": any("Selector" in kernel for row in rows
                                        if row["type"] == "hygon_nsa" for kernel in row["kernels"]),
            "rows": rows,
        }
        require(evidence["video_nsa_selection"], "VideoNSA trace lacks sparse selection kernel")
        args.report.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    except (KeyError, ValueError) as error:
        cli.exit(1, f"incomplete Hygon profiling: {error}\n")


if __name__ == "__main__":
    main()
