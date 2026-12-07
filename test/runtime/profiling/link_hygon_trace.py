#!/usr/bin/env python3
"""Join InfiniRT diagnostic records with a DTK hipprof JSON export."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ns(event, field):
    return int(event["args"][field])


def arg_address(event, name):
    match = re.search(rf"\b{name}=(0x[0-9a-fA-F]+|0)\b", event["args"].get("args", ""))
    return int(match.group(1), 0) if match else None


def load_capture(path):
    with path.open(encoding="utf-8") as fp:
        rows = [json.loads(line) for line in fp if line.strip()]
    require(rows and rows[0].get("type") == "summary", "missing capture summary")
    header, records = rows[0], rows[1:]
    require(header.get("schema") == 2 and header.get("device_markers"), "capture lacks diagnostic markers")
    require(header["written"] == len(records), "capture record count does not match the summary")
    require(header["written"] > 0, "empty capture")
    return header, records


class DeviceTrace:
    def __init__(self, paths, pid):
        self.markers = defaultdict(list)
        self.apis = defaultdict(list)
        self.device = defaultdict(list)
        self.comm_device = []
        for path in paths:
            with path.open(encoding="utf-8") as fp:
                data = json.load(fp)
            rows = data["traceEvents"] if isinstance(data, dict) else data
            for row in rows:
                args = row.get("args", {})
                if row.get("ph") != "X" or args.get("pid") != pid:
                    continue
                kind = row.get("cat")
                if kind == "HIPTX":
                    match = re.fullmatch(r"infini\.prof\.(\d+)", row.get("name", ""))
                    if match:
                        self.markers[int(match.group(1))].append(row)
                elif kind in ("HIP", "RCCL") and "index" in args:
                    self.apis[args["tid"]].append(row)
                elif kind in ("HIPOPS", "HIPCOPY") and "index" in args:
                    self.device[args["index"]].append(row)
                elif kind == "RCCLOPS" and "index" in args:
                    self.comm_device.append(row)

    def associate(self, record):
        markers = self.markers[record["marker_id"]]
        require(len(markers) == 1, f"marker count {len(markers)}")
        marker = markers[0]
        fields = marker["args"]
        require(fields["tid"] == record["tid"], "wrong marker thread")
        first, last = fields["BeginIndex"], fields["EndIndex"]

        def within(event):
            return first <= event["args"]["index"] <= last

        calls = [api for api in self.apis[record["tid"]] if within(api)]
        kind = record["type"]
        if kind in ("hygon_graph_launch", "hygon_relu"):
            expected_api = "hipGraphLaunch" if kind == "hygon_graph_launch" else None
            if expected_api:
                calls = [api for api in calls if api["name"] == expected_api]
                require(len(calls) == 1, "missing or ambiguous hipGraphLaunch")
            else:
                calls = [api for api in calls if "LaunchKernel" in api["name"]]
                require(bool(calls), "no eager kernel submission")
            activities = [item for api in calls for item in self.device[api["args"]["index"]]
                          if item.get("cat") == "HIPOPS"]
            require(bool(activities), "no associated device kernels")
        elif kind in ("hygon_all_reduce", "hygon_all_reduce_batch"):
            calls = [api for api in calls if api.get("cat") == "RCCL" and api["name"] == "ncclAllReduce"]
            expected = record["count"] if kind.endswith("_batch") else 1
            require(len(calls) == expected, f"expected {expected} logical RCCL submissions, got {len(calls)}")
            activities = [item for item in self.comm_device
                          if within(item) and item["args"].get("rank_id") == record["rank"]
                          and arg_address(item, "stream") == record["stream"]]
            require(bool(activities), "no RCCL device work for the submitting rank and stream")
        else:
            event_api = {
                "hygon_event_record": "hipEventRecord",
                "hygon_event_synchronize": "hipEventSynchronize",
                "hygon_stream_wait_event": "hipStreamWaitEvent",
            }
            require(kind in event_api, f"unsupported record type {kind}")
            calls = [api for api in calls if api["name"] == event_api[kind]
                     and arg_address(api, "event") == record["object"]]
            require(len(calls) == 1, f"missing or ambiguous {event_api[kind]} for the event handle")
            if kind in ("hygon_event_record", "hygon_stream_wait_event"):
                require(arg_address(calls[0], "stream") == record["stream"], "wrong event stream")
            activities = []
        return marker, calls, activities


def completion_chains(linked):
    by_thread = defaultdict(list)
    for row in linked:
        by_thread[row["record"]["tid"]].append(row)
    chains = []
    issues = []
    for rows in by_thread.values():
        rows.sort(key=lambda row: row["begin_ns"])
        # A later record of the same handle denotes a different event lifetime.
        pending_streams = {}
        pending_events = {}
        for row in rows:
            record = row["record"]
            kind = record["type"]
            if kind in ("hygon_all_reduce", "hygon_all_reduce_batch"):
                pending_streams[record["stream"]] = row
            elif kind == "hygon_event_record":
                producer = pending_streams.pop(record["stream"], None)
                if producer:
                    pending_events[record["object"]] = (producer, row)
            elif kind == "hygon_event_synchronize":
                pair = pending_events.pop(record["object"], None)
                if pair:
                    submit, event_record = pair
                    device_end = max(ns(item, "EndNs") for item in submit["device"])
                    observed = max(ns(item, "EndNs") for item in row["calls"])
                    if observed < device_end:
                        issues.append({"marker_id": submit["record"]["marker_id"],
                                       "reason": "completion wait returned before device activity ended"})
                        continue
                    chains.append({
                        "rank": submit["record"]["rank"],
                        "kind": submit["record"]["type"],
                        "submission_marker": submit["record"]["marker_id"],
                        "event_record_marker": event_record["record"]["marker_id"],
                        "completion_marker": record["marker_id"],
                        "device_operations": len(submit["device"]),
                        "submit_begin_ns": submit["begin_ns"],
                        "submit_end_ns": submit["end_ns"],
                        "event_record_api_end_ns": max(ns(item, "EndNs") for item in event_record["calls"]),
                        "device_begin_ns": min(ns(item, "BeginNs") for item in submit["device"]),
                        "device_end_ns": device_end,
                        "completion_observed_ns": observed,
                    })
        chained = {row["submission_marker"] for row in chains}
        for row in rows:
            record = row["record"]
            if record["type"] in ("hygon_all_reduce", "hygon_all_reduce_batch") and record["marker_id"] not in chained:
                issues.append({"marker_id": record["marker_id"],
                               "reason": "missing complete submission, event record, and wait chain"})
    return chains, issues


def duration_event(name, category, begin, end, lane, track):
    return {"name": name, "cat": category, "ph": "X", "pid": lane, "tid": track,
            "begin_ns": begin, "dur": (end - begin) / 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--timeline", required=True, type=Path)
    args = parser.parse_args()
    try:
        header, records = load_capture(args.capture)
        trace = DeviceTrace(args.traces, header["pid"])
        linked = []
        unlinked = []
        span_ids = Counter(record["marker_id"] for record in records)
        durations = []
        for record in records:
            try:
                require(record["status"] == 0, f"operation returned {record['status']}")
                require(record["marker_id"] > 0 and span_ids[record["marker_id"]] == 1, "missing or duplicate ID")
                marker, calls, device = trace.associate(record)
            except (ValueError, KeyError) as error:
                unlinked.append({"type": record["type"], "marker_id": record["marker_id"], "reason": str(error)})
                continue
            begin = ns(marker, "BeginNs")
            end = ns(marker, "EndNs")
            linked.append({"record": record, "begin_ns": begin, "end_ns": end, "calls": calls, "device": device})
            host = duration_event(record["type"], "InfiniRT/ROC-TX", begin, end, 1, record["tid"])
            host["args"] = {"marker_id": record["marker_id"],
                            "steady_clock_duration_ns": record["end_ns"] - record["begin_ns"]}
            durations.append(host)
            for api_call in calls:
                item = duration_event(api_call["name"], api_call["cat"],
                                      ns(api_call, "BeginNs"), ns(api_call, "EndNs"),
                                      30, api_call["args"]["tid"])
                item["args"] = {"marker_id": record["marker_id"]}
                durations.append(item)
            for activity in device:
                meta = activity["args"]
                item = duration_event(activity["name"], activity["cat"], ns(activity, "BeginNs"),
                                      ns(activity, "EndNs"), 2 + meta["devId"], meta["queueId"])
                item["args"] = {"marker_id": record["marker_id"]}
                durations.append(item)
        chains, issues = completion_chains(linked)
        for chain in chains:
            end = chain["device_end_ns"]
            observed = chain["completion_observed_ns"]
            durations.append(duration_event("completion observed", "completion",
                                            end, observed, 20, chain["rank"]))
        origin = min((event["begin_ns"] for event in durations), default=0)
        for event in durations:
            event["ts"] = (event.pop("begin_ns") - origin) / 1000
        summary = {
            "linked": dict(Counter(row["record"]["type"] for row in linked)),
            "device_activities": dict(Counter(row["record"]["type"]
                                             for row in linked for _ in row["device"])),
            "capture_dropped": header["dropped"],
            "unlinked": unlinked,
            "completion_chains": chains,
            "completion_issues": issues,
        }
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        args.timeline.write_text(json.dumps({"traceEvents": durations}) + "\n", encoding="utf-8")
        if unlinked or issues or header["dropped"]:
            parser.exit(1, "incomplete profiling evidence; see summary\n")
    except (ValueError, KeyError) as error:
        parser.exit(1, f"invalid profiling evidence: {error}\n")


if __name__ == "__main__":
    main()
