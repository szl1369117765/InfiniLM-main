#!/usr/bin/env python3
"""Validate the device-side associations in the Hygon profiling probes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(event):
    args = event["args"]
    return args["pid"], args["index"]


def event_ns(event, field):
    return int(event["args"][field])


def only(events, name):
    matches = [event for event in events if event.get("name") == name]
    require(len(matches) == 1, f"expected one {name} marker, found {len(matches)}")
    return matches[0]


def graph(events, replays):
    begin = only(events, "probe.graph.replay.begin")
    end = only(events, "probe.graph.replay.end")
    begin_ns = event_ns(begin, "BeginNs")
    end_ns = event_ns(end, "BeginNs")
    launches = [
        event for event in events
        if event.get("cat") == "HIP" and event.get("name") == "hipGraphLaunch"
        and begin_ns <= event_ns(event, "BeginNs") < end_ns
    ]
    require(len(launches) == replays, f"expected {replays} measured launches, found {len(launches)}")
    require(len({key(event) for event in launches}) == replays, "duplicate graph launch IDs")
    kernels = defaultdict(list)
    for event in events:
        if event.get("cat") == "HIPOPS":
            kernels[key(event)].append(event)
    rows = []
    for launch in launches:
        launch_key = key(launch)
        matched = sorted(kernels[launch_key], key=lambda event: event_ns(event, "BeginNs"))
        names = [re.search(r"graph_(first|second)\(", event["name"]) for event in matched]
        require([item.group(1) if item else None for item in names] == ["first", "second"],
                f"launch {launch_key} does not have the expected device kernels in order")
        queues = {(item["args"]["devId"], item["args"]["queueId"]) for item in matched}
        require(len(queues) == 1, f"launch {launch_key} ran on multiple queues")
        device, queue = next(iter(queues))
        rows.append({
            "pid": launch_key[0],
            "index": launch_key[1],
            "device": device,
            "queue": queue,
            "launch_api_ns": event_ns(launch, "EndNs") - event_ns(launch, "BeginNs"),
            "device_span_ns": event_ns(matched[-1], "EndNs") - event_ns(matched[0], "BeginNs"),
        })
    return {"matched_launches": len(rows), "matched_kernels": 2 * len(rows), "launches": rows}


def address_arg(event, name):
    match = re.search(rf"\b{name}=(0x[0-9a-fA-F]+)\b", event["args"].get("args", ""))
    require(match is not None, f"missing {name} handle, record with --trace-args")
    return match.group(1)


def chunk_rows(events, chunks):
    markers = [
        only(events, f"probe.chunk.{chunk}") for chunk in range(chunks)
    ]
    submits = [event for event in events
               if event.get("cat") == "RCCL" and event.get("name") == "ncclAllReduce"]
    kernels = [event for event in events
               if event.get("cat") == "RCCLOPS" and "AllReduce" in event.get("name", "")]
    records = [event for event in events
               if event.get("cat") == "HIP" and event.get("name") == "hipEventRecord"]
    waits = defaultdict(list)
    for event in events:
        if event.get("cat") == "HIP" and event.get("name") == "hipEventSynchronize":
            waits[(event["args"]["pid"], address_arg(event, "event"))].append(event)

    rows = []
    seen_kernels = set()
    seen_completions = set()
    for chunk, mark in enumerate(markers):
        args = mark["args"]
        process = args["pid"]
        begin, end = args["BeginIndex"], args["EndIndex"]

        def within(events):
            return sorted([event for event in events
                           if key(event)[0] == process and begin <= key(event)[1] <= end],
                          key=key)

        chunk_submits = within(submits)
        chunk_kernels = within(kernels)
        chunk_records = within(records)
        require(len(chunk_submits) == 2, f"chunk {chunk} lacks two RCCL submits")
        require(Counter(event["args"]["rank_id"] for event in chunk_kernels) == {0: 1, 1: 1},
                f"chunk {chunk} lacks one device kernel per rank")
        require(len(chunk_records) == 4, f"chunk {chunk} lacks start and completion events")
        starts, completions = chunk_records[:2], chunk_records[2:]
        require(starts[-1]["args"]["index"] < chunk_submits[0]["args"]["index"]
                and chunk_kernels[-1]["args"]["index"] < completions[0]["args"]["index"],
                f"chunk {chunk} events do not bracket the collective submits")

        for event in sorted(chunk_kernels, key=lambda item: item["args"]["rank_id"]):
            kernel_args = event["args"]
            rank = kernel_args["rank_id"]
            stream = address_arg(event, "stream")
            matching_starts = [item for item in starts if address_arg(item, "stream") == stream]
            matching_completions = [item for item in completions if address_arg(item, "stream") == stream]
            require(len(matching_starts) == len(matching_completions) == 1,
                    f"chunk {chunk} rank {rank} lacks unique events on its communication stream")
            completion = matching_completions[0]
            handle = (process, address_arg(completion, "event"))
            require(handle not in seen_completions and key(event) not in seen_kernels,
                    f"chunk {chunk} rank {rank} reuses a completion or kernel ID")
            seen_completions.add(handle)
            seen_kernels.add(key(event))
            observed = waits[handle]
            require(len(observed) == 1 and key(observed[0]) > key(completion),
                    f"chunk {chunk} rank {rank} has no unique later completion wait")
            require(event_ns(observed[0], "EndNs") >= event_ns(event, "EndNs"),
                    f"chunk {chunk} rank {rank} wait returns before the kernel ends")
            rows.append({
                "chunk": chunk,
                "rank": rank,
                "device": kernel_args["devId"],
                "queue": kernel_args["queueId"],
                "kernel_ns": event_ns(event, "EndNs") - event_ns(event, "BeginNs"),
                "completion_wait_api_ns": event_ns(observed[0], "EndNs")
                                          - event_ns(observed[0], "BeginNs"),
            })
    require(len(kernels) == len(seen_kernels), "unattributed RCCL kernels in the probe")
    return {"matched_chunks": chunks, "matched_rank_completions": len(rows), "chunks": rows}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=["graph", "chunks"])
    cli.add_argument("trace", type=Path)
    cli.add_argument("--replays", type=int, default=32)
    cli.add_argument("--chunks", type=int, default=4)
    args = cli.parse_args()
    if args.replays < 1 or args.chunks < 1:
        cli.error("replays and chunks must be positive")
    try:
        data = json.loads(args.trace.read_text(encoding="utf-8"))
        events = data["traceEvents"] if isinstance(data, dict) else data
        durations = [event for event in events if event.get("ph") == "X"]
        result = (graph(durations, args.replays) if args.case == "graph"
                  else chunk_rows(durations, args.chunks))
    except (KeyError, ValueError) as error:
        cli.exit(1, f"unqualified Hygon trace: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
