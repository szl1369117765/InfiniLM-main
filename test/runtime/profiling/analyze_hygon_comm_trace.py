#!/usr/bin/env python3
"""Qualify logical RCCL chunk completion and cross-stream waits for the Hygon probe."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from link_hygon_trace import DeviceTrace, completion_chains, load_capture, ns, require


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("trace", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    try:
        header, records = load_capture(args.capture)
        require(not header["dropped"], "communication capture lost records")
        device = DeviceTrace([args.trace], header["pid"])
        linked = []
        workers = defaultdict(list)
        for row in records:
            require(row["status"] == 0, f"failed runtime call {row['type']}")
            marker, calls, kernels = device.associate(row)
            entry = {"record": row, "begin_ns": ns(marker, "BeginNs"), "end_ns": ns(marker, "EndNs"), "calls": calls, "device": kernels}
            linked.append(entry)
            workers[row["tid"]].append(entry)

        chains, issues = completion_chains(linked)
        require(not issues, f"invalid completion chains: {issues}")
        chunks = defaultdict(list)
        for row in chains:
            if row["kind"] == "hygon_all_reduce":
                chunks[row["rank"]].append(row)
        require(Counter({rank: len(rows) for rank, rows in chunks.items()}) == {0: 4, 1: 4},
                "expected four independently completed chunks per rank")
        for rows in chunks.values():
            rows.sort(key=lambda row: row["submission_marker"])
            for i, row in enumerate(rows):
                row["chunk_in_probe"] = i

        dependent = []
        for rows in workers.values():
            rows.sort(key=lambda row: row["begin_ns"])
            for index, wait in enumerate(rows):
                record = wait["record"]
                if record["type"] != "hygon_stream_wait_event":
                    continue
                published = next((row for row in reversed(rows[:index])
                                  if row["record"]["type"] == "hygon_event_record"
                                  and row["record"]["object"] == record["object"]), None)
                require(published is not None, "no matching published completion event")
                stream = published["record"]["stream"]
                require(stream != record["stream"], "dependent wait used the producer stream")
                producer = next((row for row in reversed(rows[:index])
                                 if row["record"]["type"] == "hygon_all_reduce_batch"
                                 and row["record"]["stream"] == stream
                                 and row["begin_ns"] < published["begin_ns"]), None)
                consumer = next((row for row in rows[index + 1:]
                                 if row["record"]["type"] == "hygon_relu"
                                 and row["record"]["stream"] == record["stream"]), None)
                require(producer is not None and consumer is not None, "missing device producer or consumer")
                finished = max(ns(row, "EndNs") for row in producer["device"])
                began = min(ns(row, "BeginNs") for row in consumer["device"])
                require(began >= finished, "consumer device work starts before collective completion")
                api = wait["calls"][0]
                dependent.append({
                    "rank": producer["record"]["rank"], "producer_marker": producer["record"]["marker_id"],
                    "wait_marker": record["marker_id"], "consumer_marker": consumer["record"]["marker_id"],
                    "runtime_wait_api_ns": ns(api, "EndNs") - ns(api, "BeginNs"),
                    "device_completion_to_consumer_ns": began - finished,
                })

        require(Counter(row["rank"] for row in dependent) == {0: 1, 1: 1},
                "expected one qualified cross-stream dependency per rank")
        args.report.write_text(json.dumps({
            "logical_chunks": dict(chunks), "completion_chain_count": len(chains),
            "cross_stream_dependencies": dependent,
            "scope": "Public InfiniCCL logical chunks and batch completion. RCCL's internal protocol is outside this probe.",
        }, indent=2) + "\n", encoding="utf-8")
        print("qualified 8 explicit RCCL chunks, 10 completion chains and 2 cross-stream dependencies")
    except (KeyError, ValueError) as error:
        cli.exit(1, f"incomplete InfiniCCL evidence: {error}\n")


if __name__ == "__main__":
    main()
