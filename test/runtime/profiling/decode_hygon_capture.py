#!/usr/bin/env python3
"""Decode InfiniRT's compact binary profiling trace to NDJSON."""

import argparse
import json
from pathlib import Path
import struct
import sys


HEADER = struct.Struct("<8sIIIIQQQQ")
RECORD = struct.Struct("<7QIiiI")
OPERATIONS = (
    "graph_launch", "relu", "all_reduce", "all_reduce_batch", "event_record",
    "event_synchronize", "flash_mla", "moe_route", "mtp_draft", "mtp_verify",
    "mtp_apply", "nsa", "nsa_index", "mamba_update", "stream_wait_event",
    "event_query", "low_precision_dispatch", "quantize", "dequantize", "cache_write",
    "dynamic_shape", "graph_instantiate",
)


def read_header(stream):
    magic, version, record_bytes, period, flags, pid, selected, written, dropped = HEADER.unpack(
        stream.read(HEADER.size)
    )
    if (magic != b"INFPROF1" or version != 1 or record_bytes != RECORD.size or period < 1
        or flags & ~1 or written + dropped != selected):
        raise ValueError("invalid InfiniRT binary trace header")
    # Check the exact file size so a partial write never masquerades as valid.
    position = stream.tell()
    expected = position + written * record_bytes
    stream.seek(0, 2)
    if stream.tell() != expected:
        raise ValueError("binary trace size does not match the declared record count")
    stream.seek(position)
    return {"type": "summary", "schema": 2, "sample_period": period,
            "timestamp_source": "steady_clock", "device_markers": bool(flags & 1), "pid": pid,
            "selected": selected, "written": written, "dropped": dropped}


def records(stream, written):
    remaining = written
    while remaining:
        count = min(remaining, 4096)
        for values in RECORD.iter_unpack(stream.read(count * RECORD.size)):
            begin, end, marker, tid, address, queue, count_arg, op, rank, status, variant = values
            if op >= len(OPERATIONS) or end < begin:
                raise ValueError("invalid InfiniRT record")
            yield {"type": f"hygon_{OPERATIONS[op]}", "begin_ns": begin, "end_ns": end,
                   "marker_id": marker, "tid": tid, "object": address, "stream": queue,
                   "count": count_arg, "rank": rank, "variant": variant, "status": status}
        remaining -= count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("--summary-only", action="store_true")
    args = cli.parse_args()
    try:
        with args.trace.open("rb") as stream:
            header = read_header(stream)
            print(json.dumps(header))
            if not args.summary_only:
                for row in records(stream, header["written"]):
                    print(json.dumps(row))
    except (OSError, ValueError, struct.error) as error:
        cli.exit(1, f"invalid binary profiling trace: {error}\n")


if __name__ == "__main__":
    main()
