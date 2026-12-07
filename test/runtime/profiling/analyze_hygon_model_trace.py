#!/usr/bin/env python3
"""Qualify InfiniLM phase marks and associated DCU activity from a hipprof database."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3

from link_hygon_trace import load_capture, require


PARENT_PHASES = {"hygon_mtp_draft", "hygon_mtp_verify", "hygon_mtp_apply", "hygon_dynamic_shape"}
OPERATORS = {"hygon_low_precision_dispatch", "hygon_cache_write", "hygon_flash_mla", "hygon_moe_route"}


def read_rows(db, tables, prefix, pid, columns):
    pattern = re.compile(prefix + r"_[0-9_]+")
    for name in tables:
        if pattern.fullmatch(name):
            query = f'SELECT {columns} FROM "{name}" WHERE pid = ?'
            yield from db.execute(query, (pid,))


def sorted_index(rows):
    ordered = sorted(rows)
    return [row[0] for row in ordered], ordered


def range_items(index, begin, end):
    keys, rows = index
    return rows[bisect_left(keys, begin):bisect_right(keys, end)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("database", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    try:
        header, records = load_capture(args.capture)
        pid = header["pid"]
        require(header["dropped"] == 0, "model profiling records were dropped")
        expected = [row for row in records if row["type"] in PARENT_PHASES | OPERATORS]
        with sqlite3.connect(args.database.resolve().as_uri()+"?mode=ro", uri=True) as db:
            names = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            marks = defaultdict(list)
            for message, tid, begin, end, i0, i1 in read_rows(
                db, names, "HIPTX", pid, 'message, tid, BeginNs, EndNs, begin_Index, end_Index'
            ):
                match = re.fullmatch(r"infini\.prof\.(\d+)", message or "")
                if match:
                    marks[int(match[1])].append((tid, begin, end, i0, i1))

            api = list(read_rows(db, names, "HIP", pid, '_Index, tid, BeginNs'))
            by_thread = defaultdict(list)
            for index, tid, begin in api:
                by_thread[tid].append((index, begin))
            thread_indices = {tid: sorted_index(rows) for tid, rows in by_thread.items()}
            by_time = sorted_index((begin, index) for index, _, begin in api)

            kernels = Counter(index for (index,) in read_rows(db, names, "HIPOPS", pid, '_Index'))

        report = {
            "raw_counts": dict(Counter(row["type"] for row in expected)),
            "device_backed": Counter(),
            "parent_phases_with_device_activity": [],
            "parent_phases_without_device_activity": [],
            "unmatched_markers": Counter(),
            "cache_scope": "Submitted updates. The device operator may skip rows with invalid slot IDs.",
        }
        for row in expected:
            kind = row["type"]
            matches = marks.get(row["marker_id"], [])
            if row["status"] != 0 or len(matches) != 1 or matches[0][0] != row["tid"]:
                report["unmatched_markers"][kind] += 1
                continue
            tid, begin, end, first, last = matches[0]
            if kind in PARENT_PHASES:
                # The probe executes one request at a time. This is a process-wide
                # driver phase window, including dispatch from its rank workers.
                owned = {index for _, index in range_items(by_time, begin, end)}
            else:
                # Direct native scopes are keyed on the producer thread. Capture
                # without dispatch remains a host record and has no associated kernel.
                owned = {index for index, _ in range_items(thread_indices.get(tid, ([], [])), first, last)}
            count = sum(kernels[index] for index in owned)
            if count:
                report["device_backed"][kind] += 1
            if kind in PARENT_PHASES:
                field = ("parent_phases_with_device_activity" if count
                         else "parent_phases_without_device_activity")
                report[field].append({"operation": kind, "variant": row["variant"],
                    "count": row["count"], "marker_id": row["marker_id"], "device_activities": count,
                    "range_ns": end - begin})

        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        require(not report["unmatched_markers"], "missing or ambiguous diagnostic markers")
        require(all(report["device_backed"].get(kind, 0) for kind in PARENT_PHASES),
                "one or more model phases lack underlying device activity")
        print("qualified device-backed model phases",
              {k: report["device_backed"][k] for k in sorted(PARENT_PHASES)})
    except (KeyError, ValueError, sqlite3.Error) as error:
        cli.exit(1, f"unqualified model evidence: {error}\n")


if __name__ == "__main__":
    main()
