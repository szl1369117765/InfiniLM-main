#!/usr/bin/env python3
"""Summarize the paired three-arm Hygon profiling overhead runs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics

from decode_hygon_capture import read_header, records


MODES = ("off", "full", "sample")


def percentile(values, p):
    x = sorted(values)
    position = (len(x) - 1) * p
    lo = int(position)
    hi = min(lo + 1, len(x) - 1)
    return x[lo] + (x[hi] - x[lo]) * (position - lo)


def stat(values):
    mean = statistics.mean(values)
    return dict(mean_s=mean, p95_s=percentile(values, 0.95), min_s=min(values), max_s=max(values),
                range_pct=100 * (max(values) - min(values)) / mean,
                cv_pct=100 * statistics.stdev(values) / mean if len(values) > 1 else 0)


def ratio_ci(a, b):
    rng = random.Random(21)
    n = len(a)
    estimates = []
    for _ in range(10000):
        idx = rng.choices(range(n), k=n)
        estimates.append(100 * (sum(a[i] for i in idx) / sum(b[i] for i in idx) - 1))
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]


def inspect_binary(file, detailed):
    with file.open("rb") as stream:
        head = read_header(stream)
        if head["device_markers"] or head["dropped"] or not head["written"]:
            raise ValueError(f"invalid acceptance trace {file.name}")
        counts = Counter(row["type"] for row in records(stream, head["written"])) if detailed else {}
    return head["written"], counts


def evaluate(rows, directory, detailed, micro_scale=1):
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        case = row.get("case") or "-".join(map(str, row["shape"]))
        group = grouped[case][row["group"]]
        mode = row["mode"]
        if mode in group or mode not in MODES:
            raise ValueError(f"duplicate or invalid arm {case} {row['group']} {mode}")
        group[mode] = row

    report = {}
    for case, groups in grouped.items():
        paired = [group for group in groups.values() if set(group) == set(MODES)]
        incomplete = len(groups) - len(paired)
        if not paired:
            continue
        if len({row.get("token_sha256") for group in paired for row in group.values()}) != 1:
            raise ValueError(f"{case} output mismatches")
        baseline = [group["off"]["total_s"] for group in paired]
        baseline_inference = [group["off"]["wave_s"] for group in paired]
        case_report = {"groups": len(paired), "partial_groups": incomplete,
                       "off": stat(baseline), "off_inference": stat(baseline_inference)}
        for mode, limit in (("full", 3.0), ("sample", 1.0)):
            runs = [group[mode] for group in paired]
            total = [row["total_s"] for row in runs]
            inference = [row["wave_s"] for row in runs]
            dumps = [row["dump_s"] for row in runs]
            written = 0
            by_type = Counter()
            for row in runs:
                raw = row["trace"]
                name = raw["file"] if isinstance(raw, dict) else raw
                count, counts = inspect_binary(directory / name, detailed)
                if isinstance(raw, dict) and raw["written"] != count:
                    raise ValueError(f"trace record mismatch {name}")
                if case.startswith("launch") and count != micro_scale * (16000 if mode == "full" else 1000):
                    raise ValueError(f"Graph replay capture count mismatch {name}")
                if case == "collective":
                    expected_per_kind = micro_scale * (2048 if mode == "full" else 128)
                    expected = dict.fromkeys(
                        ("hygon_all_reduce", "hygon_event_record", "hygon_event_synchronize"),
                        expected_per_kind,
                    )
                    if count != sum(expected.values()) or (detailed and counts != expected):
                        raise ValueError(f"collective capture count mismatch {name}")
                written += count
                by_type.update(counts)
            delta = 100 * (sum(total) / sum(baseline) - 1)
            interval = ratio_ci(total, baseline)
            wave_delta = 100 * (sum(inference) / sum(baseline_inference) - 1)
            sampled = sum(row.get("sampled_steps", 0) for row in runs)
            steps = sum(row.get("steps", 0) for row in runs)
            case_report[mode] = {
                **stat(total), "overhead_pct": delta, "inference_overhead_pct": wave_delta,
                "paired_ci95_pct": interval, "limit_pct": limit,
                "mean_export_ms": statistics.mean(dumps) * 1000, "record_count": written,
                "records_by_type": dict(by_type),
                "step_sample_pct": 100 * sampled / steps if steps and mode == "sample" else None,
                "numeric_pass": len(paired) >= 5 and not incomplete and delta <= limit,
                "ci_below_limit": len(paired) >= 5 and interval[1] <= limit,
            }
        case_report["mean_limits_met"] = all(case_report[mode]["numeric_pass"] for mode in MODES[1:])
        case_report["repeatability_limit_pct"] = 3.0
        case_report["repeatability_met"] = all(
            case_report[mode]["range_pct"] <= case_report["repeatability_limit_pct"] for mode in MODES
        )
        report[case] = case_report
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("--model", action="store_true")
    cli.add_argument("--detailed", action="store_true")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--micro-scale", type=int, default=1, help="Scale of the launched microbenchmark workload")
    args = cli.parse_args()
    if args.model:
        rows = json.loads(args.runs.read_text())["runs"]
    else:
        rows = [json.loads(line) for line in args.runs.read_text().splitlines() if line.startswith("{")]
    report = evaluate(rows, args.runs.parent, args.detailed, args.micro_scale)
    data = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(data)
    for case, entry in report.items():
        cols = [(mode, round(entry[mode]["overhead_pct"], 3),
                 [round(x, 3) for x in entry[mode]["paired_ci95_pct"]],
                 round(entry[mode]["mean_export_ms"], 3)) for mode in ("full", "sample")]
        print(case, entry["groups"], round(entry["off"]["mean_s"], 6), cols)


if __name__ == "__main__":
    main()
