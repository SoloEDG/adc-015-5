"""Histogram quantile-range cost vs the complete-request sorting reference.

The new ``adc015.quantile`` path consumes only public node-window statistics
(bucket counts, boundaries, request total and latency total) and computes the
tight supported quantile interval in O(buckets * log domain) scratch state.

The reference path retains every ``RequestRecord`` and sorts all raw latency
values to pick the nearest-rank quantile (the same rank convention used by the
interval solver).  This script measures median wall time and tracemalloc peak
for both paths on the same deterministic fixture, verifies for a quantile grid
that every exact sorted reference quantile is inside the reported interval, and
checks the state budget: the histogram path's retained/working state must not
exceed the raw-request-detail state kept by the sorting reference.

Run:  python3 bench_quantile.py
Smaller smoke run:  ADC015_BENCH_RECORDS=600 ADC015_BENCH_RUNS=3 python3 bench_quantile.py
"""

import json
import os
import statistics
import sys
import time
import tracemalloc
from random import Random

from adc015.provenance import RequestRecord, materialize
from adc015.quantile import (boundary_request_breakdown,
                              crosscheck_with_requests, quantile_range,
                              quantile_report, sorting_quantile)

RECORD_COUNT = int(os.environ.get("ADC015_BENCH_RECORDS", "57000"))
RUN_COUNT = int(os.environ.get("ADC015_BENCH_RUNS", "7"))
HEADLINE_Q = 0.5
QUANTILE_GRID = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)

# Palette deliberately rich in exact bucket-boundary and contract-edge values.
LATENCY_PALETTE = (0, 5, 10, 11, 18, 30, 31, 42, 100, 101, 120, 250, 500, 999, 1000)


def build_records(count):
    rng = Random(20261210)
    records = []
    for index in range(count):
        latency = (LATENCY_PALETTE[index % len(LATENCY_PALETTE)]
                   if index % 3 == 0 else rng.choice(LATENCY_PALETTE))
        records.append(RequestRecord(
            f"r{index}", f"n{index % 20}", f"w{index % 12}",
            index * 17, index * 17 + 3, latency))
    return tuple(records)


def deep_size(obj, seen=None):
    """Approximate retained size of a stdlib-only object graph."""
    if seen is None:
        seen = set()
    object_id = id(obj)
    if object_id in seen:
        return 0
    seen.add(object_id)
    total = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            total += deep_size(key, seen) + deep_size(value, seen)
    elif isinstance(obj, (tuple, list, set, frozenset)):
        for item in obj:
            total += deep_size(item, seen)
    elif hasattr(obj, "__dict__"):
        for value in vars(obj).values():
            total += deep_size(value, seen)
    return total


def measure(label, operation, runs):
    timings = []
    last_value = None
    tracemalloc.start()
    try:
        for _ in range(runs):
            started = time.perf_counter()
            last_value = operation()
            timings.append((time.perf_counter() - started) * 1000)
        peak_bytes = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {
        "label": label,
        "runs_ms": timings,
        "median_ms": statistics.median(timings[1:]) if runs > 1 else timings[0],
        "min_ms": min(timings),
        "peak_traced_bytes": peak_bytes,
        "last_value": last_value,
    }


def main():
    records = build_records(RECORD_COUNT)
    latencies = tuple(record.latency_ms for record in records)
    rows = materialize(records)

    histogram = measure("histogram_quantile_report",
                        lambda: quantile_report(rows, HEADLINE_Q), RUN_COUNT)
    histogram_core = measure("histogram_interval_core",
                             lambda: quantile_range(rows, HEADLINE_Q), RUN_COUNT)
    sort_reference = measure(
        "complete_request_sort_reference",
        lambda: sorting_quantile((record.latency_ms for record in records),
                                 HEADLINE_Q),
        RUN_COUNT)

    quantile_checks = []
    for q in QUANTILE_GRID:
        check = crosscheck_with_requests(rows, records, q)
        quantile_checks.append({
            "q": check["q"],
            "rank": check["rank"],
            "reference_ms": check["reference_ms"],
            "interval_ms": check["interval_ms"],
            "counts_only_range_ms": check["counts_only_range_ms"],
            "contained": check["contained"],
            "statistics_match": check["statistics_match"],
        })
    all_contained = all(item["contained"] and item["statistics_match"]
                        for item in quantile_checks)
    boundaries = boundary_request_breakdown(latencies)

    raw_details_bytes = deep_size(records)
    public_stats_bytes = deep_size(rows)
    histogram_state_bytes = public_stats_bytes + histogram["peak_traced_bytes"]
    sort_state_bytes = raw_details_bytes + sort_reference["peak_traced_bytes"]
    within_budget = histogram_state_bytes <= raw_details_bytes

    hist_median = histogram["median_ms"]
    core_median = histogram_core["median_ms"]
    sort_median = sort_reference["median_ms"]
    payload = {
        "records": RECORD_COUNT,
        "public_reports": len(rows),
        "headline_quantile": HEADLINE_Q,
        "histogram_report": {key: value for key, value in histogram.items()
                             if key != "last_value"},
        "histogram_core": {key: value for key, value in histogram_core.items()
                           if key != "last_value"},
        "sort_reference": {key: value for key, value in sort_reference.items()
                           if key != "last_value"},
        "headline_values": {
            "histogram_range_ms": histogram["last_value"]["range_ms"],
            "histogram_core_range": [histogram_core["last_value"].lower_ms,
                                     histogram_core["last_value"].upper_ms],
            "sort_reference_median_ms": sort_reference["last_value"],
        },
        "comparison": {
            "report_median_ms": hist_median,
            "core_median_ms": core_median,
            "sort_median_ms": sort_median,
            "sort_over_report_speedup": (
                round(sort_median / hist_median, 3) if hist_median > 0 else None),
            "sort_over_core_speedup": (
                round(sort_median / core_median, 3) if core_median > 0 else None),
            "report_over_sort_ratio": (
                round(hist_median / sort_median, 6) if sort_median > 0 else None),
            "histogram_report_peak_traced_bytes": histogram["peak_traced_bytes"],
            "histogram_core_peak_traced_bytes": histogram_core["peak_traced_bytes"],
            "sort_peak_traced_bytes": sort_reference["peak_traced_bytes"],
            "raw_request_details_bytes": raw_details_bytes,
            "public_statistics_bytes": public_stats_bytes,
            "histogram_estimated_state_bytes": histogram_state_bytes,
            "sort_reference_estimated_state_bytes": sort_state_bytes,
            "state_budget_rule": "histogram retained+working state <= retained raw request details",
            "within_state_budget": within_budget,
        },
        "quantile_checks": quantile_checks,
        "all_reference_quantiles_contained": all_contained,
        "boundary_requests": boundaries,
        "analysis": (
            "Histogram evaluation is O(buckets * log domain) with O(buckets) scratch "
            "and never retains request-level records; the sorting reference is O(n log n) "
            "and retains all raw RequestRecords. Every exact sorted nearest-rank quantile "
            "on the fixture lies inside the supported interval; boundary-valued requests "
            "and the latency total participate in the consistency/feasibility checks."
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not all_contained or not within_budget:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
