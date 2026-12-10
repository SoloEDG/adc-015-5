"""Histogram-supported quantile ranges.

The public statistics are only: total request count, total latency,
inclusive-upper bucket boundaries and cumulative counts.  They never name
individual latencies, so quoting a bucket midpoint as the quantile would
invent precision: two different within-bucket distributions share the same
histogram yet have different quantiles.

This module answers, for a chosen quantile ``q``, the *tight integer-millisecond
support interval* of the corresponding nearest-rank order statistic over every
latency assignment that is compatible with ALL public constraints:

* fixed per-bucket counts derived from the cumulative counts;
* inclusive-upper boundary semantics (an edge value belongs to the bucket
  ending at that edge; integer milliseconds make the next bucket start at
  ``edge + 1``);
* the contract domain ``0 .. boundaries[-1]`` (1000 ms by default);
* the exact latency total ``latency_total_ms``.

The interval endpoints are attained by compatible assignments, so every
result compatible with the public statistics lies inside ``range_ms``.  The
counts-only bucket interval is reported separately as ``counts_only_range_ms``
so the contribution of the latency total stays visible.

Empty samples have no result (``status == "empty"``); internally inconsistent
statistics have no compatible assignment (``status == "inconsistent"``) and
carry the concrete issues.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from collections.abc import Iterable, Sequence
from typing import Any

from .aggregate import merge
from .diagnose import select
from .snapshots import BOUNDARIES_MS, Snapshot

METHOD_NEAREST_RANK = "nearest_rank_ceil"


@dataclass(frozen=True)
class BucketSupport:
    """Integer latency interval and count of one histogram bucket."""

    index: int
    lower_ms: int
    upper_ms: int
    count: int


@dataclass(frozen=True)
class HistogramCheck:
    issues: tuple[str, ...]
    counts: tuple[int, ...]
    supports: tuple[BucketSupport, ...]
    min_total_ms: int
    max_total_ms: int
    total_feasible: bool


@dataclass(frozen=True)
class QuantileRange:
    """Numeric quantile support result for one aggregated histogram."""

    status: str  # "ok" | "empty" | "inconsistent"
    q: float
    method: str
    requests: int
    rank: int | None
    lower_ms: int | None
    upper_ms: int | None
    counts_only_lower_ms: int | None
    counts_only_upper_ms: int | None
    rank_bucket_index: int | None
    bucket_counts: tuple[int, ...]
    boundaries_ms: tuple[int, ...]
    latency_total_ms: int | None
    issues: tuple[str, ...]


def validate_quantile(q: Any) -> float:
    """Validate a quantile probability in ``[0, 1]`` (0 = minimum, 1 = maximum)."""
    if isinstance(q, bool) or not isinstance(q, (int, float)):
        raise ValueError("quantile must be a number in [0, 1]")
    value = float(q)
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("quantile must be within [0, 1]")
    return value


def rank_for_quantile(requests: int, q: float) -> int:
    """1-based nearest rank ``ceil(q * n)`` clamped to ``[1, n]``.

    ``q == 0`` selects the minimum (rank 1) and ``q == 1`` the maximum
    (rank n).  A tiny tolerance absorbs binary floating-point overshoot when
    ``q * n`` is an exact integer.
    """
    if requests <= 0:
        return 0
    value = validate_quantile(q) * requests
    rank = ceil(value)
    nearest_integer = round(value)
    if rank > 1 and abs(value - nearest_integer) < 1e-9:
        rank = nearest_integer
    return min(requests, max(1, rank))


def bucket_counts(cumulative: Sequence[int],
                  boundaries: Sequence[int] = BOUNDARIES_MS) -> tuple[int, ...]:
    """Per-bucket counts from inclusive-upper cumulative counts."""
    if len(cumulative) != len(boundaries):
        raise ValueError("bucket shape mismatch")
    counts: list[int] = []
    previous = 0
    for current in cumulative:
        counts.append(current - previous)
        previous = current
    return tuple(counts)


def bucket_supports(cumulative: Sequence[int],
                    boundaries: Sequence[int] = BOUNDARIES_MS) -> tuple[BucketSupport, ...]:
    """Tile the integer domain with each bucket's inclusive endpoint interval."""
    counts = bucket_counts(cumulative, boundaries)
    supports: list[BucketSupport] = []
    lower = 0
    for index, (edge, count) in enumerate(zip(boundaries, counts)):
        supports.append(BucketSupport(index, lower, int(edge), int(count)))
        # Latencies are integer milliseconds and the edge is an inclusive
        # upper bound, so the next bucket starts one millisecond above it.
        lower = int(edge) + 1
    return tuple(supports)


def check_histogram(requests: int,
                    latency_total_ms: int,
                    cumulative: Sequence[int],
                    boundaries: Sequence[int] = BOUNDARIES_MS) -> HistogramCheck:
    """Check every public invariant a quantile range relies on.

    Covers the legacy count invariants (negative totals, decreasing
    cumulative, final cumulative equal to the request total), boundary
    shape/domain, and the boundary-aware latency-total support interval.
    """
    issues: list[str] = []
    boundaries = tuple(int(edge) for edge in boundaries)
    if len(cumulative) != len(boundaries):
        raise ValueError("bucket shape mismatch")
    if requests < 0 or latency_total_ms < 0:
        issues.append("negative total")
    if any(edge < 0 for edge in boundaries) or list(boundaries) != sorted(boundaries) \
            or len(set(boundaries)) != len(boundaries):
        issues.append("boundaries must be strictly increasing and nonnegative")

    counts = bucket_counts(cumulative, boundaries)
    if any(count < 0 for count in counts):
        issues.append("cumulative count decreased")
    if not cumulative or cumulative[-1] != requests:
        issues.append("last bucket differs from request total")

    supports = bucket_supports(cumulative, boundaries)
    min_total = sum(support.count * support.lower_ms for support in supports)
    max_total = sum(support.count * support.upper_ms for support in supports)
    total_feasible = min_total <= latency_total_ms <= max_total
    if not total_feasible:
        issues.append("latency total outside bucket support")
    return HistogramCheck(tuple(issues), counts, supports,
                          min_total, max_total, total_feasible)


def _minimum_order_value(supports: Sequence[BucketSupport], total: int,
                        rank: int, domain_max: int) -> int | None:
    """Smallest attainable ``rank``-th order statistic under the total.

    Predicate ``P(v)``: a compatible assignment exists whose rank-th value is
    at most ``v``.  With independent integer bucket intervals the attainable
    sums under the "at least ``rank`` values <= v" constraint form a contiguous
    integer interval; its lower end is the unconstrained bucket-minimum sum
    (the all-lower-edge assignment already maximises low values) and its upper
    end is the bucket-maximum sum minus the minimum loss needed to pull
    ``rank - F(v)`` variables across ``v``, choosing the smallest
    ``upper - v`` gaps first.  ``P`` is monotone in ``v``, so binary search
    yields the exact minimum.
    """
    total_count = sum(support.count for support in supports)
    sum_min = sum(support.count * support.lower_ms for support in supports)
    sum_max = sum(support.count * support.upper_ms for support in supports)
    if not 1 <= rank <= total_count or not sum_min <= total <= sum_max:
        return None

    def possible_at_most(value: int) -> bool:
        max_low_count = sum(s.count for s in supports if s.lower_ms <= value)
        if rank > max_low_count:
            return False
        forced_low_count = sum(s.count for s in supports if s.upper_ms <= value)
        needed = max(0, rank - forced_low_count)
        loss = 0
        if needed:
            crossings = sorted(
                (s.upper_ms - value, s.count)
                for s in supports
                if s.lower_ms <= value < s.upper_ms
            )
            remaining = needed
            for gap, capacity in crossings:
                taken = min(capacity, remaining)
                loss += taken * gap
                remaining -= taken
                if remaining == 0:
                    break
            if remaining:
                return False
        constrained_max = sum_max - loss
        return sum_min <= total <= constrained_max

    low, high = 0, domain_max
    if not possible_at_most(high):
        return None
    while low < high:
        middle = (low + high) // 2
        if possible_at_most(middle):
            high = middle
        else:
            low = middle + 1
    return low


def _maximum_order_value(supports: Sequence[BucketSupport], total: int,
                         rank: int, domain_max: int) -> int | None:
    """Largest attainable rank-th order statistic via reflection ``y = D - x``."""
    reflected = tuple(
        BucketSupport(len(supports) - 1 - index,
                      domain_max - support.upper_ms,
                      domain_max - support.lower_ms,
                      support.count)
        for index, support in enumerate(reversed(supports))
    )
    total_count = sum(support.count for support in supports)
    reflected_total = total_count * domain_max - total
    reflected_rank = total_count - rank + 1
    reflected_min = _minimum_order_value(reflected, reflected_total,
                                         reflected_rank, domain_max)
    if reflected_min is None:
        return None
    return domain_max - reflected_min


def evaluate_histogram(requests: int,
                       latency_total_ms: int,
                       cumulative: Sequence[int],
                       q: float,
                       boundaries: Sequence[int] = BOUNDARIES_MS) -> QuantileRange:
    """Compute the tight quantile support range for one public histogram."""
    q = validate_quantile(q)
    boundaries = tuple(int(edge) for edge in boundaries)
    check = check_histogram(requests, latency_total_ms, cumulative, boundaries)
    base = dict(q=q, method=METHOD_NEAREST_RANK, requests=int(requests),
                bucket_counts=check.counts, boundaries_ms=boundaries,
                latency_total_ms=int(latency_total_ms), issues=check.issues)

    if requests == 0:
        return QuantileRange(status="empty", rank=None, lower_ms=None,
                             upper_ms=None, counts_only_lower_ms=None,
                             counts_only_upper_ms=None,
                             rank_bucket_index=None, **base)
    if check.issues:
        rank = rank_for_quantile(requests, q)
        return QuantileRange(status="inconsistent", rank=rank, lower_ms=None,
                             upper_ms=None, counts_only_lower_ms=None,
                             counts_only_upper_ms=None,
                             rank_bucket_index=None, **base)

    rank = rank_for_quantile(requests, q)
    rank_bucket = next(support for support in check.supports
                       if rank <= sum(s.count for s in check.supports[:support.index + 1]))
    lower = _minimum_order_value(check.supports, latency_total_ms, rank, boundaries[-1])
    upper = _maximum_order_value(check.supports, latency_total_ms, rank, boundaries[-1])
    if lower is None or upper is None or lower > upper:
        # Defensive: check_histogram proved joint feasibility, so this is unreachable.
        return QuantileRange(status="inconsistent", rank=rank, lower_ms=None,
                             upper_ms=None, counts_only_lower_ms=None,
                             counts_only_upper_ms=None,
                             rank_bucket_index=rank_bucket.index,
                             **{**base, "issues": check.issues + ("range solver failed",)})
    return QuantileRange(
        status="ok", rank=rank, lower_ms=lower, upper_ms=upper,
        counts_only_lower_ms=rank_bucket.lower_ms,
        counts_only_upper_ms=rank_bucket.upper_ms,
        rank_bucket_index=rank_bucket.index, **base)


def quantile_range(rows: Sequence[Snapshot], q: float,
                   node: str | None = None,
                   window: str | None = None) -> QuantileRange:
    """Select node/window rows exactly like ``diagnose.compare`` and evaluate."""
    selected = select(tuple(rows), node, window)
    aggregate = merge(selected)
    return evaluate_histogram(aggregate.requests, aggregate.latency_total_ms,
                              aggregate.cumulative, q, aggregate.boundaries_ms)


def _source_dict(row: Snapshot) -> dict[str, Any]:
    return {
        "node": row.node,
        "window": row.window,
        "requests": row.requests,
        "latency_total_ms": row.latency_total_ms,
        "cumulative": list(row.cumulative),
        "bucket_counts": list(bucket_counts(row.cumulative)),
    }


def quantile_report(rows: Sequence[Snapshot], q: float,
                    node: str | None = None,
                    window: str | None = None) -> dict[str, Any]:
    """JSON-serializable quantile range plus the windows/counts it depends on."""
    selected = select(tuple(rows), node, window)
    sources = [_source_dict(row) for row in selected]
    result = quantile_range(rows, q, node, window)

    # Re-derive the aggregate check from the selected merge for accurate details.
    aggregate = merge(selected)
    check = check_histogram(aggregate.requests, aggregate.latency_total_ms,
                            aggregate.cumulative, aggregate.boundaries_ms)

    report: dict[str, Any] = {
        "status": result.status,
        "quantile": result.q,
        "method": result.method,
        "rank": result.rank,
        "selection": {"node": node, "window": window, "rows": len(selected)},
        "requests": result.requests,
        "latency_total_ms": result.latency_total_ms,
        "boundaries_ms": list(result.boundaries_ms),
        "cumulative": list(aggregate.cumulative),
        "bucket_counts": list(result.bucket_counts),
        "range_ms": None if result.lower_ms is None else [result.lower_ms, result.upper_ms],
        "counts_only_range_ms": (None if result.counts_only_lower_ms is None
                                 else [result.counts_only_lower_ms,
                                       result.counts_only_upper_ms]),
        "consistency": {
            "issues": list(result.issues),
            "total_support_ms": [check.min_total_ms, check.max_total_ms],
            "total_feasible": check.total_feasible,
            "boundary_semantics": "inclusive_upper_bound_integer_ms",
            "domain_ms": [0, result.boundaries_ms[-1]],
        },
        "sources": sources,
    }

    if result.status == "empty":
        report["reason"] = ("empty_sample: no requests match the selection"
                            if not selected or aggregate.requests == 0
                            else "empty_sample: total request count is zero")
        report["rank_bucket"] = None
        report["endpoint_basis"] = None
        return report

    rank_bucket = check.supports[result.rank_bucket_index] if result.rank_bucket_index is not None else None
    rank_within = None
    if rank_bucket is not None and result.rank is not None:
        prefix_before = sum(s.count for s in check.supports[:rank_bucket.index])
        rank_within = result.rank - prefix_before
    report["rank_bucket"] = (None if rank_bucket is None else {
        "index": rank_bucket.index,
        "interval_ms": [rank_bucket.lower_ms, rank_bucket.upper_ms],
        "count": rank_bucket.count,
        "rank_within_bucket": rank_within,
    })

    if result.status == "ok":
        lower_basis = ("rank_bucket_lower_edge"
                       if result.lower_ms == rank_bucket.lower_ms
                       else "latency_total_constrained")
        upper_basis = ("rank_bucket_upper_edge"
                       if result.upper_ms == rank_bucket.upper_ms
                       else "latency_total_constrained")
        report["endpoint_basis"] = {
            "lower_ms": {"value_ms": result.lower_ms, "basis": lower_basis},
            "upper_ms": {"value_ms": result.upper_ms, "basis": upper_basis},
        }
        counts_width = rank_bucket.upper_ms - rank_bucket.lower_ms
        tight_width = result.upper_ms - result.lower_ms
        report["tightening"] = {
            "counts_only_width_ms": counts_width,
            "supported_width_ms": tight_width,
            "width_reduction_ms": counts_width - tight_width,
        }
    else:
        report["reason"] = ("inconsistent_public_statistics: no latency assignment "
                            "is compatible with the counts, boundaries and total")
        report["endpoint_basis"] = None
    return report


def sorting_quantile(latencies: Iterable[int], q: float) -> int | None:
    """Complete-request sorting reference: nearest-rank quantile of raw delays."""
    values = sorted(latencies)
    if not values:
        return None
    return values[rank_for_quantile(len(values), q) - 1]


def boundary_request_breakdown(latencies: Sequence[int],
                               boundaries: Sequence[int] = BOUNDARIES_MS) -> dict[str, Any]:
    """Count requests sitting exactly on each inclusive bucket boundary."""
    edge_set = set(int(edge) for edge in boundaries)
    per_edge = {int(edge): 0 for edge in boundaries}
    exact = 0
    for latency in latencies:
        latency = int(latency)
        if latency in edge_set:
            exact += 1
            per_edge[latency] += 1
    return {
        "exact_boundary_requests": exact,
        "per_boundary_ms": {str(edge): per_edge[int(edge)] for edge in boundaries},
    }


def crosscheck_with_requests(rows: Sequence[Snapshot], records: Sequence[Any],
                             q: float) -> dict[str, Any]:
    """Compare the histogram interval against the full sorted-request reference.

    Also verifies that the public aggregate reconstructed from the records
    matches the supplied rows and that the latency total and boundary requests
    are accounted for.  Used by the benchmark and the property tests.
    """
    from .provenance import materialize

    latencies = tuple(int(record.latency_ms) for record in records)
    report = quantile_report(rows, q)
    reference = sorting_quantile(latencies, q)
    reconstructed = merge(materialize(records))
    published = merge(tuple(rows))
    statistics_match = (
        reconstructed.requests == published.requests
        and reconstructed.latency_total_ms == published.latency_total_ms
        and tuple(reconstructed.cumulative) == tuple(published.cumulative)
    )
    interval = report["range_ms"]
    contained = (reference is not None and interval is not None
                 and interval[0] <= reference <= interval[1])
    return {
        "q": validate_quantile(q),
        "rank": report["rank"],
        "status": report["status"],
        "reference_ms": reference,
        "interval_ms": interval,
        "counts_only_range_ms": report["counts_only_range_ms"],
        "contained": bool(contained),
        "statistics_match": statistics_match,
        "latency_total_match": sum(latencies) == published.latency_total_ms,
        "boundary_requests": boundary_request_breakdown(latencies),
    }
