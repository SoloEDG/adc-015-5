import json
import subprocess
import sys
import unittest
from itertools import product
from pathlib import Path

from adc015.provenance import RequestRecord, materialize
from adc015.quantile import (boundary_request_breakdown, bucket_supports,
                              crosscheck_with_requests, evaluate_histogram,
                              quantile_range, quantile_report,
                              rank_for_quantile, sorting_quantile,
                              validate_quantile)
from adc015.snapshots import BOUNDARIES_MS, Snapshot, samples

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RankAndValidationTests(unittest.TestCase):
    def test_nearest_rank_convention(self):
        self.assertEqual(rank_for_quantile(51, 0.5), 26)
        self.assertEqual(rank_for_quantile(10, 0.5), 5)
        self.assertEqual(rank_for_quantile(57, 0.5), 29)
        self.assertEqual(rank_for_quantile(51, 0.99), 51)
        self.assertEqual(rank_for_quantile(10, 0.0), 1)
        self.assertEqual(rank_for_quantile(10, 1.0), 10)
        self.assertEqual(rank_for_quantile(0, 0.5), 0)

    def test_quantile_must_be_in_unit_interval(self):
        for bad in (-0.01, 1.01, 1.5, float("nan"), float("inf"), "0.5", None):
            with self.assertRaises(ValueError):
                validate_quantile(bad)
        self.assertEqual(validate_quantile(0.5), 0.5)
        self.assertEqual(validate_quantile(1), 1.0)


class BoundaryAndTotalPinningTests(unittest.TestCase):
    """Exact boundary requests plus the total can pin a quantile to one ms."""

    def test_single_request_at_each_boundary(self):
        cases = [
            (0, (1, 1, 1, 1), 0, (0, 0)),
            (10, (1, 1, 1, 1), 10, (10, 10)),
            (11, (0, 1, 1, 1), 11, (11, 11)),
            (30, (0, 1, 1, 1), 30, (30, 30)),
            (31, (0, 0, 1, 1), 31, (31, 31)),
            (100, (0, 0, 1, 1), 100, (100, 100)),
            (101, (0, 0, 0, 1), 101, (101, 101)),
            (1000, (0, 0, 0, 1), 1000, (1000, 1000)),
        ]
        for latency, cumulative, total, expected in cases:
            with self.subTest(latency=latency):
                result = evaluate_histogram(1, total, cumulative, 0.5)
                self.assertEqual(result.status, "ok")
                self.assertEqual((result.lower_ms, result.upper_ms), expected)

    def test_same_histogram_different_total_tells_different_story(self):
        # One request in bucket (10, 30]: cumulative is identical for 11 and 30.
        at_eleven = quantile_report(
            (Snapshot("n", "w", 1, 11, (0, 1, 1, 1)),), 0.5)
        at_thirty = quantile_report(
            (Snapshot("n", "w", 1, 30, (0, 1, 1, 1)),), 0.5)
        self.assertEqual(at_eleven["range_ms"], [11, 11])
        self.assertEqual(at_thirty["range_ms"], [30, 30])
        # The counts-only bucket interval is the wide midpoint-free answer.
        self.assertEqual(at_eleven["counts_only_range_ms"], [11, 30])

    def test_boundary_breakdown_matches_inclusive_convention(self):
        records = (
            RequestRecord("a", "n", "w", 0, 0, 10),
            RequestRecord("b", "n", "w", 0, 0, 30),
            RequestRecord("c", "n", "w", 0, 0, 1000),
            RequestRecord("d", "n", "w", 0, 0, 42),
        )
        rows = materialize(records)
        self.assertEqual(rows[0].cumulative, (1, 2, 3, 4))
        breakdown = boundary_request_breakdown((r.latency_ms for r in records))
        self.assertEqual(breakdown["exact_boundary_requests"], 3)
        self.assertEqual(breakdown["per_boundary_ms"],
                         {"10": 1, "30": 1, "100": 0, "1000": 1})


class DefaultDatasetTests(unittest.TestCase):
    def test_default_median_range_is_tight_and_total_constrained(self):
        report = quantile_report(samples(), 0.5)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["rank"], 26)
        self.assertEqual(report["requests"], 51)
        self.assertEqual(report["bucket_counts"], [11, 23, 9, 8])
        # Counts alone only locate the rank in bucket [11, 30]; the tight total
        # (1470 vs support minimum 1340) cuts the upper endpoint to 25.
        self.assertEqual(report["counts_only_range_ms"], [11, 30])
        self.assertEqual(report["range_ms"], [11, 25])
        self.assertEqual(report["rank_bucket"]["rank_within_bucket"], 15)
        self.assertEqual(report["endpoint_basis"]["upper_ms"]["basis"],
                         "latency_total_constrained")
        self.assertEqual(report["tightening"]["width_reduction_ms"], 5)
        # The six contributing node-window rows and their counts are exposed.
        self.assertEqual([(s["node"], s["window"]) for s in report["sources"]],
                         [("north", "09:00"), ("south", "09:00"),
                          ("west", "09:00"), ("north", "09:05"),
                          ("south", "09:05"), ("west", "09:05")])

    def test_extreme_quantiles_on_default(self):
        minimum = quantile_range(samples(), 0.0)
        maximum = quantile_range(samples(), 1.0)
        self.assertEqual((minimum.lower_ms, minimum.upper_ms), (0, 10))
        self.assertEqual((maximum.lower_ms, maximum.upper_ms), (101, 231))

    def test_selection_keeps_window_identity_and_dependencies(self):
        report = quantile_report(samples(), 0.5, node="north", window="09:05")
        self.assertEqual(report["selection"]["rows"], 1)
        self.assertEqual(report["sources"][0]["node"], "north")
        self.assertEqual(report["sources"][0]["window"], "09:05")
        self.assertEqual(report["requests"], 11)
        self.assertEqual(report["status"], "ok")


class EmptyAndInconsistentTests(unittest.TestCase):
    def test_no_rows_is_explicit_empty(self):
        report = quantile_report((), 0.5)
        self.assertEqual(report["status"], "empty")
        self.assertIsNone(report["range_ms"])
        self.assertIsNone(report["rank"])
        self.assertIn("empty_sample", report["reason"])
        self.assertEqual(report["sources"], [])

    def test_zero_request_snapshot_is_empty(self):
        report = quantile_report(
            (Snapshot("a", "w", 0, 0, (0, 0, 0, 0)),), 0.95)
        self.assertEqual(report["status"], "empty")
        self.assertIsNone(report["range_ms"])

    def test_decreasing_cumulative_is_inconsistent(self):
        report = quantile_report(samples(), 0.5, node="south", window="09:05")
        self.assertEqual(report["status"], "inconsistent")
        self.assertIsNone(report["range_ms"])
        self.assertIn("cumulative count decreased", report["consistency"]["issues"])
        self.assertIn("inconsistent_public_statistics", report["reason"])

    def test_latency_total_outside_bucket_support_is_inconsistent(self):
        bad = Snapshot("a", "later", 5, 45, (1, 3, 5, 5))
        result = evaluate_histogram(bad.requests, bad.latency_total_ms,
                                    bad.cumulative, 0.5)
        self.assertEqual(result.status, "inconsistent")
        self.assertIsNone(result.lower_ms)
        self.assertIn("latency total outside bucket support", result.issues)
        report = quantile_report((bad,), 0.5)
        self.assertEqual(report["consistency"]["total_support_ms"], [84, 270])
        self.assertFalse(report["consistency"]["total_feasible"])

    def test_negative_total_is_rejected(self):
        result = evaluate_histogram(1, -1, (1, 1, 1, 1), 0.5)
        self.assertEqual(result.status, "inconsistent")
        self.assertIn("negative total", result.issues)


class SoundnessAgainstRawSortTests(unittest.TestCase):
    def _records(self, seed, count):
        rng = __import__("random").Random(seed)
        palette = (0, 3, 10, 11, 20, 30, 31, 42, 100, 101, 120, 500, 999, 1000)
        records = []
        for i in range(count):
            latency = palette[i % len(palette)] if i % 4 == 0 else rng.choice(palette)
            records.append(RequestRecord(f"r{seed}-{i}", f"n{i % 7}",
                                         f"w{i % 5}", i, i + 1, latency))
        return tuple(records)

    def test_every_sorted_reference_quantile_is_contained(self):
        for seed, count in ((1, 1), (2, 37), (3, 200), (4, 900)):
            records = self._records(seed, count)
            rows = materialize(records)
            for q in (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0):
                with self.subTest(seed=seed, count=count, q=q):
                    check = crosscheck_with_requests(rows, records, q)
                    self.assertTrue(check["statistics_match"])
                    self.assertTrue(check["latency_total_match"])
                    self.assertTrue(check["contained"],
                                    msg=f"q={q} ref={check['reference_ms']} "
                                        f"interval={check['interval_ms']}")
                    ref = sorting_quantile(tuple(r.latency_ms for r in records), q)
                    self.assertEqual(check["reference_ms"], ref)

    def test_two_distributions_same_histogram_are_both_bracketed(self):
        # Identical cumulative counts; within-bucket placement differs.
        low = tuple(RequestRecord(f"l{i}", "n", "w", i, i, lat)
                    for i, lat in enumerate((0, 1, 11, 12, 13, 14, 15, 16, 17, 18)))
        high = tuple(RequestRecord(f"h{i}", "n", "w", i, i, lat)
                     for i, lat in enumerate((10, 10, 20, 21, 22, 23, 24, 25, 26, 30)))
        low_rows = materialize(low)
        high_rows = materialize(high)
        self.assertEqual(low_rows[0].cumulative, high_rows[0].cumulative)
        low_report = quantile_report(low_rows, 0.5)
        high_report = quantile_report(high_rows, 0.5)
        low_ref = sorting_quantile([r.latency_ms for r in low], 0.5)
        high_ref = sorting_quantile([r.latency_ms for r in high], 0.5)
        self.assertTrue(low_report["range_ms"][0] <= low_ref <= low_report["range_ms"][1])
        self.assertTrue(high_report["range_ms"][0] <= high_ref <= high_report["range_ms"][1])
        # A bucket-midpoint point estimate ((11+30)/2 = 20.5) would miss the
        # low distribution's median and collapse the two apart.
        self.assertNotEqual(low_ref, high_ref)
        self.assertEqual(low_report["counts_only_range_ms"], [11, 30])


class ExhaustiveIntervalExactnessTests(unittest.TestCase):
    """Compare the solver with brute-force enumeration on tiny histograms."""

    def test_endpoints_match_all_assignments(self):
        rng = __import__("random").Random(98765)
        trials = 0
        for _ in range(80):
            domain_max = rng.choice((3, 4, 5))
            edge_count = rng.randint(1, 3)
            edges = sorted(rng.sample(range(1, domain_max + 1), edge_count))
            if edges[-1] != domain_max:
                edges[-1] = domain_max
                edges = tuple(sorted(set(edges)))
            else:
                edges = tuple(edges)
            counts = tuple(rng.randint(0, 3) for _ in edges)
            if sum(counts) == 0:
                continue
            cumulative = []
            running = 0
            for count in counts:
                running += count
                cumulative.append(running)
            supports = bucket_supports(cumulative, edges)
            # Enumerate every per-bucket integer tuple, then flatten.
            bucket_choices = [
                list(product(range(s.lower_ms, s.upper_ms + 1), repeat=s.count))
                for s in supports
            ]
            for q in (0.0, 0.5, 1.0):
                rank = rank_for_quantile(cumulative[-1], q)
                by_total: dict[int, list[int]] = {}
                for combo in product(*bucket_choices):
                    values = [v for bucket in combo for v in bucket]
                    total = sum(values)
                    ordered = sorted(values)
                    by_total.setdefault(total, []).append(ordered[rank - 1])
                for total, rank_values in by_total.items():
                    result = evaluate_histogram(
                        cumulative[-1], total, cumulative, q, boundaries=edges)
                    self.assertEqual(result.status, "ok", msg=(edges, cumulative, total))
                    expected_lo = min(rank_values)
                    expected_hi = max(rank_values)
                    self.assertEqual(
                        (result.lower_ms, result.upper_ms),
                        (expected_lo, expected_hi),
                        msg=f"edges={edges} cum={cumulative} T={total} q={q}")
                    trials += 1
        self.assertGreater(trials, 100)


class CliTests(unittest.TestCase):
    def test_cli_quantile_report(self):
        command = [sys.executable, "-m", "adc015", "--quantile", "0.5"]
        output = json.loads(subprocess.run(command, capture_output=True, text=True,
                                           cwd=PROJECT_ROOT, check=True).stdout)
        self.assertEqual(output["status"], "ok")
        self.assertEqual(output["range_ms"], [11, 25])
        self.assertEqual(output["rank"], 26)
        self.assertEqual(len(output["sources"]), 6)
        self.assertIn("consistency", output)

    def test_cli_empty_and_inconsistent(self):
        empty = json.loads(subprocess.run(
            [sys.executable, "-m", "adc015", "--quantile", "0.5", "--node", "ghost"],
            capture_output=True, text=True, cwd=PROJECT_ROOT, check=True).stdout)
        self.assertEqual(empty["status"], "empty")
        self.assertIsNone(empty["range_ms"])

        bad = subprocess.run(
            [sys.executable, "-m", "adc015", "--quantile", "0.5",
             "--node", "south", "--window", "09:05"],
            capture_output=True, text=True, cwd=PROJECT_ROOT, check=True)
        inconsistent = json.loads(bad.stdout)
        self.assertEqual(inconsistent["status"], "inconsistent")
        self.assertIsNone(inconsistent["range_ms"])

    def test_cli_rejects_bad_quantile(self):
        for value in ("1.5", "abc"):
            completed = subprocess.run(
                [sys.executable, "-m", "adc015", "--quantile", value],
                capture_output=True, text=True, cwd=PROJECT_ROOT)
            self.assertNotEqual(completed.returncode, 0)

    def test_bench_smoke_reports_comparison_and_budget(self):
        env = {**__import__("os").environ,
               "ADC015_BENCH_RECORDS": "600", "ADC015_BENCH_RUNS": "3"}
        completed = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "bench_quantile.py")],
            capture_output=True, text=True, cwd=PROJECT_ROOT, env=env, check=True)
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["all_reference_quantiles_contained"])
        self.assertTrue(payload["comparison"]["within_state_budget"])
        self.assertLess(payload["comparison"]["histogram_estimated_state_bytes"],
                        payload["comparison"]["raw_request_details_bytes"])
        self.assertIn("histogram_core", payload)
        self.assertIn("sort_reference", payload)
        self.assertEqual(len(payload["quantile_checks"]), 10)


if __name__ == "__main__":
    unittest.main()
