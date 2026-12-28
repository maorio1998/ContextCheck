import json
import unittest

from cc.regression import analyze


def run(score=100, latency=1500, status="pass"):
    return dict(
        score=score,
        latency_ms=latency,
        results=[
            dict(case_id="short", status=status, error_kind="timeout" if status == "error" else None),
            dict(case_id="long", status="pass"),
        ],
    )


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.history = [run() for _ in range(5)]

    def test_builds_reference_without_counting_current(self):
        for n in range(3):
            report = analyze(run(75), self.history[:n])
            self.assertEqual(report["level"], "learning")
            self.assertEqual(report["baseline_n"], n)
            self.assertIsNone(report["baseline_score"])
            self.assertIsNone(report["delta"])
        report = analyze(run(75), self.history[:3])
        self.assertEqual(report["baseline_score"], 100)
        self.assertEqual(report["delta"], -25)
        self.assertEqual(report["level"], "watch")

    def test_freezes_reference_after_sustained_drop(self):
        low = run(75, status="fail")
        for n in [1, 2, 1000]:
            report = analyze(low, self.history[:3] + [low] * n)
            self.assertEqual(report["baseline_n"], 3)
            self.assertEqual(report["baseline_score"], 100)
            self.assertEqual(report["level"], "alert")
            self.assertEqual(report["repeated"], ["score"])
        recovered = self.history + [low, low, run()]
        self.assertEqual(analyze(run(), recovered)["level"], "ok")
        self.assertEqual(analyze(low, recovered)["level"], "watch")

    def test_latency_has_relative_and_absolute_guardrails(self):
        history = [run(latency=100)] * 5
        self.assertEqual(analyze(run(latency=500), history)["level"], "ok")
        self.assertEqual(analyze(run(latency=2600), self.history)["level"], "ok")
        slow = run(latency=3000)
        self.assertEqual(analyze(slow, self.history)["level"], "watch")
        report = analyze(slow, self.history + [slow])
        self.assertEqual(report["level"], "alert")
        self.assertEqual(report["signals"], ["latency"])
        self.assertEqual(report["delta"], 0)
        self.assertEqual(analyze(run(75), self.history + [slow])["level"], "watch")

    def test_service_errors_are_separate_and_break_streaks(self):
        failure = run(0, 9000, "error")
        report = analyze(failure, self.history + [run(25)])
        self.assertEqual(report["level"], "error")
        self.assertIsNone(report["delta"])
        self.assertEqual(report["signals"], ["error"])
        self.assertEqual(analyze(run(25), self.history + [run(25), failure])["level"], "watch")

    def test_truncated_and_empty_are_distinct(self):
        capped = run(0, status="truncated")
        empty = run(0, status="empty")
        self.assertEqual(analyze(empty, [capped])["level"], "watch")
        self.assertEqual(analyze(empty, [empty])["level"], "alert")
        report = analyze(capped, self.history + [capped])
        self.assertEqual(report["level"], "alert")
        self.assertEqual(report["signals"], ["truncated"])
        self.assertIsNone(report["delta"])
        self.assertEqual(analyze(run(0), [capped, empty] * 3)["baseline_n"], 0)

    def test_noisy_history_and_single_outlier(self):
        noisy = [run(100), run(85), run(70)]
        self.assertEqual(analyze(run(60), noisy)["score_threshold"], 30)
        self.assertEqual(analyze(run(60), noisy)["level"], "ok")
        self.assertEqual(analyze(run(55), noisy)["level"], "watch")
        first_outlier = [run(0), run(), run()]
        self.assertEqual(analyze(run(90), first_outlier)["level"], "watch")

    def test_missing_data_is_not_a_zero(self):
        missing = [run(None), run(float("nan")), {}, dict(score=0, results=[])]
        for item in missing:
            report = analyze(item, self.history)
            self.assertEqual(report["level"], "learning")
            self.assertIsNone(report["delta"])
            json.dumps(report, allow_nan=False)
        self.assertEqual(analyze(run(), missing)["baseline_n"], 0)
        no_clock = analyze(run(), [run(latency=None)] * 4)
        self.assertIsNone(no_clock["baseline_latency_ms"])
        self.assertIn("计时", no_clock["detail"])

    def test_case_mismatch_and_order(self):
        other = run()
        other["results"][0]["case_id"] = "other"
        self.assertEqual(analyze(run(), [other] * 3)["baseline_n"], 0)
        reversed_run = run()
        reversed_run["results"].reverse()
        self.assertEqual(analyze(reversed_run, self.history)["level"], "ok")

    def test_constant_zero_is_measurable_without_claiming_good_performance(self):
        report = analyze(run(0), [run(0)] * 5)
        self.assertEqual(report["level"], "ok")
        self.assertEqual(report["baseline_score"], 0)
        self.assertEqual(report["delta"], 0)
