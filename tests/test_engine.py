"""Offline integration coverage with a private SQLite directory and a fake clock."""

import io
import os
from http.client import HTTPMessage
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import app
from cc import core


KEY = "unit-test-only-secret-0807"
ENV = "CONTEXT_CHECK_TEST_API_KEY"
LOCAL = {"name": "Stub", "provider": "openai", "model": "unit", "base_url": "http://127.0.0.1:1/v1"}
DEMO = {"name": "Offline", "provider": "demo", "model": "demo"}


def response(text="wrong", reason="stop"):
    return dict(
        text=text,
        finish_reason=reason,
        latency_ms=1250,
        first_ms=780,
        prompt_tokens=100,
        completion_tokens=50,
        cached_tokens=0,
    )


class EngineTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        timer = patch.object(core, "now", return_value=1_800_000_000)
        self.clock = timer.start()
        self.addCleanup(timer.stop)
        adapter = patch.object(core.providers, "call", return_value=response())
        self.call = adapter.start()
        self.addCleanup(adapter.stop)
        self.engine = core.Engine(self.path)
        self.addCleanup(lambda: self.engine.close())

    def restart(self):
        self.engine.close()
        self.engine = core.Engine(self.path)

    def tick(self, seconds):
        self.clock.return_value += seconds
        self.engine.schedule()

    def complete(self, mid, profile="monitor"):
        (rid,) = self.engine.enqueue([mid], profile)
        self.assertTrue(self.engine.process())
        run = self.engine.detail(rid)
        self.assertEqual(run["state"], "done")
        return run

    def fill_recent_window(self, rid):
        # Move existing runs out of the 250-row window without generating more answers.
        with self.engine.db:
            self.engine.db.executemany(
                "INSERT INTO runs(model_id,epoch,profile,version,snapshot,source,state,created,total) "
                "SELECT model_id,epoch,profile,version,snapshot,source,'cancelled',created,total "
                "FROM runs WHERE id=?",
                [(rid,)] * 250,
            )

    def test_ranking_history_prefers_latest_eligible_run_per_model_and_paper(self):
        mid = self.engine.save(LOCAL)["id"]
        demo = self.engine.save(DEMO)["id"]
        self.complete(mid)
        self.assertEqual(self.complete(mid)["ranking_score"], 0)
        answer = core.suite.answer(core.cases("monitor", 42)[0])
        self.call.side_effect = [response(answer)] + [response(reason="length")] * 3
        best = self.complete(mid)
        self.assertEqual((best["ranking_score"], best["score"]), (25, 100))
        self.call.side_effect = None
        self.call.return_value = response(reason="length")
        all_cutoff = self.complete(mid, "full")
        self.assertEqual(all_cutoff["ranking_score"], 0)
        self.call.return_value = response("")
        self.complete(mid, "quick")
        partial = self.complete(mid, "quick")
        offline = self.complete(demo, "complete")
        self.assertEqual(self.engine.state()["ranking_history"], [])
        self.fill_recent_window(offline["id"])

        state = self.engine.state()
        self.assertEqual(len(state["runs"]), 250)
        expected = [r["id"] for r in (offline, partial, all_cutoff, best)]
        self.assertEqual([r["id"] for r in state["ranking_history"]], expected)
        for r in state["ranking_history"]:
            self.assertNotIn("results", r)
            self.assertNotIn("items", r)
        with patch.object(self.engine, "unpack", wraps=self.engine.unpack) as unpack:
            self.assertEqual(self.engine.state(), state)
            self.assertEqual(unpack.call_count, 250)

        # A recent partial run supersedes only an older partial, never a complete run.
        self.complete(mid)
        latest = self.complete(mid, "quick")
        history = self.engine.state()["ranking_history"]
        self.assertEqual([r["id"] for r in history], [offline["id"], all_cutoff["id"], best["id"]])
        self.fill_recent_window(latest["id"])
        history = self.engine.state()["ranking_history"]
        self.assertEqual([r["id"] for r in history], [latest["id"], offline["id"], all_cutoff["id"], best["id"]])
        self.call.return_value = response()
        self.complete(mid)
        self.assertNotIn(best["id"], [r["id"] for r in self.engine.state()["ranking_history"]])

    def test_ranking_history_ignores_obsolete_or_unmatched_runs(self):
        first = self.engine.save(LOCAL)["id"]
        second = self.engine.save(DEMO)["id"]
        old = self.complete(first)
        offline = self.complete(second)
        stale = self.complete(first, "quick")
        other_seed = self.complete(first, "full")
        with self.engine.db:
            self.engine.db.execute("UPDATE runs SET version='old' WHERE id=?", (stale["id"],))
            self.engine.db.execute(
                "UPDATE runs SET snapshot=? WHERE id=?",
                (core.encode(dict(other_seed["config"], seed=913)), other_seed["id"]),
            )
        self.fill_recent_window(old["id"])
        history = self.engine.state()["ranking_history"]
        self.assertEqual([r["id"] for r in history], [offline["id"], old["id"]])
        self.engine.update(first, "reset")
        self.engine.update(second, "archive")
        self.assertEqual(self.engine.state()["ranking_history"], [])

    def test_homepage_ignores_exports_of_local_history(self):
        mid = self.engine.save(LOCAL)["id"]
        initial = self.complete(mid)
        (self.path / "saved.json").write_text(core.encode(initial), encoding="utf8")
        latest = self.complete(mid)
        self.fill_recent_window(latest["id"])
        other = dict(initial, config=dict(initial["config"], name="External", model="other"))
        (self.path / "another.json").write_text(core.encode(other), encoding="utf8")
        state = self.engine.state()
        self.assertEqual([r["id"] for r in state["ranking_history"]], [latest["id"]])
        (entry,) = state["score_exports"]
        self.assertEqual((entry["model"], entry["score"]), ("other", 0))
        for field in ("items", "config", "results", "text", "expected"):
            self.assertNotIn(field, entry)
        self.engine.update(mid, "archive")
        self.assertEqual(self.engine.state()["score_exports"], [entry])

    def test_demo_and_reset_preserve_past_runs(self):
        mid = self.engine.save(DEMO)["id"]
        with self.assertRaises(ValueError):
            self.engine.update(mid, "schedule", 60)
        runs = [self.complete(mid) for _ in range(4)]
        last = runs[-1]
        self.assertEqual(last["passed"], last["total"] - 1)
        self.assertEqual(last["progress"], last["total"])
        self.assertIsNone(last["latency_ms"])
        self.assertEqual(last["notice"]["baseline_n"], 3)
        self.assertEqual(self.complete(mid, "quick")["notice"]["baseline_n"], 0)
        self.engine.update(mid, "reset")
        fresh = self.complete(mid)
        self.assertEqual(fresh["epoch"], last["epoch"] + 1)
        self.assertEqual(fresh["notice"]["baseline_n"], 0)
        self.assertEqual(self.engine.detail(last["id"])["notice"], last["notice"])
        self.call.assert_not_called()

    def test_timer_only_when_due_and_no_duplicates(self):
        mid = self.engine.save(LOCAL)["id"]
        with self.assertRaises(ValueError):
            self.engine.update(mid, "schedule", 4)
        self.engine.update(mid, "schedule", 60)
        self.tick(3599)
        self.assertFalse(self.engine.process())
        self.tick(1)
        self.tick(3600)  # still queued
        self.assertTrue(self.engine.process())
        self.assertFalse(self.engine.process())
        (run,) = self.engine.state()["runs"]
        self.assertEqual((run["source"], run["profile"]), ("timer", "monitor"))
        self.assertEqual(self.call.call_count, run["total"])
        self.assertEqual(self.engine.model(mid)["next_at"], self.clock() + 3600)

    def test_disabling_timer_cancels_pending_timer_but_not_manual_run(self):
        mid = self.engine.save(LOCAL)["id"]
        self.engine.update(mid, "schedule", 5)
        self.tick(300)
        self.engine.update(mid, "schedule", 0)
        self.tick(300)
        self.assertFalse(self.engine.process())
        self.assertEqual(self.engine.state()["runs"][0]["state"], "cancelled")
        self.call.assert_not_called()
        self.engine.update(mid, "schedule", 5)
        (rid,) = self.engine.enqueue([mid], "monitor")
        self.engine.update(mid, "schedule", 0)
        self.assertTrue(self.engine.process())
        self.assertEqual(self.engine.detail(rid)["state"], "done")

    def test_restart_marks_pending_interrupted_and_coalesces_missed_checks(self):
        mid = self.engine.save(LOCAL)["id"]
        self.engine.update(mid, "schedule", 60)
        (rid,) = self.engine.enqueue([mid], "monitor")
        self.clock.return_value += 9 * 3600 + 30
        self.restart()
        self.assertEqual(self.engine.detail(rid)["state"], "interrupted")
        self.tick(0)
        self.assertTrue(self.engine.process())
        self.tick(0)
        self.assertFalse(self.engine.process())
        newest, old = self.engine.state()["runs"]
        self.assertEqual((newest["source"], newest["state"]), ("timer", "done"))
        self.assertEqual(old["id"], rid)
        self.assertEqual(self.engine.model(mid)["next_at"], self.clock() + 3600)
        self.tick(3600)
        self.assertTrue(self.engine.process())

    def test_renaming_keeps_cohort_but_seed_change_pauses_timer(self):
        mid = self.engine.save(LOCAL)["id"]
        self.engine.update(mid, "schedule", 60)
        renamed = self.engine.save(dict(LOCAL, id=mid, name="Renamed"))
        self.assertEqual((renamed["epoch"], renamed["interval_min"]), (1, 60))
        different = self.engine.save(dict(LOCAL, id=mid, seed=7))
        self.assertEqual((different["epoch"], different["interval_min"]), (2, 0))
        self.assertIsNone(different["next_at"])

    def test_queue_is_atomic_and_cancel_blocks_all_calls(self):
        a = self.engine.save(LOCAL)["id"]
        b = self.engine.save(dict(LOCAL, seed=43))["id"]
        for ids in ([a, b], [a, a]):
            with self.assertRaises(ValueError):
                self.engine.enqueue(ids, "monitor")
        self.assertFalse(self.engine.process())
        (rid,) = self.engine.enqueue([a], "monitor")
        with self.assertRaises(ValueError):
            self.engine.update(a, "archive")
        self.engine.cancel(rid)
        self.assertFalse(self.engine.process())
        self.assertEqual(self.engine.detail(rid)["state"], "cancelled")
        self.call.assert_not_called()

    def test_in_flight_cancellation_stops_after_current_question(self):
        mid = self.engine.save(LOCAL)["id"]
        (rid,) = self.engine.enqueue([mid], "monitor")

        def cancel(*args):
            self.engine.cancel(rid)
            return response()

        self.call.side_effect = cancel
        self.assertTrue(self.engine.process())
        run = self.engine.detail(rid)
        self.assertEqual((run["state"], run["progress"]), ("cancelled", 1))
        self.assertEqual(run["skipped"], run["total"] - 1)
        self.call.assert_called_once()

    def test_service_failures_stop_early_and_do_not_score(self):
        mid = self.engine.save(LOCAL)["id"]
        for kind, attempts in [("auth", 1), ("rate_limit", 1), ("timeout", 2), ("network", 2)]:
            with self.subTest(kind=kind):
                self.call.reset_mock()
                self.call.side_effect = core.providers.ProviderError(kind, "offline")
                run = self.complete(mid)
                self.assertEqual(self.call.call_count, attempts)
                self.assertEqual(run["skipped"], run["total"] - attempts)
                self.assertEqual(run["notice"]["level"], "error")
                self.assertIsNone(run["score"])
                self.assertIsNone(run["ranking_score"])

    def test_partial_service_results_do_not_inflate_baseline(self):
        mid = self.engine.save(LOCAL)["id"]
        first = core.cases("monitor", 42)[0]
        self.call.side_effect = [
            response(core.suite.answer(first)),
            response(reason="length"),
            response(""),
            response(),
        ]
        run = self.complete(mid)
        self.assertEqual([i["status"] for i in run["items"]], ["pass", "truncated", "empty", "fail"])
        self.assertEqual((run["counted"], run["score"], run["issues"]), (2, 50, 2))
        self.assertIsNone(run["ranking_score"])
        self.assertEqual((run["prompt_tokens"], run["completion_tokens"]), (400, 200))
        self.call.side_effect = None
        self.assertEqual(self.complete(mid)["notice"]["baseline_n"], 0)

    def assert_secret_absent(self, run):
        self.assertNotIn(KEY, core.encode([self.engine.state(), run]))
        for f in self.path.iterdir():
            if f.is_file():
                self.assertNotIn(KEY.encode(), f.read_bytes(), f.name)

    def test_session_key_memory_only_and_lost_after_restart(self):
        mid = self.engine.save(dict(LOCAL, api_key=KEY))["id"]
        with self.assertRaises(ValueError):
            self.engine.save(dict(LOCAL, id=mid, base_url="https://other.invalid/v1"))
        self.engine.save(dict(LOCAL, id=mid, name="Local"))
        run = self.complete(mid)
        self.assertEqual(self.call.call_args.args[0]["api_key"], KEY)
        self.assert_secret_absent(run)
        self.engine.update(mid, "schedule", 60)
        self.restart()
        self.tick(3600)
        self.assertFalse(self.engine.process())
        self.assertTrue(self.engine.model(mid)["missing"])
        with self.assertRaises(ValueError):
            self.engine.enqueue([mid], "monitor")
        self.assert_secret_absent(self.engine.detail(run["id"]))

    def test_environment_key_is_resolved_in_memory(self):
        with patch.dict(os.environ, {ENV: KEY}):
            mid = self.engine.save(dict(LOCAL, key_env=ENV))["id"]
            run = self.complete(mid)
            self.assertEqual(self.call.call_args.args[0]["api_key"], KEY)
            self.assert_secret_absent(run)
            del os.environ[ENV]
            self.assertTrue(self.engine.model(mid)["missing"])
            with self.assertRaises(ValueError):
                self.engine.update(mid, "schedule", 60)

    def test_http_write_checks_without_opening_a_socket(self):
        handler = object.__new__(app.Handler)
        handler.server = SimpleNamespace(engine=self.engine, server_port=8000)
        handler.headers = HTTPMessage()
        handler.headers["Host"] = "127.0.0.1:8000"
        handler.headers["Content-Type"] = "application/json"
        handler.command, handler.path = "POST", "/api/save"
        body = core.encode(DEMO).encode()
        handler.headers["Content-Length"] = str(len(body))
        handler.rfile = io.BytesIO(body)
        handler.send = Mock()
        handler.do_POST()
        self.assertEqual(handler.send.call_args.args[1], 403)
        handler.headers["X-Context-Check"] = "1"
        handler.headers["Origin"] = "https://other.invalid"
        handler.do_POST()
        self.assertEqual(handler.send.call_args.args[1], 403)
        self.assertFalse(self.engine.state()["models"])
        handler.headers.replace_header("Origin", "http://127.0.0.1:8000")
        handler.do_POST()
        self.assertEqual(self.engine.state()["models"][0]["name"], DEMO["name"])

    def test_missing_environment_key_at_execution_does_not_send_request(self):
        with patch.dict(os.environ, {ENV: KEY}):
            mid = self.engine.save(dict(LOCAL, key_env=ENV))["id"]
            (rid,) = self.engine.enqueue([mid], "monitor")
            del os.environ[ENV]
            self.engine.process()
            self.call.assert_not_called()
            self.assertEqual(self.engine.detail(rid)["notice"]["level"], "error")

    def test_adjustable_budget_and_scheduled_profile(self):
        mid = self.engine.save(dict(LOCAL, multiplier=2))["id"]
        with self.assertRaises(ValueError):
            self.engine.update(mid, "schedule", 60, "stress")
        self.engine.update(mid, "schedule", 60, "quick")
        self.tick(3600)
        self.engine.process()
        (r,) = self.engine.state()["runs"]
        self.assertEqual((r["total"], r["profile"]), (12, "quick"))
        self.assertEqual(self.call.call_args_list[0].args[2], 2048)
        self.assertEqual(r["config"]["multiplier"], 2)
        after = self.engine.save(dict(LOCAL, id=mid, multiplier=1))
        self.assertEqual(after["interval_min"], 0)
        self.assertGreater(after["epoch"], r["epoch"])
