"""Isolated homepage export checks. No real model, database or private exports."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from cc import core, score_exports, suite


class ScoreExports(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.reader = score_exports.ExportReader(self.root)
        self.cases = core.cases("monitor", 0)
        self.base = dict(profile="monitor", version=core.version("monitor"), source="manual")

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf8")
        return path

    def manual(self):
        records = {q["id"]: {"answer": suite.answer(q)} for q in self.cases}
        return dict(self.base, model="test", seed=0, records=records)

    def api(self, ended=1):
        cfg = dict(name="test", model="test", seed=0, provider="openai", api_key="private")
        rows = [
            dict(case_id=q["id"], category=q["category"], case_seed=0, status="fail", score=0)
            for q in self.cases
        ]
        return dict(self.base, config=cfg, ended=ended, total=len(rows), items=rows, state="done")

    def test_manual_regrade_and_fingerprint(self):
        data = self.manual()
        first = self.cases[0]
        record = data["records"][first["id"]]
        record.update(status="pass", expected="private", answer="private")
        self.write("private.json", data)
        (row,) = self.reader.load()
        self.assertEqual(
            (row["origin"], row["passed"], row["counted"], row["score"]), ("manual", 3, 4, 75)
        )
        self.assertEqual(row["categories"][first["category"]], dict(n=1, score=0, passed=0))
        self.assertIsNone(row["multiplier"])
        self.assertNotIn("private", core.encode(row))
        with patch.object(core, "cases", side_effect=AssertionError("unexpected rebuild")):
            self.assertEqual(self.reader.load(), [row])
        record.update(answer=suite.answer(first), status="fail", extra="changed")
        self.write("private.json", data)
        (updated,) = self.reader.load()
        self.assertEqual(updated["passed"], 4)
        self.assertEqual(updated["key"], row["key"])

    def test_keep_latest_complete_per_config_and_origin(self):
        self.write("previous.json", self.api())
        current = self.api(2)
        current["items"][0].update(status="pass", score=1)
        self.write("session/run.json", current)
        self.write("manual.json", self.manual())
        partial = self.api(3)
        partial["items"][0].update(status="empty", score=None)
        self.write("new.json", partial)
        partial["config"]["multiplier"] = 2
        self.write("more/run.json", partial)
        rows = self.reader.load()
        self.assertNotIn("private", core.encode(rows))
        self.assertCountEqual(
            [(r["origin"], r["ended"], r["counted"], r["passed"]) for r in rows],
            [("manual", None, 4, 4), ("api", 2, 4, 1), ("api", 3, 3, 0)],
        )

    def test_truncation_counts_as_failed_question_in_latest_ranked_export(self):
        self.write("older.json", self.api())
        new = self.api(2)
        new["items"][0].update(status="pass", score=1)
        new["items"][1].update(status="truncated", score=None)
        self.write("new.json", new)
        (row,) = self.reader.load()
        self.assertEqual((row["ended"], row["score"], row["ranking_score"]), (2, 33.33, 25))
        self.assertEqual(row["breakdown"]["truncated"], 1)

    def test_configuration_identity_and_invalid_temperatures(self):
        data = self.manual()
        self.write("manual.json", data)
        for index, value in enumerate([None, 0, 0.0, 0.6, False, 3, float("nan"), [], {}]):
            self.write(f"{index}.json", dict(data, temperature=value))
        rows = self.reader.load()
        self.assertCountEqual([r["temperature"] for r in rows], [None, 0, 0.6])
        self.assertEqual(len({r["key"] for r in rows}), 3)
        for r in rows:
            self.assertRegex(r["key"], "^[a-f0-9]{64}$")
        core.encode(rows)

    def test_cache_tracks_directory_with_many_files_and_concurrent_readers(self):
        for index in range(65):
            self.write(f"{index}.json", dict(self.manual(), model=f"fixture-{index}"))
        with patch.object(score_exports, "_read", wraps=score_exports._read) as read:
            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(lambda _: self.reader.load(), range(4)))
            self.assertEqual([len(rows) for rows in results], [65] * 4)
            self.assertEqual(read.call_count, 65)
            (self.root / "0.json").unlink()
            self.write("1.json", dict(self.manual(), model="renamed"))
            names = {r["model"] for r in self.reader.load()}
            self.assertEqual(len(names), 64)
            self.assertNotIn("fixture-0", names)
            self.assertIn("renamed", names)
            self.assertEqual(read.call_count, 66)
            self.assertEqual(len(self.reader._cache), 64)

    def test_exported_id_is_safe_and_independent_of_cached_result(self):
        self.write("manual.json", dict(self.manual(), id=1))
        for index, value in enumerate([1, 2**53, 0, -1, True, "1", 2**53 + 1, None]):
            run = dict(self.api(), id=value)
            run["config"]["name"] = f"fixture-{index}"
            self.write(f"{index}.json", run)
        rows = self.reader.load()
        ids = {r["name"]: r.pop("exported_id") for r in rows}
        self.assertEqual(ids["fixture-0"], 1)
        self.assertEqual(ids["fixture-1"], 2**53)
        self.assertEqual(list(ids.values()).count(None), 7)
        self.assertEqual({r["name"]: r["exported_id"] for r in self.reader.load()}, ids)

    def test_reject_invalid_and_unrelated_files(self):
        api = self.api()
        manual = self.manual()
        for field, value in [
            ("case_seed", 2), ("category", "bad"), ("case_id", "other"),
            ("case_id", api["items"][1]["case_id"]), ("status", "running"),
        ]:
            item = dict(api["items"][0], **{field: value})
            self.write("bad-" + field + str(value) + ".json", dict(api, items=[item] + api["items"][1:]))
        self.write("empty.json", {})
        self.write("old.json", dict(manual, version="0"))
        self.write("unknown.json", dict(manual, profile="bad"))
        self.write("bool.json", dict(manual, seed=True))
        self.write("running.json", dict(api, state="running"))
        self.write("demo.json", dict(api, config=dict(api["config"], provider="demo")))
        self.write("deep/child/run.json", api)
        self.write("child/not-run.json", api)
        (self.root / "bad.json").write_bytes(b"{")
        self.assertEqual(self.reader.load(), [])
        self.write("large.json", manual)
        with patch.object(score_exports, "MAX_BYTES", 10):
            self.assertEqual(self.reader.load(), [])

    def test_ignore_linked_files_and_directories(self):
        path = self.write("not-scanned/nested/run.json", self.api())
        try:
            (self.root / "linked").symlink_to(path.parent, target_is_directory=True)
            (self.root / "file.json").symlink_to(path)
        except OSError:
            self.skipTest("symlink creation unavailable")
        self.assertEqual(self.reader.load(), [])
