"""End-to-end checks for the unified paper and its independent variants."""

from collections import Counter, defaultdict
import tempfile
import unittest

from cc import core, horizon, prism, suite


class CompleteTests(unittest.TestCase):
    def test_catalog_and_original_questions(self):
        catalog = core.catalog()
        for profile, copies in (("complete", 1), ("repeat", 3)):
            info = catalog[profile]
            self.assertEqual(info["version"], "3.0.0")
            self.assertEqual(info["count"], 81 * copies)
            self.assertEqual(info["budget"], 498688 * copies)
            questions = core.cases(profile, 42)
            self.assertEqual(info["counts"], Counter(q["category"] for q in questions))
            self.assertEqual(set(info["dimensions"]), set(info["counts"]))
            self.assertEqual(len(info["dimensions"]), 11)
            self.assertEqual(info["max_chars"], max(q["input_chars"] for q in questions))

        for seed in (0, 42, 913, 9999999):
            with self.subTest(seed=seed):
                sources = (
                    suite.build("full", seed)
                    + suite.build("expert", seed)
                    + prism.build(seed)
                    + horizon.build(seed)
                    + suite.build("stress", seed)
                )
                original = {q["id"]: q for q in sources}
                bank = suite.build("complete", seed)
                self.assertEqual(len(bank), 81)
                self.assertEqual({q["id"] for q in bank}, set(original))
                for q in bank:
                    ref = original[q["id"]]
                    for field in ("category", "messages", "max_tokens", "expected"):
                        self.assertEqual(q[field], ref[field], q["id"])
                    self.assertTrue(suite.grade(q, suite.answer(ref))["pass"])

    def test_repeat_replays_actual_seeds_and_deduplicates(self):
        # prism_patterns is identical at seeds 246 and 247. Also exercise seed rollover.
        for seed in (246, 9999999):
            rows = core.cases("repeat", seed)
            self.assertEqual(len({q["id"] for q in rows}), 243)
            self.assertEqual(len({q["messages"][0]["content"] for q in rows}), 243)
            sources = {
                s: {q["id"]: q for q in core.cases("complete", s)}
                for s in {q["case_seed"] for q in rows}
            }
            forms = defaultdict(list)
            for q in rows:
                forms[q["template"]].append(q["form"])
                start = seed + q["form"] - 1
                self.assertIn(q["case_seed"], [(start + 3 * n) % 10000000 for n in range(60)])
                ref = sources[q["case_seed"]][q["template"]]
                self.assertEqual(q["messages"], ref["messages"])
                self.assertTrue(suite.grade(q, suite.answer(ref))["pass"])
            self.assertEqual(set(forms), set(sources[seed]))
            for group in forms.values():
                self.assertCountEqual(group, [1, 2, 3])

    def test_manual_only_and_offline_history(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        db = core.Engine(folder.name)
        self.addCleanup(db.close)
        local = db.save(dict(name="stub", model="id", base_url="http://127.0.0.1:1/v1"))
        for profile in ("complete", "repeat"):
            with self.assertRaises(ValueError):
                db.update(local["id"], "schedule", 60, profile)

        demo = db.save(dict(provider="demo", name="offline", model="demo", multiplier=2))
        for profile, count, version in (
            ("full", 20, "1.0.0"),
            ("expert", 40, "2.0.0"),
            ("complete", 81, "3.0.0"),
            ("repeat", 243, "3.0.0"),
        ):
            (rid,) = db.enqueue([demo["id"]], profile)
            self.assertTrue(db.process())
            run = db.detail(rid)
            self.assertEqual((run["version"], run["total"], run["counted"]), (version, count, count))
            self.assertEqual(run["notice"]["baseline_n"], 0)
            self.assertEqual(run["passed"], sum(i % 4 != 2 for i in range(count)))
            self.assertEqual(
                sum(q["max_tokens"] for q in run["items"]), core.catalog()[profile]["budget"] * 2
            )

        stats = run["breakdown"]
        self.assertEqual(stats["complete_groups"], 81)
        self.assertEqual([f["attempted"] for f in stats["forms"]], [81, 81, 81])
        hits = Counter(q["template"] for q in run["items"] if q["status"] == "pass")
        self.assertEqual(stats["stable"], sum(n == 3 for n in hits.values()))
        self.assertEqual(stats["mixed"], sum(n in (1, 2) for n in hits.values()))
