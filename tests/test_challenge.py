"""Profile identity, version separation, fair reporting and offline grading."""

import json
import unittest
import tempfile
from cc import core, challenge, suite, providers


class ChallengeTests(unittest.TestCase):
    def test_old_streams_unchanged(self):
        self.assertEqual(core.version("quick"), "1.0.0")
        self.assertEqual(core.version("challenge"), "2.0.0")
        self.assertEqual(core.cases("challenge", 42), core.cases("expert", 42)[:12])
        self.assertEqual(len(set(q["id"] for q in core.cases("expert", 42))), 40)
        self.assertEqual(
            set(q["category"] for q in core.cases("challenge", 42)), set(challenge.CATEGORIES)
        )

    def test_three_seeds_and_templates(self):
        for seed in [42, 913, 9999999]:
            bank = core.cases("robust", seed)
            self.assertEqual(len(set(q["id"] for q in bank)), 120)
            self.assertEqual(len(set(q["template"] for q in bank)), 40)
            for i in range(40):
                group = bank[i::40]
                for j, q in enumerate(group):
                    self.assertEqual(q["messages"], challenge.form(q["case_seed"])[i]["messages"])
                    self.assertIn(q["case_seed"], [(seed + j + 3 * n) % 10000000 for n in range(60)])
                self.assertEqual(len({q["messages"][0]["content"] for q in group}), 3)
            for q in bank:
                self.assertTrue(suite.grade(q, suite.answer(q))["pass"])
                self.assertEqual(q, json.loads(json.dumps(q)))

    def test_realistic_results(self):
        items = [
            dict(case_id=str(i), template=str(i % 40), form=i // 40 + 1, status="pass")
            for i in range(120)
        ]
        items[41]["status"] = "error"
        items[43]["status"] = "truncated"
        for i in (4, 44, 84):
            items[i]["status"] = "fail"
        d = challenge.breakdown(items, 120)
        self.assertEqual(
            (d["stable"], d["mixed"], d["wrong"], d["truncated"], d["errors"]), (37, 2, 3, 1, 1)
        )
        self.assertEqual(challenge.breakdown(items[:82], 120)["complete_groups"], 2)

    def test_run_and_schedule(self):
        with tempfile.TemporaryDirectory() as d:
            db = core.Engine(d)
            try:
                m = db.save(dict(provider="demo", name="test", model="test"))
                (rid,) = db.enqueue([m["id"]], "robust")
                db.process()
                r = db.detail(rid)
                self.assertEqual(r["passed"], 90)
                self.assertEqual(r["breakdown"]["stable"], 30)
                mid = db.save(dict(name="model", model="id", base_url="http://127.0.0.1:8080/v1"))["id"]
                db.update(mid, "schedule", 60, "challenge")
                self.assertEqual(db.model(mid)["monitor_profile"], "challenge")
                with self.assertRaises(ValueError):
                    db.update(mid, "schedule", 60, "robust")
                changed = db.save(
                    dict(
                        id=mid,
                        name="model",
                        model="id",
                        base_url="http://127.0.0.1:8080/v1",
                        effort="high",
                    )
                )
                self.assertEqual((changed["epoch"], changed["interval_min"]), (2, 0))
            finally:
                db.close()

    def test_effort_and_identifier(self):
        for provider, key, want in [
            ("responses", "reasoning", {"effort": "high"}),
            ("openai", "reasoning_effort", "high"),
            ("anthropic", "output_config", {"effort": "high"}),
        ]:
            config = dict(
                model="test", base_url="https://example.invalid/v1", provider=provider, effort="high"
            )
            payload = json.loads(
                providers._request(config, [{"role": "user", "content": "test"}], 2048)[3]
            )
            self.assertEqual(payload[key], want)
            config.pop("effort")
            self.assertNotIn(key, json.loads(providers._request(config, [], 2048)[3]))
        wire = {
            "model": "actual-model",
            "choices": [dict(message={"content": "yes"}, finish_reason="stop")],
        }
        self.assertEqual(providers._parse("openai", wire)["reported_model"], "actual-model")
