"""Offline contract tests, including independent checks of generated reference answers."""

import itertools
import json
import re
import unittest

from cc import suite


def prompt(case):
    return case["messages"][0]["content"]


def bank(seed):
    return {case["id"]: case for case in suite.build("full", seed)}


class Profiles(unittest.TestCase):
    def test_sizes_defaults_and_invalid(self):
        self.assertEqual(suite.build(), suite.build("quick", 42))
        with self.assertRaises(ValueError):
            suite.build("autopilot")
        for profile, size in (("monitor", 4), ("quick", 12), ("full", 20), ("stress", 4)):
            cases = suite.build(profile)
            self.assertEqual(size, len(cases))
            self.assertEqual(size, len({item["id"] for item in cases}))
            self.assertEqual(cases, json.loads(json.dumps(cases)))

    def test_fixed_and_rotated_seeds(self):
        fixed = suite.build("full", 7)
        self.assertEqual(fixed, suite.build("full", 7))
        self.assertEqual(suite.build("monitor", 7), fixed[:4])
        self.assertEqual(suite.build("quick", 7), fixed[:12])
        self.assertEqual(set(suite.CATEGORIES), {c["category"] for c in fixed[:12]})
        rotated = suite.build("full", 8)
        self.assertNotEqual(fixed, rotated)
        self.assertEqual([c["id"] for c in fixed], [c["id"] for c in rotated])

    def test_contract_and_answer_roundtrip(self):
        for case in suite.build("full") + suite.build("stress"):
            with self.subTest(case=case["id"]):
                self.assertIn(case["category"], suite.CATEGORIES)
                self.assertEqual([m["role"] for m in case["messages"]], ["user"])
                self.assertEqual(case["input_chars"], len(prompt(case)))
                self.assertGreaterEqual(case["max_tokens"], 1024)
                grade = suite.grade(case, suite.answer(case))
                self.assertTrue(grade["pass"])
                self.assertEqual(grade["score"], 1.0)
                for bad in (None, "  ", "?", "答案：" + suite.answer(case)):
                    grade = suite.grade(case, bad)
                    self.assertFalse(grade["pass"])
                    self.assertEqual(grade["score"], 0.0)
                    self.assertTrue(grade["detail"])


class Grading(unittest.TestCase):
    def setUp(self):
        self.cases = bank(42)

    def test_no_json_repair_or_coercion(self):
        case = self.cases["ticket"]
        good = suite.answer(case)
        reordered = dict(reversed(list(case["expected"].items())))
        self.assertTrue(suite.grade(case, "\n" + json.dumps(reordered) + "  ")["pass"])
        for bad in [
            "```json\n" + good + "\n```",
            good + good,
            good[:-1] + ',"count":6}',
            good[:-1] + ',"other":1}',
            json.dumps(dict(reordered, urgent=int(reordered["urgent"]))),
            json.dumps(dict(reordered, count=float(reordered["count"]))),
            json.dumps(dict(reordered, count=str(reordered["count"]))),
            json.dumps(dict(reordered, count=float("nan"))),
            "[" * 2000,
        ]:
            self.assertFalse(suite.grade(case, bad)["pass"])

    def test_array_order_and_nested_types(self):
        case = self.cases["rank"]
        rows = case["expected"]
        for bad in (rows[::-1], rows[:1], [dict(rows[0], qty=False), rows[1]]):
            self.assertFalse(suite.grade(case, json.dumps(bad))["pass"])

    def test_integer_format(self):
        case = self.cases["invoice"]
        good = suite.answer(case)
        self.assertTrue(suite.grade(case, "  " + good + "\n")["pass"])
        for bad in (good + ".0", good + "元", "0" + good, json.dumps(good)):
            self.assertFalse(suite.grade(case, bad)["pass"])


class IndependentChecks(unittest.TestCase):
    def test_chain_paths_and_depths(self):
        ladder = suite.build("stress")
        self.assertEqual([c["input_chars"] for c in ladder], [4250, 32922, 131226, 358554])
        for case in ladder:
            self.assertEqual(case["expected"], ladder[0]["expected"])
            text = prompt(case)
            records = re.findall(r"^(K\d+) -> (K\d+) seal=(R\d+)$", text, re.M)
            nodes = {src: (dst, seal, i) for i, (src, dst, seal) in enumerate(records)}
            self.assertEqual(len(nodes), len(records))
            node = re.search(r"从 (K\d+) 开始", text).group(1)
            for expected, fraction in zip(case["expected"], (0.07, 0.52, 0.93)):
                node, seal, row = nodes[node]
                self.assertEqual(seal, expected)
                self.assertEqual(text.count(seal), 1)
                self.assertEqual(row, int(len(records) * fraction))

    def test_truth_and_seating_unique(self):
        for seed in range(10):
            cases = bank(seed)
            truth = cases["truth"]
            claims = re.findall(r"(不?)在 ([ABCD]) 号柜", prompt(truth))
            winners = [p for p in "ABCD" if sum((p == q) != bool(neg) for neg, q in claims) == 4]
            self.assertEqual(winners, [truth["expected"]])
            seats = cases["seating"]
            left = re.findall(r"(\w) 在 (\w) 左侧", prompt(seats))
            gaps = re.findall(r"(\w) 与 (\w) 中间有 (\d) 人", prompt(seats))
            winners = [
                "".join(p)
                for p in itertools.permutations("ABCDEF")
                if all(p.index(a) < p.index(b) for a, b in left)
                and all(abs(p.index(a) - p.index(b)) == int(d) + 1 for a, b, d in gaps)
            ]
            self.assertEqual(winners, [seats["expected"]])

    def test_combinatorics_and_revision_order(self):
        for seed in range(8):
            cases = bank(seed)
            selection = cases["selection"]
            cards = json.loads(re.search(r"\[.*?\]", prompt(selection)).group())
            bound = int(re.search(r"不小于 (\d+)", prompt(selection)).group(1))
            totals = map(sum, itertools.combinations(cards, 3))
            self.assertEqual(selection["expected"], sum(t >= bound and t % 2 == 0 for t in totals))
            rev = cases["revision"]
            for site, expected in rev["expected"].items():
                records = re.findall(rf"site={site} rev=(\d+) qty=(\d+)", prompt(rev))
                latest = max((int(v), int(q)) for v, q in records)
                self.assertEqual(latest[1], expected)


if __name__ == "__main__":
    unittest.main()
