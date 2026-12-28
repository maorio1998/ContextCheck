"""Recompute the operational answers from the visible prompt, without generator internals."""

from collections import defaultdict
from itertools import product
import re
import unittest

from cc import operations, suite


def rows(text, pattern):
    return re.findall("^" + pattern + "$", text, re.MULTILINE)


class OperationalCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.banks = [{c["id"]: c for c in operations.build(seed)} for seed in (0, 1, 42, 73, 9901)]

    def samples(self, suffix):
        for bank in self.banks:
            case = bank["ops_" + suffix]
            yield case["messages"][0]["content"], case["expected"]

    def test_contract(self):
        self.assertEqual(list(self.banks[2].values()), operations.build(42))
        for bank in self.banks:
            self.assertEqual(len(bank), 8)
            for cat in ("workflow", "context"):
                self.assertEqual(sum(c["category"] == cat for c in bank.values()), 4)
            for case in bank.values():
                self.assertEqual(case["input_chars"], len(case["messages"][0]["content"]))
                self.assertLess(case["input_chars"], 40000)
                self.assertTrue(suite.grade(case, suite.answer(case))["pass"])
                self.assertFalse(suite.grade(case, "[]")["pass"])

    def test_plan_by_fixed_point_relaxation(self):
        for text, answer in self.samples("deploy"):
            tools = rows(text, r"([A-P]) \S+ ([a-z]+) ([a-z]+) ([a-z-]+) (\d+)")
            self.assertEqual(len(tools), 16)
            best = {frozenset("d"): (0, 0, "")}
            while True:
                pending = best.copy()
                for facts, (cost, n, path) in best.items():
                    for key, req, adds, dels, fee in tools:
                        if facts.issuperset(req):
                            new = facts.difference(dels).union(adds)
                            pending[new] = min(
                                (cost + int(fee), n + 1, path + key), pending.get(new, (9999,))
                            )
                if best == pending:
                    break
                best = pending
            cost, n, plan = min(key for facts, key in best.items() if facts.issuperset("lrs"))
            self.assertEqual(answer, dict(plan=plan, cost=cost))

    def test_hold_as_movement_ledger(self):
        for text, answer in self.samples("holds"):
            total = int(re.search(r"初始共有 (\d+)", text)[1])
            free, sold, live, replay, codes = total, 0, {}, {}, ""
            for tick, key, op, slot, q, ttl in rows(text, r"(\d+) (\w) (\w+) (\w) (\d+) (\d+)"):
                tick, q, ttl = map(int, (tick, q, ttl))
                for name in list(live):
                    if live[name][1] <= tick:
                        free += live.pop(name)[0]
                if key not in replay:
                    replay[key] = "Y"
                    if op == "hold" and slot not in live and free >= q:
                        free -= q
                        live[slot] = [q, tick + ttl]
                    elif op == "take" and slot in live and live[slot][0] >= q:
                        sold += q
                        live[slot][0] -= q
                        if not live[slot][0]:
                            del live[slot]
                    elif op == "drop" and slot in live:
                        free += live.pop(slot)[0]
                    else:
                        replay[key] = "N"
                codes += replay[key]
                self.assertEqual(free + sold + sum(v[0] for v in live.values()), total)
            self.assertEqual(
                answer, dict(codes=codes, free=free, sold=sold, held={k: v[0] for k, v in live.items()})
            )

    def test_dispatch_with_minute_slots(self):
        for text, answer in self.samples("schedule"):
            down = [set(range(int(a), int(b))) for a, b in re.findall(r"\[(\d+), (\d+)\)", text)]
            tasks = rows(text, r"([A-H]) (\d) ([XY]) (\d) (\d) (\d)")
            free, family = [0, 0], ["X", "Y"]
            plan = []
            for tick in range(100):
                while tasks:
                    options = []
                    for j, arrival, kind, rank, left, right in tasks:
                        for k, minutes in enumerate([left, right]):
                            end = tick + int(minutes) + 2 * (family[k] != kind)
                            if (
                                free[k] <= tick
                                and int(arrival) <= tick
                                and not down[k].intersection(range(tick, end))
                            ):
                                options.append((rank, end, j, k, kind))
                    if not options:
                        break
                    _, end, j, k, kind = min(options)
                    free[k], family[k] = end, kind
                    tasks = [t for t in tasks if t[0] != j]
                    plan.append([j, "LR"[k], tick, end])
            self.assertEqual(plan, answer)

    def test_freight_by_cartesian_product(self):
        for text, answer in self.samples("freight"):
            capacities = list(map(int, re.search(r"分别能载 (\d+)、(\d+)", text).groups()))
            jobs = [list(map(int, row)) for row in rows(text, r"[A-G] (\d+) (\d+) (\d+) (\d+)")]
            valid = []
            for choices in product(range(3), repeat=len(jobs)):
                if choices[1] != choices[3] or choices[4] and choices[4] == choices[6]:
                    continue
                cost = 0
                used = [0, 0, 0]
                for (weight, *prices), k in zip(jobs, choices):
                    cost += prices[k]
                    used[k] += weight
                if used[1] <= capacities[0] and used[2] <= capacities[1]:
                    cost += 3 * (1 in choices) + 5 * (2 in choices)
                    valid.append((cost, choices.count(0), choices, used[1:]))
            cost, _, choice, loads = min(valid)
            self.assertEqual(answer, dict(cost=cost, plan="".join(map(str, choice)), loads=loads))

    def test_price_by_priority_overlay(self):
        for text, answer in self.samples("price"):
            docs = rows(text, r"(D\d+) (\*|S\d) (\w) (\d+) (\d+) (\d+) (\d+)")
            removed = {k for k, d in rows(text, r"(D\d+) (\d+)") if int(d) <= 20}
            tariffs = {}
            for ref, site, sku, start, end, pub, price in sorted(
                docs, key=lambda d: (int(d[5]), int(d[3]), d[0])
            ):
                if ref not in removed and int(pub) <= 20:
                    for day in range(int(start), int(end)):
                        tariffs[site, sku, day] = ref, int(price)
            expected = []
            for name, site, sku, day, n in rows(text, r"(O\d+) (S\d) (\w) (\d+) (\d+)"):
                ref, unit = tariffs.get((site, sku, int(day))) or tariffs["*", sku, int(day)]
                expected.append([name, ref, unit * int(n)])
            self.assertEqual(expected, answer)

    def test_batch_provenance(self):
        for text, answer in self.samples("recall"):
            # All raw lots have at least one in-scope H certificate.
            latest = {}
            for lot, day, verdict in rows(text, r"(R\d+) (\d+) H (B|G)"):
                if int(day) <= 18:
                    latest[lot] = max(latest.get(lot, (0, "")), (int(day), verdict))
            bad = defaultdict(list)
            for mid, a, b, c in rows(text, r"(M\d+) (R\d+) (R\d+) (R\d+)"):
                bad[mid] = [(mid, k) for k in (a, b, c) if latest[k][1] == "B"]
            targets = re.search(r"待查成品 (.*)", text)[1].split()
            expected = []
            for item, a, b in rows(text, r"(P\d+) (M\d+) (M\d+)"):
                if item in targets and (bad[a] or bad[b]):
                    expected.append([item, *min(bad[a] + bad[b])])
            self.assertEqual(sorted(expected), answer)

    def test_snapshot_group_by_invoice(self):
        for text, answer in self.samples("ledger"):
            index = dict(rows(text, r"(J\d+) (C\d+)"))
            balances = defaultdict(int)
            transactions = rows(text, r"(J\d+) (\d+) (\d+) (\w+) (\d+)")
            seen = set()
            for key, rev, day, mode, amount in sorted(
                transactions, key=lambda e: int(e[1]), reverse=True
            ):
                if key in seen or int(day) > 22:
                    continue
                seen.add(key)
                balances[index[key]] += int(amount) * {"pay": 1, "void": 0, "return": -1}[mode]
            summary = {}
            for key, c, p, q, d in rows(text, r"(O\d+) (C\d+) (\d+) (\d+) (\d+)"):
                summary[key] = [key, balances[c], int(p) * int(q) - int(d) - balances[c]]
            requested = re.search(r"指定订单 (O\d+ .*)", text)[1].split()
            self.assertEqual(answer, [summary[key] for key in requested])

    def test_route_by_recursive_search(self):
        for text, answer in self.samples("transit"):
            start, goal = re.search(r"从 (A\d) 到 (E\d)", text).groups()
            edit = {k: int(t) for k, t, d in rows(text, r"(T\d+) (-?\d+) (\d+)") if int(d) <= 7}
            transfers = {s: (int(t), int(f)) for s, t, f in rows(text, r"([BCD]\d) (\d+) (\d+)")}
            edges = defaultdict(list)
            for k, a, b, x, y, p in rows(text, r"(T\d+) (\w\d) (\w\d) (\d+) (\d+) (\d+)"):
                delta = edit.get(k, 0)
                if delta >= 0:
                    edges[a].append((k, b, int(x) + delta, int(y) + delta, int(p)))

            def search(point, tick):
                if point == goal:
                    return (0, tick, [])
                choices = []
                wait, tax = transfers.get(point, (0, 0))
                for k, dst, t, u, fare in edges[point]:
                    if tick + wait <= t:
                        tail = search(dst, u)
                        if tail:
                            choices.append((tax + fare + tail[0], tail[1], [k] + tail[2]))
                return min(choices, default=None)

            best = search(start, 0)
            self.assertEqual(answer, dict(cost=best[0], arrival=best[1], legs=best[2]) if best else {})
