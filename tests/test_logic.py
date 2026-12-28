"""Independent answer checks based on the printed challenges, not generator internals."""

import itertools
from fractions import Fraction
from math import comb
import re
import unittest

from cc import logic, suite


def rows(text, n):
    return [
        tuple(map(int, line.split()))
        for line in text.splitlines()
        if re.fullmatch(rf"\d+(?: \d+){{{n - 1}}}", line)
    ]


class ChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = {s: logic.build(s) for s in (0, 1, 17, 42, 123456, 9999999)}

    def samples(self, name):
        for items in self.bank.values():
            case = next(c for c in items if c["id"] == "logic_" + name)
            yield case["messages"][0]["content"], case["expected"]

    def test_determinism_and_grade(self):
        self.assertEqual(self.bank[42], logic.build(42))
        for cases in self.bank.values():
            self.assertEqual(len({c["id"] for c in cases}), 8)
            for c in cases:
                self.assertEqual(c["input_chars"], len(c["messages"][0]["content"]))
                self.assertIn(c["category"], ("reasoning", "math"))
                self.assertTrue(suite.grade(c, suite.answer(c))["pass"])
                self.assertFalse(suite.grade(c, "null")["pass"])

    def test_posterior_by_color_sequences(self):
        for text, expected in self.samples("posterior"):
            # Count red/blue possibilities in exact order, not by unordered subsets.
            masses = [Fraction(), Fraction()]
            bags = rows(text, 3)
            self.assertEqual(len(bags), 3)
            for weight, red, blue in bags:
                for colors in itertools.product((0, 1), repeat=4):
                    if len(set(colors[:3])) < 2:
                        continue
                    stock = [blue, red]
                    p = Fraction(weight)
                    for c in colors:
                        p *= Fraction(stock[c], sum(stock))
                        stock[c] -= 1
                    masses[colors[3]] += p
            result = masses[1] / sum(masses)
            self.assertEqual(expected, [result.numerator, result.denominator])

    def test_truth_assignments(self):
        for text, expected in self.samples("witnesses"):
            claims = re.findall(r"^([A-H]) ([A-H]{3}) (\d)$", text, re.M)
            self.assertEqual(len(claims), 8)
            k = int(re.search(r"恰好 (\d+) 人", text).group(1))
            winners = []
            for mask in itertools.product([False, True], repeat=8):
                truth = dict(zip("ABCDEFGH", mask))
                if sum(mask) != k:
                    continue
                if all(
                    truth[speaker] == (sum(truth[s] for s in group) == int(n))
                    for speaker, group, n in claims
                ):
                    winners.append("".join(s for s, ok in truth.items() if ok))
            self.assertEqual(winners, [expected])

    def test_necklace_via_fixed_points(self):
        for text, expected in self.samples("necklace"):
            stock = list(map(int, re.search(r"分别 (\d+)、(\d+)、(\d+) 颗", text).groups()))
            n = sum(stock)

            def fixed(offset, sign):
                # All positions of each orbit must carry one common color.
                groups = []
                remaining = set(range(n))
                while remaining:
                    p = min(remaining)
                    orbit = []
                    while p in remaining:
                        remaining.remove(p)
                        orbit.append(p)
                        p = (offset + sign * p) % n
                    groups.append(orbit)
                colors = [-1] * n

                def assign(i):
                    if i == len(groups):
                        return 1
                    count = 0
                    group = groups[i]
                    for color in range(3):
                        if stock[color] < len(group):
                            continue
                        for p in group:
                            colors[p] = color
                        if all(
                            colors[(p - 1) % n] != color and colors[(p + 1) % n] != color for p in group
                        ):
                            stock[color] -= len(group)
                            count += assign(i + 1)
                            stock[color] += len(group)
                        for p in group:
                            colors[p] = -1
                    return count

                return assign(0)

            rotations = sum(fixed(k, 1) for k in range(n))
            flips = sum(fixed(k, -1) for k in range(n))
            self.assertEqual(expected, [rotations // n, (rotations + flips) // (2 * n)])

    def test_path_enumeration(self):
        for text, expected in self.samples("route"):
            grid = rows(text, 5)
            self.assertEqual(len(grid), 5)
            fee, limit = map(int, re.search(r"另付 (\d+).+允许 (\d+)", text).groups())
            bids = []
            for down in itertools.combinations(range(8), 4):
                path = "".join("D" if i in down else "R" for i in range(8))
                turns = sum(a != b for a, b in zip(path, path[1:]))
                if turns > limit:
                    continue
                weights = []
                for i in range(1, 9):
                    y = path[:i].count("D")
                    weights.append(grid[y][i - y])
                for pos, price in enumerate(weights, 1):
                    bids.append((sum(weights) + turns * fee - price // 2, path, pos))
            cost, path, at = min(bids)
            self.assertEqual(
                expected,
                dict(cost=cost, path=path, at=at, ways=sum(p[0] == cost for p in bids)),
            )

    def test_public_announcement_sets(self):
        for text, expected in self.samples("worlds"):
            original = set(rows(text, 3))
            self.assertEqual(len(original), 12)

            def possible(pool, observer, world):
                return {w for w in pool if w[observer] == world[observer]}

            step1 = {w for w in original if len(possible(original, 0, w)) != 1}
            step2 = {
                w for w in step1 if possible(original, 1, w) <= step1 and len(possible(step1, 1, w)) > 1
            }
            step3 = {
                w for w in step2 if len(possible(original, 2, w)) > 1 and possible(step2, 2, w) == {w}
            }
            step4 = {w for w in step3 if possible(step3, 0, w) == {w}}
            self.assertEqual(len(step4), 1)
            self.assertEqual(expected["counts"], [len(s) for s in (step1, step2, step3, step4)])
            self.assertEqual(expected["world"], list(step4.pop()))

    def test_stopping_by_total_rewards(self):
        # Maximize the total reward across equally likely red/black shuffles.
        for text, expected in self.samples("stopping"):
            red, black, gain, loss = map(
                int, re.findall(r"\d+", text)[:2] + re.findall(r"(\d+) 分", text)
            )
            states = {}
            for k in range(2):
                for a in range(red + 1):
                    for b in range(black + 1):
                        plus = gain * comb(a + b - 1, b) if a else 0
                        minus = loss * comb(a + b - 1, a) if b else 0

                        def children(t):
                            return states.get((a - 1, b, t), 0) + states.get((a, b - 1, t), 0)

                        best = max(0, plus - minus + children(k))
                        if k:
                            best = max(best, plus + children(0))
                        states[a, b, k] = best
                value = Fraction(states[red, black, k], comb(red + black, red))
                self.assertEqual(
                    expected[("plain", "protected")[k]],
                    [value.numerator, value.denominator],
                )

    def test_game_by_alternating_search(self):
        for text, expected in self.samples("game"):
            initial = list(map(int, re.findall(r"-?\d+", text.split("。")[0])))
            self.assertEqual(len(initial), 9)

            def play(cards, tokens, delta, turn):
                if not cards:
                    return delta, []
                best = None
                side = 1 if turn == 0 else -1
                for action in ("L1", "L2", "R1", "R2"):
                    n = int(action[1])
                    if len(cards) < n or (n == 2 and not tokens[turn]):
                        continue
                    available = tokens.copy()
                    if n == 2:
                        available[turn] = False
                    rest = cards[n:] if action[0] == "L" else cards[:-n]
                    updated = delta + side * (sum(cards) - sum(rest))
                    d, moves = play(rest, available, updated, 1 - turn)
                    if best is None or side * d > side * best[0]:
                        best = d, [action] + moves
                return best

            margin, moves = play(initial, [True, True], 0, 0)
            self.assertEqual(expected, dict(margin=margin, moves=moves))

    def test_flowshop_by_critical_path(self):
        for text, expected in self.samples("flow"):
            jobs = {
                k: tuple(map(int, row.split()))
                for k, row in re.findall(r"^([A-F]) ([\d ]+)$", text, re.M)
            }
            constraints = re.findall(r"([A-F]) 在 ([A-F]) 前", text)
            self.assertEqual((len(jobs), len(constraints)), (6, 2))
            scores = {}
            for order in itertools.permutations(jobs):
                if not all(order.index(i) < order.index(j) for i, j in constraints):
                    continue
                penalty = 0
                for n, x in enumerate(order, 1):
                    completion = max(
                        sum(jobs[j][0] for j in order[: i + 1]) + sum(jobs[j][1] for j in order[i:n])
                        for i in range(n)
                    )
                    penalty += jobs[x][3] * max(0, completion - jobs[x][2])
                scores.setdefault((penalty, completion), []).append("".join(order))
            p, t = min(scores)
            self.assertEqual(
                expected,
                dict(penalty=p, finish=t, order=min(scores[p, t]), ways=len(scores[p, t])),
            )
