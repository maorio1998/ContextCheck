"""Independent cross-checks for the 16 applied challenges, reading only public prompts."""

from ast import literal_eval
from collections import Counter
from fractions import Fraction as F
from itertools import permutations, product
import json
import re
import unittest

from cc import lab, suite


def numbers(pattern, text):
    return tuple(map(int, re.search(pattern, text).groups()))


def ratio(value):
    return [value.numerator, value.denominator]


class AppliedQuestions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.banks = [lab.build(seed) for seed in (0, 1, 2, 7, 11, 17, 37, 42, 43, 123, 9999999)]

    def prompts(self, name):
        for bank in self.banks:
            q = next(c for c in bank if c["id"] == "lab_" + name)
            yield q["messages"][0]["content"], q["expected"]

    def test_schema_and_grading(self):
        for bank in self.banks:
            self.assertEqual(
                Counter(q["category"] for q in bank),
                dict(data=4, spatial=4, language=4, science=4),
            )
            self.assertEqual(len({q["id"] for q in bank}), 16)
            self.assertEqual(json.loads(json.dumps(bank)), bank)
            for q in bank:
                self.assertEqual(q["input_chars"], len(q["messages"][0]["content"]))
                self.assertTrue(suite.grade(q, suite.answer(q))["pass"])
                self.assertFalse(suite.grade(q, "?")["pass"])
        self.assertEqual(self.banks[0], lab.build(0))

    def test_strata_weighted_counts(self):
        for text, expected in self.prompts("strata"):
            rows = literal_eval(re.search(r"\[\[.*?\]\]", text)[0])
            share = F(numbers(r"占 (\d+)/10", text)[0], 10)

            # Evaluate totals and standardized rates for each treatment separately.
            def rates(start):
                s, n = rows[0][start : start + 2]
                t, m = rows[1][start : start + 2]
                return F(s + t, n + m), share * s / n + (1 - share) * t / m

            a, b = rates(0), rates(2)
            self.assertEqual(
                expected,
                dict(
                    raw=ratio(a[0] - b[0]),
                    adjusted=ratio(a[1] - b[1]),
                    reversal=(a[0] < b[0] and a[1] > b[1]) or (a[0] > b[0] and a[1] < b[1]),
                ),
            )

    def test_pairs_by_subset_sum_multiplicities(self):
        for text, expected in self.prompts("pairs"):
            observed_values = literal_eval(re.search(r"\[.*?\]", text)[0])
            self.assertEqual(len(observed_values), 9)
            total = sum(map(abs, observed_values))
            counts = Counter({0: 1})
            for d in observed_values:
                counts.update({k + abs(d): v for k, v in counts.items()})
            observed = sum(observed_values)
            absolute = Counter()
            for s, n in counts.items():
                absolute[abs(total - 2 * s)] += n
            tail = sum(n for k, n in absolute.items() if k >= abs(observed))
            self.assertEqual(
                expected,
                dict(
                    observed=observed,
                    ties=absolute[abs(observed)],
                    extreme=tail,
                    p=ratio(F(tail, sum(absolute.values()))),
                ),
            )

    def test_panel_by_expanding_each_person(self):
        for text, expected in self.prompts("panel"):
            values, sizes = map(literal_eval, re.findall(r"\{.*?\}", text))
            a, b = numbers(r"分别在第 (\d+)、(\d+) 周", text)
            active = {"a": a, "b": b, "c": 100}
            members = [key for key, n in sizes.items() for _ in range(n)]

            def difference(k):
                t = active[k]

                def offset(week):
                    controls = [values[j][week] for j in members if active[j] >= t + 2]
                    return values[k][week] - F(sum(controls), len(controls))

                return offset(t + 1) - offset(t - 1)

            treated = [difference(k) for k in members if k != "c"]
            self.assertEqual(
                expected,
                dict(
                    a=ratio(difference("a")),
                    b=ratio(difference("b")),
                    pooled=ratio(sum(treated) / len(treated)),
                ),
            )

    def test_latent_by_observation_tree(self):
        for text, expected in self.prompts("latent"):
            weights, lights = map(literal_eval, re.findall(r"\[\d+, \d+, \d+\]", text))
            (k,) = numbers(r"恰好亮 (\d+) 次", text)
            next_outcomes = Counter()
            for w, p in zip(weights, lights):
                for path in product((0, 1), repeat=8):
                    if sum(path[:6]) != k:
                        continue
                    mass = w
                    for on in path:
                        mass *= p if on else 10 - p
                    next_outcomes[path[6:]] += mass
            total = sum(next_outcomes.values())
            actual = F(next_outcomes[1, 0] + next_outcomes[0, 1], total)
            marginal = F(next_outcomes[1, 1] + next_outcomes[1, 0], total)
            self.assertLess(actual, 2 * marginal * (1 - marginal))
            self.assertEqual(
                expected,
                dict(correct=ratio(actual), naive=ratio(2 * marginal * (1 - marginal))),
            )

    def test_cube_by_normal_vectors(self):
        # Coordinates are east, north, up. Track each original label using signed axis rotations.
        axes = [(0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)]
        for text, expected in self.prompts("cube"):
            labels = literal_eval(re.search(r"\[.*?\]", text)[0])
            route = re.search(r"[NSEW]{18}", text)[0]
            normals = dict(zip(axes, labels))
            tops = ""
            for i, move in enumerate(route):

                def apply(x, y, z):
                    if move in "NS":
                        sign = 1 if move == "N" else -1
                        return x, sign * z, -sign * y
                    sign = 1 if move == "E" else -1
                    return sign * z, y, -sign * x

                normals = {apply(*normal): label for normal, label in normals.items()}
                if i in [4, 11, 17]:
                    tops += normals[0, 0, 1]
            self.assertEqual(expected, dict(tops=tops, final="".join(normals[n] for n in axes)))

    def test_islands_by_merging_shared_edges(self):
        for text, expected in self.prompts("islands"):
            rows = re.findall(r"^[#.]{10}$", text, re.M)
            self.assertEqual(len(rows), 10)
            regions = []
            coast = 0
            for i, row in enumerate(rows):
                for j, color in enumerate(row):
                    group = {(i, j)}
                    if color == "#":
                        coast += 4
                    for y, x in [(i - 1, j), (i, j - 1)]:
                        if min(y, x) < 0 or rows[y][x] != color:
                            continue
                        if color == "#":
                            coast -= 2
                        if (y, x) not in group:
                            other = next(s for s in regions if (y, x) in s)
                            regions.remove(other)
                            group.update(other)
                    regions.append(group)
            land = [s for s in regions if {rows[y][x] for y, x in s} == {"#"}]
            holes = [s for s in regions if s not in land and all(0 < y < 9 and 0 < x < 9 for y, x in s)]
            self.assertEqual(
                expected,
                dict(
                    islands=len(land),
                    largest=max(map(len, land)),
                    holes=len(holes),
                    coast=coast,
                ),
            )

    def test_shadow_by_covering_unresolved_views(self):
        for text, expected in self.prompts("shadow"):
            groups = literal_eval(re.search(r"\[\[.*?\]\]", text)[0])
            target = {(i, p) for i, view in enumerate(groups) for p in view}
            candidates = {}
            for x, y, z in product(range(3), repeat=3):
                views = {(0, (x, y)), (1, (x, z)), (2, (y, z))}
                if views <= target:
                    candidates[x, y, z] = views
            solutions = set()
            best = len(candidates)

            def cover(chosen, left):
                nonlocal best
                if not left:
                    if len(chosen) < best:
                        best = len(chosen)
                        solutions.clear()
                    solutions.add(frozenset(chosen))
                    return
                if len(chosen) >= best:
                    return
                options = min(
                    ([p for p, v in candidates.items() if key in v] for key in left),
                    key=len,
                )
                for p in options:
                    cover(chosen + [p], left - candidates[p])

            cover([], target)
            mutual = [list(p) for p in sorted(candidates) if all(p in s for s in solutions)]
            self.assertTrue(solutions)
            self.assertEqual(expected, dict(min=best, ways=len(solutions), must=mutual))

    def test_tiles_by_tracing_each_initial_cell(self):
        for text, expected in self.prompts("tiles"):
            matrix, moves = map(literal_eval, re.findall(r"\[\[.*?\]\]", text))
            output = [[None] * 4 for _ in range(4)]
            for i, j in product(range(4), repeat=2):
                y, x = i, j
                for a, b in moves:
                    if a <= y <= a + 1 and b <= x <= b + 1:
                        y, x = a + x - b, b + 1 - (y - a)
                    y, x = x, 3 - y
                output[y][x] = matrix[i][j]
            self.assertEqual(output, expected)

    def test_entailment_by_exact_three_models(self):
        for text, expected in self.prompts("entail"):
            b, a, c, d, e, f = re.match(
                r".*?只有 (.) 为真时 (.) 才能为真；(.)、(.) 恰一真；.*?充分条件；(.) 为真当且仅当.*?；(.) 与",
                text,
            ).groups()
            # If b is false, f is true, e and d are false and c is true.
            # Otherwise c is true and e equals a. These cases exhaust all assignments.
            worlds = [{f, c}, {b, c, f}, {b, c, a, e}]
            self.assertEqual(len({a, b, c, d, e, f}), 6)
            pairs = literal_eval(re.search(r"\[.*?\]", text)[0])
            answers = ""
            for x, y in pairs:
                failures = sum(x in w and y not in w for w in worlds)
                answers += "T" if not failures else "F" if failures == len(worlds) else "?"
            self.assertEqual(answers, expected)

    def test_gloss_all_possible_orders(self):
        for text, expected in self.prompts("gloss"):
            examples = re.findall(r"^(现在|过去)(肯定|否定)：(.{3}) = (.*)$", text, re.M)
            queries = re.findall(r"^(现在|过去)(肯定|否定)：(.{3})$", text, re.M)
            self.assertEqual((len(examples), len(queries)), (6, 4))
            valid = []
            for order in permutations(range(3)):

                def parts(t, n, phrase):
                    return (
                        (["过去"] if t == "过去" else [])
                        + [phrase[j] for j in order]
                        + (["否定"] if n == "否定" else [])
                    )

                mapping = {}
                for t, n, phrase, words in examples:
                    for key, val in zip(parts(t, n, phrase), words.split()):
                        mapping.setdefault(key, set()).add(val)
                if not all(len(v) == 1 for v in mapping.values()):
                    continue
                table = {k: next(iter(v)) for k, v in mapping.items()}
                if len(set(table.values())) == len(table):
                    valid.append([" ".join(table[k] for k in parts(*q)) for q in queries])
            self.assertEqual(valid, [expected])

    def test_rules_by_reverse_override(self):
        for text, expected in self.prompts("policy"):
            (limit,) = numbers(r"exceeds (\d+)", text)
            rows = literal_eval(re.search(r"\[\[.*?\]\]", text)[0])
            answer = ""
            for _, role, days, flag, note, permit in rows:
                decision = "准" if permit and (role != "guest" or note) else "审"
                if days > limit and (role != "partner" or not note):
                    decision = "拒"
                if role == "staff" and permit:
                    decision = "准"
                if flag:
                    decision = "拒"
                answer += decision
            self.assertEqual(answer, expected)

    def test_quote_by_recursive_reference_resolution(self):
        for text, expected in self.prompts("quote"):
            original = re.search(r"原信是 (.) 发给 (.)", text).groups()
            pairs = re.findall(r"^\d+：(.+?) 转给 (.+?)，", text, re.M)

            def resolve(day, index):
                if day <= 0:
                    return original[index]
                symbol = pairs[day - 1][index]
                if symbol in ("我", "你"):
                    return resolve(day - 1, int(symbol == "你"))
                if symbol.startswith("上位"):
                    return resolve(day - 2, int("收" in symbol))
                return symbol

            self.assertEqual([resolve(d, 0) + resolve(d, 1) for d in (3, 5, 7, 9)], expected)

    def test_mixing_by_recursive_concentrations(self):
        for text, expected in self.prompts("mix"):
            capacities = literal_eval(re.search(r"\[.*?\]", text)[0])
            (rounds,) = numbers(r"做 (\d+) 轮", text)

            def level(i, k):
                if not k:
                    return F([1, 4, 9][i], 10)
                return ((capacities[i] - 1) * level(i, k - 1) + level((i + 2) % 3, k - 1)) / capacities[
                    i
                ]

            levels = [level(j, rounds) for j in range(3)]
            self.assertEqual(
                sum(h * v for h, v in zip(levels, capacities)),
                sum(level(j, 0) * v for j, v in enumerate(capacities)),
            )
            self.assertEqual(list(map(ratio, levels)), expected)

    def test_calibration_by_exhaustive_affine_models(self):
        for text, expected in self.prompts("calib"):
            points = literal_eval(re.search(r"\[\[.*?\]\]", text)[0])
            fits = [
                [a, b, c]
                for a, b, c in product(range(-6, 9), range(-8, 8), range(5, 22))
                if sum(a * x + b * y + c != z for x, y, z in points) == 2
            ]
            self.assertTrue(fits)
            self.assertEqual(fits, expected)

    def test_collisions_by_center_of_mass_trajectories(self):
        for text, expected in self.prompts("collide"):
            x, v, m = map(literal_eval, re.findall(r"\[[\d, -]+\]", text))

            def line(group):
                weight = sum(m[j] for j in group)
                return tuple(F(sum(values[j] * m[j] for j in group), weight) for values in [x, v])

            groups = [[i] for i in range(4)]
            previous = F(0)
            events = []
            while len(groups) > 1:
                paths = list(map(line, groups))
                times = [(b - a) / (u - w) for (a, u), (b, w) in zip(paths, paths[1:]) if u > w]
                if not times:
                    break
                instant = min(times)
                self.assertGreater(instant, previous)
                previous = instant
                merged = {}
                for group, (a, u) in zip(groups, paths):
                    merged.setdefault(a + u * instant, []).extend(group)
                groups = [merged[pos] for pos in sorted(merged)]
                events.append(
                    [
                        ratio(instant),
                        ["".join(str(j + 1) for j in group) for group in groups],
                    ]
                )
            self.assertEqual(events, expected)

    def test_alias_by_unit_step_simulation(self):
        for text, expected in self.prompts("alias"):
            (period,) = numbers(r"有 (\d+) 个位置", text)
            t1, t2 = numbers(r"时刻 0、(\d+)、(\d+)", text)
            seen = literal_eval(re.search(r"\[.*?\]", text)[0])
            solutions = []
            for rate in range(1, period):
                p = seen[0]
                obs = [p]
                for i in range(1, t2 + 1):
                    p = (p + rate) % period
                    if i in (t1, t2):
                        obs.append(p)
                if obs == seen:
                    solutions.append([rate, seen[0]])
            # At t2 all predictions coincide, so one more step distinguishes all distinct rates.
            self.assertEqual(
                expected,
                dict(candidates=solutions, next=t2 + 1 if len(solutions) > 1 else -1),
            )
