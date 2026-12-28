"""Independent small oracles using only data from the public problem statements."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import itertools
import json
import re
import sqlite3
import unittest

from cc import programming, suite


def matrix(prompt):
    return json.loads(next(row for row in prompt.splitlines() if row.startswith("[[")))


def family(name):
    for seed in (0, 42, 139, 256, 9999999):
        case = next(c for c in programming.build(seed) if c["id"] == "prog_" + name)
        yield case["messages"][0]["content"], case["expected"]


def closure_ref(cell, steps, offset):
    # Written-out fixture, never evaluated from generated text.
    shared, funcs = [], []
    for step in steps:

        def factory(bound=step):
            nonlocal cell
            cell += bound
            snap = cell
            shared.append(snap)

            def task():
                nonlocal cell
                try:
                    shared[-1] += bound
                    yield [snap, cell, shared[-1]]
                    cell += step
                    yield [snap, cell, shared[-1]]
                finally:
                    cell -= bound
                    shared.append(cell + offset)

            return task()

        funcs.append(factory)
    gs = [funcs[i]() for i in [0, 2, 0, 3]]
    out = [next(g) for g in gs]
    for i in [2, 0, 3, 1]:
        if i != 3:
            out.append(next(gs[i]))
        gs[i].close()
    return dict(out=out, shared=shared, cell=cell)


class ProgrammingTests(unittest.TestCase):
    def test_stable_and_gradable(self):
        cases = programming.build(42)
        self.assertEqual(cases, programming.build(42))
        self.assertEqual(len(cases), 8)
        self.assertEqual(len({case["id"] for case in cases}), 8)
        for case, other in zip(cases, programming.build(741)):
            self.assertEqual(case["category"], "coding")
            self.assertNotEqual(case["messages"], other["messages"])
            self.assertTrue(suite.grade(case, suite.answer(case))["pass"])
            self.assertFalse(suite.grade(case, "approximate")["pass"])

    def test_actual_python_generator_semantics(self):
        for prompt, want in family("closure"):
            start = int(re.search(r"cell = (\d+)", prompt)[1])
            steps = json.loads(re.search(r"for step in (\[.*?\])", prompt)[1])
            offset = int(re.search(r"cell \+ (\d+)", prompt)[1])
            self.assertEqual(want, closure_ref(start, steps, offset))

    def test_stream_by_batch_of_accepted_events(self):
        for prompt, want in family("watermark"):
            width = int(re.search(r"k\*(\d+)", prompt)[1])
            lag = int(re.search(r"事件时间 - (\d+)", prompt)[1])
            good = []
            dup, late = [], []
            for i, (eid, t, n) in enumerate(matrix(prompt), 1):
                if any(eid == prev for prev, _, _ in good):
                    dup.append(i)
                elif any((x - lag) // width > t // width for _, x, _ in good):
                    late.append(i)
                else:
                    good.append((eid, t, n))
            sums = defaultdict(int)
            for _, t, n in good:
                sums[t - t % width] += n
            self.assertEqual(
                want, dict(dup=dup, late=late, windows=sorted([k, v] for k, v in sums.items()))
            )

    def test_snapshot_with_committed_write_log(self):
        for prompt, want in family("snapshot"):
            committed = [json.loads(re.search(r"为 (\{.*?\})", prompt)[1])]
            events = next(line for line in prompt.splitlines() if line.startswith("B1; "))
            reads, abort, since, dirty = [], [], {}, {}
            for row in events.split("; "):
                pair, *cols = row.split()
                op, t = pair
                if op == "B":
                    since[t] = len(committed)
                    dirty[t] = {}
                    continue
                visible = {}
                for state in committed[: since[t]] + [dirty[t]]:
                    visible.update(state)
                if op == "R":
                    reads.append(visible[cols[0]])
                elif op == "W":
                    dirty[t][cols[0]] = sum(visible[k] for k in cols)
                elif any(dirty[t].keys() & later.keys() for later in committed[since[t] :]):
                    abort.append(int(t))
                else:
                    committed.append(dirty[t])
            expected = {k: v for state in committed for k, v in state.items()}
            self.assertEqual(want, dict(reads=reads, aborted=abort, final=expected))

    @unittest.skipIf(sqlite3.sqlite_version_info < (3, 25, 0), "SQLite windows unavailable")
    def test_window_with_sqlite(self):
        for prompt, want in family("sql"):
            db = sqlite3.connect(":memory:")
            try:
                db.execute(
                    "CREATE TABLE events(id INTEGER PRIMARY KEY, grp TEXT, val INTEGER, wt INTEGER)"
                )
                db.executemany("INSERT INTO events VALUES(?,?,?,?)", matrix(prompt))
                result = db.execute("""
                    SELECT id,rk,prior,s FROM (
                        SELECT *,
                            dense_rank() OVER(PARTITION BY grp ORDER BY val DESC) AS rk,
                            lag(val,1,-1) OVER(PARTITION BY grp ORDER BY val DESC,id) AS prior,
                            sum(ifnull(val,0)*wt) OVER(PARTITION BY grp ORDER BY val DESC,id
                                ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS s
                        FROM events)
                    WHERE rk=2 OR (val IS NULL AND prior IS NOT NULL)
                    ORDER BY grp,val DESC,id
                """)
                self.assertEqual(want, list(map(list, result)))
            finally:
                db.close()

    def test_liveness_by_reachability_before_definition(self):
        for prompt, want in family("liveness"):
            graph = {}
            for line in prompt.splitlines():
                if re.match(r"^[A-H] \|", line):
                    block, succ, uses, defs = line.replace("-", "").split(" | ")
                    graph[block] = succ, uses, defs

            def live(start):
                result = ""
                for var in "abcdefg":
                    todo, seen = list(start), set()
                    while todo:
                        node = todo.pop()
                        if node in seen:
                            continue
                        seen.add(node)
                        nxt, reads, writes = graph[node]
                        if var in reads:
                            result += var
                            break
                        if var not in writes:
                            todo.extend(nxt)
                return result

            self.assertEqual(want, {name: [live(name), live(graph[name][0])] for name in graph})

    def test_binary_search_variants_with_bisect(self):
        for prompt, want in family("mutations"):
            q = int(re.search(r"q=(\d+)", prompt)[1])
            outputs = []
            for row in matrix(prompt):
                lo, hi = bisect_left(row, q), bisect_right(row, q)
                left, right = 0, len(row)
                hit = lo
                while left < right:
                    m = (left + right) // 2
                    if m < lo:
                        left = m + 1
                    elif m >= hi:
                        right = m
                    else:
                        hit = m
                        break
                outputs.append(
                    [lo, hi, hit, min(lo, len(row) - 1), lo if hi != lo else -1, lo + int(hi != lo)]
                )
            possible = []
            for n in range(1, len(outputs) + 1):
                for choice in itertools.combinations(range(len(outputs)), n):
                    if all(
                        any(outputs[j][a] != outputs[j][b] for j in choice)
                        for a, b in itertools.combinations(range(6), 2)
                    ):
                        possible.append(choice)
                if possible:
                    break
            self.assertEqual(
                want,
                dict(
                    ids=[i + 1 for i in possible[0]],
                    ways=len(possible),
                    outputs=[outputs[i] for i in possible[0]],
                ),
            )

    def test_schedules_by_explicit_positions(self):
        for prompt, want in family("races"):
            first, second = map(int, re.search(r"x=(\d+), y=(\d+)", prompt).groups())
            da, db, dc = map(int, re.findall(r"(?:y = a|x = b|y = c) \+ (\d+)", prompt))
            counts = Counter()
            for left in itertools.combinations(range(9), 3):
                for right in itertools.combinations([j for j in range(9) if j not in left], 3):
                    x, y = first, second
                    middle = [i for i in range(9) if i not in left and i not in right]
                    for i in range(9):
                        if i == left[0]:
                            a = x
                        elif i == left[1]:
                            y = a + da
                        elif i == left[2]:
                            x = a + 1
                        elif i == right[0]:
                            b = y
                        elif i == right[1]:
                            x = b + db
                        elif i == right[2]:
                            y = b + 1
                        elif i == middle[0]:
                            c = x
                        elif i == middle[1]:
                            x = c - 2
                        else:
                            y = c + dc
                    counts[x, y] += 1
            peak = max(counts.values())
            self.assertEqual(sum(counts.values()), 1680)
            self.assertEqual(
                want,
                dict(
                    count=peak,
                    distinct=len(counts),
                    less=sum(v for (x, y), v in counts.items() if x < y),
                    modes=[list(k) for k in sorted(counts) if counts[k] == peak],
                ),
            )

    def test_synthesis_exhaustive_scalar_interpreter(self):
        def programs(prefix, height, to_go):
            if to_go == 0:
                if height == 1:
                    yield prefix
                return
            for op in "ABDMPS":
                if op == "D" and not height:
                    continue
                if op in "MPS" and height < 2:
                    continue
                h = height + (1 if op in "ABD" else -1)
                if h <= to_go:
                    yield from programs(prefix + op, h, to_go - 1)

        def scalar(word, a, b):
            stack = []
            for op in word:
                if op == "A":
                    stack.append(a)
                elif op == "B":
                    stack.append(b)
                elif op == "D":
                    stack.append(stack[-1])
                else:
                    y, x = stack.pop(), stack.pop()
                    stack.append({"M": x * y, "P": x + y, "S": x - y}[op])
            return stack[0]

        inputs, candidates = programming._programs()
        answers = {}
        for size in range(1, 8):
            for prog in programs("", 0, size):
                outputs = tuple(scalar(prog, a, b) for a, b in inputs)
                answers.setdefault(outputs, prog)
        for key, word in candidates:
            self.assertEqual(answers[key], word)
            self.assertEqual(len(word), 7)
        for prompt, want in family("synthesis"):
            observed = {(a, b): t for a, b, t in matrix(prompt)}
            self.assertEqual(answers[tuple(observed[k] for k in inputs)], want)
