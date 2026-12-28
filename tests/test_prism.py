"""Independent verification tests for cc.prism, parsing only visible user prompts.

Every test reconstructs inputs from case["messages"][0]["content"] and solves the
problem via an algorithm distinct from the generator in cc/prism.py:
- prism_causal: Rubin potential-outcomes table parsed from printed equations
- prism_design: Bottom-up dynamic programming over all 2^8 subsets + multiset static check
- prism_bitvec: Recursive-descent AST parser with mathematical modular wrap & 6-bit arrays
- prism_byzantine: Exhaustive enumeration of all 7 * 3^6 world assignments
- prism_saga: Event-sourced per-transaction active operation history replay
- prism_lineage: In-memory SQLite relational queries + iterative fixed-point relaxation
- prism_patterns: Li's (1980) Martingale Optional Stopping suffix-prefix overlap theorem
- prism_fold: 3D rational plane reflections (x, y, z, normal_z) + Union-Find components
- prism_morph: Regex/table morphophonological transducer + neutralization invariance checks
"""

from fractions import Fraction
from itertools import combinations_with_replacement, product
import json
import re
import sqlite3
import unittest

from cc import challenge, prism, suite


def _ratio(x):
    f = Fraction(x)
    return [f.numerator, f.denominator]


class _BitvecParser:
    """Recursive-descent parser evaluating printed int6 expressions via bit-tuples."""

    def __init__(self, text):
        self.tokens = re.findall(r"[a-z]+|-?\d+|[(),]", text)
        self.pos = 0

    @staticmethod
    def to_bits(val):
        u = (val + 32) % 64 - 32
        raw = u + 64 if u < 0 else u
        return [(raw >> (5 - i)) & 1 for i in range(6)]

    @staticmethod
    def from_bits(bits):
        u = sum(b << (5 - i) for i, b in enumerate(bits))
        return u - 64 if bits[0] == 1 else u

    @classmethod
    def wrap(cls, val):
        return ((val + 32) % 64) - 32

    def eval(self, env):
        tok = self.tokens[self.pos]
        self.pos += 1
        if re.fullmatch(r"-?\d+", tok):
            return int(tok)
        if tok in env and (self.pos == len(self.tokens) or self.tokens[self.pos] != "("):
            return env[tok]
        # Function call: tok(arg1[, arg2])
        assert self.tokens[self.pos] == "("
        self.pos += 1
        args = [self.eval(env)]
        while self.tokens[self.pos] == ",":
            self.pos += 1
            args.append(self.eval(env))
        assert self.tokens[self.pos] == ")"
        self.pos += 1
        if tok == "add":
            return self.wrap(args[0] + args[1])
        if tok == "sub":
            return self.wrap(args[0] - args[1])
        if tok == "neg":
            return self.wrap(-args[0])
        if tok == "not":
            return self.from_bits([1 - b for b in self.to_bits(args[0])])
        if tok in ("and", "or", "xor"):
            b1, b2 = self.to_bits(args[0]), self.to_bits(args[1])
            if tok == "and":
                return self.from_bits([a & b for a, b in zip(b1, b2)])
            if tok == "or":
                return self.from_bits([a | b for a, b in zip(b1, b2)])
            return self.from_bits([a ^ b for a, b in zip(b1, b2)])
        if tok == "shl":
            b, k = self.to_bits(args[0]), args[1]
            return self.from_bits((b[k:] + [0] * k)[:6])
        if tok == "ashr":
            b, k = self.to_bits(args[0]), args[1]
            return self.from_bits(([b[0]] * k + b)[:6])
        if tok == "lshr":
            b, k = self.to_bits(args[0]), args[1]
            return self.from_bits(([0] * k + b)[:6])
        raise ValueError(f"Unknown operator {tok}")


class PrismSuiteTests(unittest.TestCase):
    SEEDS = (0, 1, 2, 3, 42, 913, 9999999)

    @classmethod
    def setUpClass(cls):
        cls.banks = {s: prism.build(s) for s in cls.SEEDS}

    def cases_of(self, short_name):
        cid = f"prism_{short_name}"
        for s, bank in self.banks.items():
            case = next(c for c in bank if c["id"] == cid)
            yield s, case["messages"][0]["content"], case["expected"], case

    def test_reproducibility_schema_and_seed_bounds(self):
        self.assertEqual(self.banks[42], prism.build(42))
        self.assertEqual(self.banks[0], prism.build(0))
        self.assertEqual(self.banks[9999999], prism.build(9999999))
        for bad_seed in (-1, 10000000, "42"):
            with self.assertRaises((ValueError, TypeError)):
                prism.build(bad_seed)

        ref_ids = [c["id"] for c in self.banks[0]]
        ref_cats = [c["category"] for c in self.banks[0]]
        self.assertEqual(len(ref_ids), 9)
        self.assertEqual(len(set(ref_ids)), 9)
        self.assertTrue(all(cid.startswith("prism_") for cid in ref_ids))
        self.assertEqual(set(ref_cats), set(challenge.CATEGORIES))

        for s, bank in self.banks.items():
            self.assertEqual([c["id"] for c in bank], ref_ids)
            self.assertEqual([c["category"] for c in bank], ref_cats)
            self.assertEqual(json.loads(json.dumps(bank)), bank)
            for c in bank:
                text = c["messages"][0]["content"]
                self.assertEqual(len(c["messages"]), 1)
                self.assertEqual(c["messages"][0]["role"], "user")
                self.assertEqual(c["input_chars"], len(text))
                self.assertGreaterEqual(c["max_tokens"], 4096)
                self.assertLessEqual(c["max_tokens"], 12288)
                self.assertTrue(suite.grade(c, suite.answer(c))["pass"], msg=f"seed={s} id={c['id']}")

        # Consecutive seeds 0, 1, 2, 3 must produce actual prompt variation for every question.
        for idx, cid in enumerate(ref_ids):
            prompts = {self.banks[s][idx]["messages"][0]["content"] for s in (0, 1, 2, 3)}
            self.assertGreaterEqual(len(prompts), 3, msg=f"{cid} did not vary across consecutive seeds")

    def test_anti_misgrading_rejections(self):
        sample_bank = self.banks[42]
        for c in sample_bank:
            ans = suite.answer(c)
            # Empty / whitespace / fenced JSON must fail
            self.assertFalse(suite.grade(c, "")["pass"])
            self.assertFalse(suite.grade(c, "   \n\t  ")["pass"])
            self.assertFalse(suite.grade(c, f"```json\n{ans}\n```")["pass"])
            self.assertFalse(suite.grade(c, ans + "\n解释：如上")["pass"])

            if isinstance(c["expected"], dict):
                # Extra field
                extra = dict(c["expected"], _extra=1)
                self.assertFalse(suite.grade(c, json.dumps(extra))["pass"])
                # Missing field
                first_k = next(iter(c["expected"]))
                missing = {k: v for k, v in c["expected"].items() if k != first_k}
                self.assertFalse(suite.grade(c, json.dumps(missing))["pass"])
                # Duplicate key in raw JSON text
                dup_text = "{" + f'"{first_k}": {json.dumps(c["expected"][first_k])}, ' + ans[1:]
                self.assertFalse(suite.grade(c, dup_text)["pass"])
            elif isinstance(c["expected"], list):
                # Reversed order (when non-palindromic) and truncated length
                self.assertFalse(suite.grade(c, json.dumps(c["expected"][:-1]))["pass"])
                if c["expected"] != c["expected"][::-1]:
                    self.assertFalse(suite.grade(c, json.dumps(c["expected"][::-1]))["pass"])

        # Specifically verify unreduced fraction and float rejection on prism_causal
        causal_case = next(c for c in sample_bank if c["id"] == "prism_causal")
        unreduced = dict(causal_case["expected"])
        n, d = unreduced["ate"]
        unreduced["ate"] = [n * 2, d * 2]
        self.assertFalse(suite.grade(causal_case, json.dumps(unreduced))["pass"])
        float_bad = dict(causal_case["expected"])
        float_bad["ate"] = [float(n), d]
        self.assertFalse(suite.grade(causal_case, json.dumps(float_bad))["pass"])

    def test_causal_by_rubin_potential_outcomes_table(self):
        for s, text, expected, _ in self.cases_of("causal"):
            priors = [Fraction(int(p), 10) for p in re.findall(r"P\(U\d=1\)=(\d+)/10", text)]
            self.assertEqual(len(priors), 5)
            declared = re.search(r"五个可观测变量 (\S+) 由", text).group(1).split("、")
            self.assertEqual(len(set(declared)), 5)
            self.assertEqual(declared, re.findall(r"^(\w+) = ", text, re.M))

            w1_rhs = re.search(r"^W1 = (.+)$", text, re.M).group(1)
            w2_rhs = re.search(r"^W2 = (.+)$", text, re.M).group(1)
            x_else = re.search(r"^X = U5（若 U4 == 1），否则为 (.+)$", text, re.M).group(1)
            cx, cm, cw, w_in_y, cu, thr = re.search(
                r"Y = 1（若 (\d+)\*X \+ (\d+)\*M \+ (\d+)\*(W[12]) - (\d+)\*U2 >= (\d+)）", text
            ).groups()
            cx, cm, cw, cu, thr = map(int, (cx, cm, cw, cu, thr))

            def eval_simple(expr, env):
                expr = expr.strip()
                if expr == "U3":
                    return env["U3"]
                if expr == "1 - U3":
                    return 1 - env["U3"]
                m = re.fullmatch(r"(max|min)\((\w+), (\w+)\)", expr)
                if m:
                    fn = max if m.group(1) == "max" else min
                    return fn(env[m.group(2)], env[m.group(3)])
                m = re.fullmatch(r"1 - min\((\w+), (\w+)\)", expr)
                if m:
                    return 1 - min(env[m.group(1)], env[m.group(2)])
                raise ValueError(f"Unrecognized expression: {expr}")

            # Build Rubin potential outcomes table: (weight, W1, W2, X_obs, Y_obs, Y(0), Y(1))
            table = []
            for bits in product((0, 1), repeat=5):
                env = {f"U{i + 1}": bits[i] for i in range(5)}
                wt = Fraction(1)
                for i, b in enumerate(bits):
                    wt *= priors[i] if b else (1 - priors[i])
                env["W1"] = eval_simple(w1_rhs, env)
                env["W2"] = eval_simple(w2_rhs, env)
                x_obs = env["U5"] if env["U4"] == 1 else eval_simple(x_else, env)

                def pot_y(x_set):
                    m_set = (1 - env["U4"]) if x_set == 1 else env["U5"]
                    return int(cx * x_set + cm * m_set + cw * env[w_in_y] - cu * env["U2"] >= thr)

                y0, y1 = pot_y(0), pot_y(1)
                y_obs = y1 if x_obs == 1 else y0
                table.append((wt, env["W1"], env["W2"], x_obs, y_obs, y0, y1))

            self.assertEqual(sum(r[0] for r in table), Fraction(1))
            ate = sum(wt * (y1 - y0) for wt, _, _, _, _, y0, y1 in table)

            def cond_diff(proj):
                groups = sorted({proj(r) for r in table})
                acc = Fraction(0)
                for g in groups:
                    p_g = sum(r[0] for r in table if proj(r) == g)
                    p_gx1 = sum(r[0] for r in table if proj(r) == g and r[3] == 1)
                    p_gx0 = sum(r[0] for r in table if proj(r) == g and r[3] == 0)
                    ey1 = sum(r[0] * r[4] for r in table if proj(r) == g and r[3] == 1) / p_gx1
                    ey0 = sum(r[0] * r[4] for r in table if proj(r) == g and r[3] == 0) / p_gx0
                    acc += p_g * (ey1 - ey0)
                return acc

            contrasts = {
                "NONE": cond_diff(lambda r: ()),
                "W1": cond_diff(lambda r: (r[1],)),
                "W2": cond_diff(lambda r: (r[2],)),
                "W1+W2": cond_diff(lambda r: (r[1], r[2])),
            }
            valid = [k for k in ["NONE", "W1", "W2", "W1+W2"] if contrasts[k] == ate]
            num_pn = sum(wt for wt, _, _, x, y, y0, _ in table if x == 1 and y == 1 and y0 == 0)
            den_pn = sum(wt for wt, _, _, x, y, _, _ in table if x == 1 and y == 1)
            pn = num_pn / den_pn

            self.assertNotEqual(contrasts["W1+W2"], ate, msg=f"seed={s} M-bias missing")
            self.assertEqual(
                expected,
                {
                    "ate": _ratio(ate),
                    "pre_both": _ratio(contrasts["W1+W2"]),
                    "valid_pre": valid,
                    "pn": _ratio(pn),
                },
            )

    def test_design_by_bottom_up_policy_dp(self):
        for s, text, expected, _ in self.cases_of("design"):
            probes = re.findall(r"^(P[1-7]) ([NAB]) (\d+)$", text, re.M)
            self.assertEqual(len(probes), 7)
            modes = [m for _, m, _ in probes]
            costs = [int(c) for _, _, c in probes]

            hyps = re.findall(r"^H[1-8] ([012](?: [012]){6})$", text, re.M)
            self.assertEqual(len(hyps), 8)
            mat = [list(map(int, row.split())) for row in hyps]

            # Static check including multisets of size 1..3 (proving repeats never help).
            static_best = 10**9
            for k in (1, 2, 3):
                for seq in combinations_with_replacement(range(7), k):
                    ms = {modes[j] for j in seq}
                    if "A" in ms and "B" in ms:
                        continue
                    if len({tuple(mat[h][j] for j in seq) for h in range(8)}) == 8:
                        static_best = min(static_best, sum(costs[j] for j in seq))

            # Bottom-up DP over steps_left in 0..3, lock in N/A/B, subset in 1..255
            INF = 10**9
            dp = [[[INF] * 256 for _ in range(3)] for _ in range(4)]
            lock_map = {"N": 0, "A": 1, "B": 2}
            for step in range(4):
                for lk in range(3):
                    dp[step][lk][0] = 0
                    for h in range(8):
                        dp[step][lk][1 << h] = 0

            for step in range(1, 4):
                for lk_name, lk_idx in lock_map.items():
                    for mask in range(1, 256):
                        if mask & (mask - 1) == 0:
                            continue
                        best = INF
                        for j in range(7):
                            mj = modes[j]
                            if (lk_name == "A" and mj == "B") or (lk_name == "B" and mj == "A"):
                                continue
                            nlk = lk_idx if mj == "N" else lock_map[mj]
                            parts = [0, 0, 0]
                            for h in range(8):
                                if (mask >> h) & 1:
                                    parts[mat[h][j]] |= 1 << h
                            worst = max(dp[step - 1][nlk][p] for p in parts if p)
                            if worst < INF:
                                best = min(best, costs[j] + worst)
                        dp[step][lk_idx][mask] = best

            adaptive_best = dp[3][0][255]
            self.assertLess(adaptive_best, static_best, msg=f"seed={s}")
            roots = []
            for j in range(7):
                mj = modes[j]
                nlk = 0 if mj == "N" else lock_map[mj]
                parts = [0, 0, 0]
                for h in range(8):
                    parts[mat[h][j]] |= 1 << h
                worst = max(dp[2][nlk][p] for p in parts if p)
                if costs[j] + worst == adaptive_best:
                    roots.append(f"P{j + 1}")

            self.assertEqual(
                expected,
                {"static_min": static_best, "adaptive_min": adaptive_best, "first_probes": roots},
            )

    def test_bitvec_by_recursive_descent_signed_math(self):
        # First check boundary self-consistency of _BitvecParser on x = -32.
        self.assertEqual(_BitvecParser("neg(x)").eval({"x": -32}), -32)
        self.assertEqual(_BitvecParser("ashr(x, 5)").eval({"x": -32}), -1)
        self.assertEqual(_BitvecParser("lshr(x, 5)").eval({"x": -32}), 1)

        for _, text, expected, case in self.cases_of("bitvec"):
            rules = re.findall(
                r"^(R[1-4]) \| 前提：(.+?) \| LHS = (.+?) \| RHS = (.+)$", text, re.M
            )
            self.assertEqual(len(rules), 4)
            recomputed = {}
            for rid, pre, lhs_s, rhs_s in rules:
                xlo, xhi, ylo, yhi = map(
                    int,
                    re.fullmatch(
                        r"(-?\d+) <= x <= (-?\d+) 且 (-?\d+) <= y <= (-?\d+)", pre.strip()
                    ).groups(),
                )
                counterexamples = []
                for x in range(xlo, xhi + 1):
                    for y in range(ylo, yhi + 1):
                        lv = _BitvecParser(lhs_s).eval({"x": x, "y": y})
                        rv = _BitvecParser(rhs_s).eval({"x": x, "y": y})
                        if lv != rv:
                            counterexamples.append((x, y))
                if not counterexamples:
                    recomputed[rid] = {"ok": True, "fails": 0, "witness": []}
                else:
                    wx, wy = min(counterexamples, key=lambda p: (abs(p[0]) + abs(p[1]), p[0], p[1]))
                    recomputed[rid] = {
                        "ok": False,
                        "fails": len(counterexamples),
                        "witness": [wx, wy],
                    }
            self.assertTrue(any(v["ok"] for v in recomputed.values()))
            self.assertTrue(any(not v["ok"] for v in recomputed.values()))
            self.assertEqual(expected, recomputed)
            self.assertIn("键的顺序不限", text)
            reversed_keys = dict(reversed(recomputed.items()))
            self.assertTrue(suite.grade(case, json.dumps(reversed_keys))["pass"])

    def test_byzantine_by_full_world_enumeration(self):
        nodes = "ABCDEF"
        for _, text, expected, _ in self.cases_of("byzantine"):
            drop_cap = int(re.search(r"总次数不得超过 (\d+) 次", text).group(1))
            grid = {}
            for r in nodes:
                m = re.search(rf"^{r} ([012*\-](?: [012*\-]){{5}})$", text, re.M)
                self.assertIsNotNone(m)
                grid[r] = dict(zip(nodes, m.group(1).split()))

            valid_worlds = []
            # Explicitly enumerate (None or z) x 3^(number of honest nodes) = 729 + 6*243 = 2,187 worlds.
            for byz in (None, *nodes):
                honest = [u for u in nodes if u != byz]
                drops = sum(
                    1 for r in honest for s in honest if r != s and grid[r][s] == "-"
                )
                if drops > drop_cap:
                    continue
                for vals in product((0, 1, 2), repeat=len(honest)):
                    vmap = dict(zip(honest, vals))
                    if all(
                        grid[r][s] == "-" or int(grid[r][s]) == vmap[s]
                        for r in honest
                        for s in honest
                        if r != s
                    ):
                        valid_worlds.append((byz, vmap))

            all_honest = any(byz is None for byz, _ in valid_worlds)
            suspects = sorted({byz for byz, _ in valid_worlds if byz is not None})
            certain = {}
            for u in nodes:
                if all(u in vmap for _, vmap in valid_worlds):
                    seen_u = {vmap[u] for _, vmap in valid_worlds}
                    if len(seen_u) == 1:
                        certain[u] = seen_u.pop()

            self.assertEqual(
                expected,
                {
                    "all_honest": all_honest,
                    "suspects": suspects,
                    "worlds": len(valid_worlds),
                    "certain": certain,
                },
            )

    def test_saga_by_event_sourced_history_replay(self):
        for _, text, expected, _ in self.cases_of("saga"):
            init_quota = int(re.search(r"quota=(\d+)", text).group(1))
            prio = {k: int(v) for k, v in re.findall(r"(T[1-4])=(\d+)", text)}
            self.assertEqual(len(prio), 4)
            log_block = text.split("执行日志：\n", 1)[1].split("\n输出 JSON 对象：", 1)[0]
            cmds = [line.split() for line in log_block.strip().splitlines()]

            # Event-sourced representation: active transactions store raw surviving history items.
            status = {f"T{i}": "ACTIVE" for i in range(1, 5)}
            history = {f"T{i}": [] for i in range(1, 5)}
            penalties = {f"T{i}": 0 for i in range(1, 5)}
            committed_quota = 0

            def current_free():
                held = sum(
                    amt
                    for tid, st in status.items()
                    if st == "ACTIVE"
                    for kind, amt in history[tid]
                    if kind == "WORK"
                )
                return init_quota - committed_quota - held

            def current_owner(lk):
                for tid, st in status.items():
                    if st == "ACTIVE" and any(k == "LOCK" and v == lk for k, v in history[tid]):
                        return tid
                return None

            def truncate_history(tid, cut_idx):
                dropped = history[tid][cut_idx:]
                del history[tid][cut_idx:]
                penalties[tid] += sum(1 for k, _ in dropped if k == "WORK")

            def single_step_rollback(tid):
                save_positions = [i for i, (k, _) in enumerate(history[tid]) if k == "SAVE"]
                if save_positions:
                    truncate_history(tid, save_positions[-1])
                else:
                    truncate_history(tid, 0)
                    status[tid] = "ABORTED"

            for parts in cmds:
                tid, op = parts[0], parts[1]
                arg = parts[2] if len(parts) > 2 else None
                if status[tid] != "ACTIVE":
                    continue
                if op == "SAVE":
                    history[tid].append(("SAVE", arg))
                elif op == "WORK":
                    q = int(arg)
                    if current_free() >= q:
                        history[tid].append(("WORK", q))
                    else:
                        single_step_rollback(tid)
                elif op == "LOCK":
                    owner = current_owner(arg)
                    if owner == tid:
                        continue
                    if owner is None:
                        history[tid].append(("LOCK", arg))
                    elif prio[tid] > prio[owner]:
                        # Find latest SAVE in owner's history strictly before owner's first active LOCK(arg)
                        first_lock_pos = next(
                            i for i, (k, v) in enumerate(history[owner]) if k == "LOCK" and v == arg
                        )
                        saves_before = [
                            i for i in range(first_lock_pos) if history[owner][i][0] == "SAVE"
                        ]
                        if saves_before:
                            truncate_history(owner, saves_before[-1])
                        else:
                            truncate_history(owner, 0)
                            status[owner] = "ABORTED"
                        self.assertIsNone(current_owner(arg))
                        history[tid].append(("LOCK", arg))
                    else:
                        single_step_rollback(tid)
                elif op == "ROLL":
                    pos = [i for i, (k, v) in enumerate(history[tid]) if k == "SAVE" and v == arg]
                    if pos:
                        truncate_history(tid, pos[-1])
                    else:
                        truncate_history(tid, 0)
                        status[tid] = "ABORTED"
                elif op == "COMMIT":
                    committed_quota += sum(v for k, v in history[tid] if k == "WORK")
                    history[tid].clear()
                    status[tid] = "COMMITTED"

            recomputed = {
                "status": status,
                "free_quota": current_free(),
                "penalties": penalties,
                "locks": {f"L{i}": (current_owner(f"L{i}") or "-") for i in range(1, 5)},
            }
            self.assertEqual(expected, recomputed)

    def test_lineage_by_sqlite_and_topological_relaxation(self):
        for _, text, expected, _ in self.cases_of("lineage"):
            cutoff = int(re.search(r"截至第 (\d+) 日结束", text).group(1))
            s_sec = text.split("表一 源数据表 初始标签串\n", 1)[1].split("\n表二 ", 1)[0]
            j_sec = text.split("上游表列表（以 + 连接）\n", 1)[1].split("\n表三 ", 1)[0]
            r_sec = text.split("表三 作业回滚单 作业号 回滚日\n", 1)[1].split("\n表四 ", 1)[0]
            w_sec = text.split("表四 合规豁免单 豁免号 数据表 豁免标签 生效日 到期日 撤销日\n", 1)[1].split(
                "\n规则如下：", 1
            )[0]
            queried = re.search(r"待查衍生表：([D\d ]+)", text).group(1).split()

            con = sqlite3.connect(":memory:")
            try:
                con.executescript(
                    """
                    CREATE TABLE sources(id TEXT PRIMARY KEY, tags TEXT);
                    CREATE TABLE jobs(jid TEXT PRIMARY KEY, dst TEXT, mode TEXT, day INT, inputs TEXT);
                    CREATE TABLE rollbacks(jid TEXT, rday INT);
                    CREATE TABLE waivers(wid TEXT, node TEXT, tag TEXT, gday INT, eday INT, rev TEXT);
                    """
                )
                con.executemany(
                    "INSERT INTO sources VALUES (?,?)",
                    [line.split() for line in s_sec.strip().splitlines()],
                )
                con.executemany(
                    "INSERT INTO jobs VALUES (?,?,?,?,?)",
                    [
                        (a, b, c, int(d), e)
                        for a, b, c, d, e in (line.split() for line in j_sec.strip().splitlines())
                    ],
                )
                if r_sec.strip():
                    con.executemany(
                        "INSERT INTO rollbacks VALUES (?,?)",
                        [(a, int(b)) for a, b in (line.split() for line in r_sec.strip().splitlines())],
                    )
                if w_sec.strip():
                    con.executemany(
                        "INSERT INTO waivers VALUES (?,?,?,?,?,?)",
                        [
                            (a, b, c, int(d), int(e), f)
                            for a, b, c, d, e, f in (line.split() for line in w_sec.strip().splitlines())
                        ],
                    )

                exempt = {}
                for node, tag in con.execute(
                    """
                    SELECT DISTINCT node, tag FROM waivers
                    WHERE gday <= ? AND ? < eday AND (rev = '-' OR CAST(rev AS INT) > ?)
                    """,
                    (cutoff, cutoff, cutoff),
                ):
                    exempt.setdefault(node, set()).add(tag)

                valid_jobs = con.execute(
                    """
                    SELECT jid, dst, mode, day, inputs FROM jobs
                    WHERE day <= ?
                      AND jid NOT IN (SELECT jid FROM rollbacks WHERE rday <= ?)
                    """,
                    (cutoff, cutoff),
                ).fetchall()

                chosen = {}
                for jid, dst, mode, day, ins in valid_jobs:
                    if dst not in chosen or day > chosen[dst][2]:
                        chosen[dst] = (jid, mode, day, ins.split("+"))

                net = {
                    sid: set(tags) - exempt.get(sid, set())
                    for sid, tags in con.execute("SELECT id, tags FROM sources")
                }
                for dst in chosen:
                    net[dst] = set()

                # Iterative relaxation to fixed point
                changed = True
                steps = 0
                while changed:
                    changed = False
                    steps += 1
                    self.assertLess(steps, 30, "Cycle detected in lineage graph")
                    for dst, (_, mode, _, ins) in chosen.items():
                        merged = set().union(*(net[u] for u in ins))
                        if mode == "anon":
                            merged -= {"P"}
                        elif mode == "degeo":
                            merged -= {"G"}
                        elif mode == "agg":
                            merged -= {"G", "P"}
                        cleaned = merged - exempt.get(dst, set())
                        if cleaned != net[dst]:
                            net[dst] = cleaned
                            changed = True

                recomputed = [
                    [q, chosen[q][0], "".join(sorted(net[q])) or "CLEAN"] for q in queried
                ]
                self.assertEqual(expected, recomputed)
            finally:
                con.close()

    def test_patterns_by_li_martingale_overlap_theorem(self):
        for _, text, expected, _ in self.cases_of("patterns"):
            wa, wb, wc = map(
                int,
                re.search(r"P\(A\)=(\d+)/10、P\(B\)=(\d+)/10、P\(C\)=(\d+)/10", text).groups(),
            )
            pat_p, pat_q = re.search(r'P="([ABC]{4})" 与 Q="([ABC]{4})"', text).groups()
            inv_p = {"A": Fraction(10, wa), "B": Fraction(10, wb), "C": Fraction(10, wc)}

            def lead(u, v):
                """Conway-Li martingale overlap number (U : V) for biased alphabet."""
                total = Fraction(0)
                for k in range(1, 5):
                    if u[4 - k :] == v[:k]:
                        term = Fraction(1)
                        for ch in v[:k]:
                            term *= inv_p[ch]
                        total += term
                return total

            pp = lead(pat_p, pat_p)
            pq = lead(pat_p, pat_q)
            qp = lead(pat_q, pat_p)
            qq = lead(pat_q, pat_q)

            # By Li's (1980) optional stopping theorem:
            # E[tau] = win_p * (P:P) + (1 - win_p) * (Q:P) = win_p * (P:Q) + (1 - win_p) * (Q:Q)
            num_win = qq - qp
            den_win = (pp - pq) + (qq - qp)
            win_p = num_win / den_win
            race_steps = win_p * pp + (1 - win_p) * qp

            self.assertGreater(win_p, Fraction(1, 2))
            self.assertEqual(
                expected,
                {
                    "solo_p": _ratio(pp),
                    "win_p": _ratio(win_p),
                    "race_steps": _ratio(race_steps),
                },
            )

    def test_fold_by_3d_rigid_plane_reflections(self):
        for _, text, expected, _ in self.cases_of("fold"):
            folds = re.findall(
                r"^\d\. 沿(竖直|水平)折痕 ([xy]) = (-?\d+)，将 ([xy]) (<|>=) -?\d+ 一侧(向上|向下)翻折",
                text,
                re.M,
            )
            self.assertEqual(len(folds), 4)
            ty, tx, pk = map(
                int,
                re.search(
                    r"世界坐标格 \(y=(-?\d+), x=(-?\d+)\) 处从正上方竖直向下用针刺穿最顶上的 (\d+) 层纸",
                    text,
                ).groups(),
            )

            # Track each of the 48 cells independently in 3D space: [orig_r, orig_c, cur_y, cur_x, cur_z, normal_z]
            sheets = [[r, c, r, c, 0, 1] for r in range(6) for c in range(8)]
            for _, axis_var, k_str, _, cmp_op, up_down in folds:
                k = int(k_str)
                z_vals = [pt[4] for pt in sheets]
                z_hinge = (max(z_vals) + 1) if up_down == "向上" else (min(z_vals) - 1)
                for pt in sheets:
                    coord = pt[3] if axis_var == "x" else pt[2]
                    moves = (coord < k) if cmp_op == "<" else (coord >= k)
                    if moves:
                        if axis_var == "x":
                            pt[3] = 2 * k - 1 - pt[3]
                        else:
                            pt[2] = 2 * k - 1 - pt[2]
                        pt[4] = 2 * z_hinge - pt[4]
                        pt[5] = -pt[5]

            here = [pt for pt in sheets if pt[2] == ty and pt[3] == tx]
            # Sort strictly from highest z (topmost) to lowest z (bottommost)
            self.assertEqual(len({pt[4] for pt in here}), len(here))
            here.sort(key=lambda pt: pt[4], reverse=True)
            pierced_pts = here[:pk]

            # Count 4-connected components on unfolded 6x8 sheet via Disjoint-Set Union (Union-Find)
            coords = [(pt[0], pt[1]) for pt in pierced_pts]
            parent = {p: p for p in coords}

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            for i, (r1, c1) in enumerate(coords):
                for r2, c2 in coords[:i]:
                    if abs(r1 - r2) + abs(c1 - c2) == 1:
                        parent[find((r1, c1))] = find((r2, c2))
            n_comp = len({find(p) for p in coords})

            recomputed = {
                "depth": len(here),
                "pierced": [[pt[0], pt[1], "U" if pt[5] == 1 else "D"] for pt in pierced_pts],
                "unfolded_components": n_comp,
            }
            self.assertEqual(expected, recomputed)

    def test_morph_by_regex_grammar_and_rule_transducer(self):
        pairs = [("p", "b"), ("t", "d"), ("k", "g"), ("s", "z")]
        vless = {a for a, _ in pairs}
        vced = {b for _, b in pairs}
        obs_set = vless | vced
        voice_of = {a: b for a, b in pairs} | {b: b for _, b in pairs}
        devoice_of = {b: a for a, b in pairs} | {a: a for a, _ in pairs}

        all_stems = [
            c1 + v1 + c2 for c1 in "mnrl" for v1 in "aeoi" for c2 in "pbtdkg"
        ] + [
            c1 + v1 + c2 + v2 + c3
            for c1 in "mnrl"
            for v1 in "aeo"
            for c2 in "nrltdk"
            for v2 in "iu"
            for c3 in "pbtdkg"
        ]
        self.assertEqual(len(all_stems), 960)

        for s, text, expected, _ in self.cases_of("morph"):
            pl_suf = re.search(r"PL（复数）=-(V[a-z])", text).group(1)
            loc_suf = re.search(r"LOC（位格）=-([a-z]V)", text).group(1)
            abl_suf = re.search(r"ABL（离格）=-([a-z]V)", text).group(1)
            ins_suf = re.search(r"INS（具格）=-([a-z]V)", text).group(1)
            suf_table = {"NOM": "", "PL": pl_suf, "LOC": loc_suf, "ABL": abl_suf, "INS": ins_suf}

            def derive(stem, case_key):
                raw_suf = suf_table[case_key]
                last_v = re.findall(r"[aeiou]", stem)[-1]
                s1 = raw_suf.replace("V", "e" if last_v in "ei" else "a")
                if re.fullmatch(r"[mnrl][aeo][nrltdk][iu][pbtdkg]", stem) and re.match(r"^[aeiou]", s1):
                    w = stem[:3] + stem[4] + s1
                else:
                    w = stem + s1
                # At most 2-consonant clusters exist; apply regressive assimilation via regex callback
                w = re.sub(
                    r"([pbtdkgsz])([pbtdkgsz])",
                    lambda m: (voice_of[m.group(1)] if m.group(2) in vced else devoice_of[m.group(1)])
                    + m.group(2),
                    w,
                )
                if w[-1] in vced:
                    w = w[:-1] + devoice_of[w[-1]]
                self.assertTrue(all(ch in "aeioumnrlpbtdkgsz" for ch in w) and len(obs_set) == 8)
                return w

            noun_obs = {}
            for nid, body in re.findall(r"^(N[1-5])：(.+)$", text, re.M):
                noun_obs[nid] = dict(item.split("=") for item in body.split("，"))
            self.assertEqual(len(noun_obs), 5)

            queries = re.findall(r"(N[1-5]) 的 (NOM|PL|LOC|ABL|INS)", text)
            self.assertEqual(len(queries), 6)

            recomputed = []
            saw_neutralized_ambig_stem = False
            for nid, qcase in queries:
                compat = [
                    st
                    for st in all_stems
                    if all(derive(st, ck) == val for ck, val in noun_obs[nid].items())
                ]
                self.assertGreaterEqual(len(compat), 1, msg=f"seed={s} {nid} had empty stem set")
                forms = {derive(st, qcase) for st in compat}
                if len(compat) >= 2 and len(forms) == 1:
                    saw_neutralized_ambig_stem = True
                recomputed.append("AMBIG" if len(forms) > 1 else forms.pop())

            self.assertTrue(saw_neutralized_ambig_stem, msg=f"seed={s} missing neutralization case")
            self.assertIn("AMBIG", recomputed)
            self.assertEqual(expected, recomputed)

    def test_edge_cases_empty_and_ties_coverage(self):
        # Verify empty-set, tie-breaking, and minimal-witness cases are exercised across SEEDS.
        saw_design_tie = any(
            len(expected["first_probes"]) >= 2 for _, _, expected, _ in self.cases_of("design")
        )
        self.assertTrue(saw_design_tie, "Expected tied optimal root probes in prism_design")

        saw_empty_witness = False
        saw_manhattan_tie = False
        for _, text, expected, _ in self.cases_of("bitvec"):
            for rid, pre, lhs_s, rhs_s in re.findall(
                r"^(R[1-4]) \| 前提：(.+?) \| LHS = (.+?) \| RHS = (.+)$", text, re.M
            ):
                info = expected[rid]
                if info["ok"] and info["witness"] == [] and info["fails"] == 0:
                    saw_empty_witness = True
                elif not info["ok"]:
                    xlo, xhi, ylo, yhi = map(
                        int,
                        re.fullmatch(
                            r"(-?\d+) <= x <= (-?\d+) 且 (-?\d+) <= y <= (-?\d+)", pre.strip()
                        ).groups(),
                    )
                    bad = [
                        (x, y)
                        for x in range(xlo, xhi + 1)
                        for y in range(ylo, yhi + 1)
                        if _BitvecParser(lhs_s).eval({"x": x, "y": y})
                        != _BitvecParser(rhs_s).eval({"x": x, "y": y})
                    ]
                    min_norm = min(abs(x) + abs(y) for x, y in bad)
                    at_min_norm = [(x, y) for x, y in bad if abs(x) + abs(y) == min_norm]
                    if len(at_min_norm) >= 2:
                        saw_manhattan_tie = True
                        self.assertEqual(info["witness"], list(min(at_min_norm)))
        self.assertTrue(saw_empty_witness, "Expected empty counterexample witness []")
        self.assertTrue(saw_manhattan_tie, "Expected Manhattan-norm tie broken by (x, y)")

        saw_clean_lineage = any(
            any(row[2] == "CLEAN" for row in expected)
            for _, _, expected, _ in self.cases_of("lineage")
        )
        self.assertTrue(saw_clean_lineage, "Expected CLEAN empty tag set in prism_lineage")


if __name__ == "__main__":
    unittest.main()
