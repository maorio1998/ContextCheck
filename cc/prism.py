"""Nine v3 problems (prefix: prism) spanning the nine v2 categories.

Each task targets a reasoning or modeling blind spot not covered by existing v1/v2 suites:

1. prism_causal (data, budget 8192):
   - Measures: Pearl causal hierarchy (observational conditioning vs do-intervention vs
     3-step abduction-action-prediction counterfactuals) and M-bias collider recognition.
   - Common errors: Controlling for all pre-treatment variables (opening the M-bias collider),
     or computing 1 - P(Y=1|do(X=0))/P(Y=1|do(X=1)) instead of individual counterfactual PN
     under cross-world exogenous coupling.
   - Oracle & bounds: Exact rational enumeration over 32 exogenous binary worlds; guaranteed
     strictly positive probability in every (W1, W2, X) cell and P(X=1, Y=1) > 0.

2. prism_design (science, budget 8192):
   - Measures: Active adaptive experimental design (minimax AND-OR decision tree) vs static
     batch design under irreversible pH regime incompatibility and 3-step sample degradation.
   - Common errors: Picking the greedy maximum-entropy / minimum-max-bucket probe at step 1,
     ignoring pH incompatibility down one branch, or confusing average cost with worst-case cost.
   - Oracle & bounds: Exact subset scan for static_min and memoized minimax recursion over
     (hypothesis_mask, regime_lock, steps_used) for adaptive_min; filtered so adaptive_min < static_min
     and naive 1-step greedy split fails at the root.

3. prism_bitvec (coding, budget 8192):
   - Measures: Fixed-width 6-bit two's-complement bit-vector semantics (wrapping arithmetic,
     arithmetic vs logical right shifts, -32 self-negation) and formal counterexample synthesis.
   - Common errors: Assuming unbounded Python integers, missing x = -32 wraparound, confusing
     ashr with truncating division on negative integers, or miscounting failing (x, y) pairs.
   - Oracle & bounds: Exhaustive evaluation over all 4,096 pairs in [-32, 31]^2 using 6-bit
     unsigned bitmasks; deterministic minimum-norm witness tie-breaking (|x|+|y|, x, y).

4. prism_byzantine (reasoning, budget 8192):
   - Measures: Distributed epistemic reasoning under Byzantine equivocation (conflicting messages
     to different peers + fabricated report rows) coupled with an honest-to-honest drop budget.
   - Common errors: Assuming value conflicts only blame the sender (ignoring lying receivers),
     forgetting to subtract drops in the Byzantine node's row/column against the drop budget,
     or trusting a single uncontradicted value reported solely by a Byzantine suspect.
   - Oracle & bounds: Constructive multi-suspect audit matrix verified by exact honest-submatrix
     consistency and free-variable world counting over {0, 1, 2}.

5. prism_saga (workflow, budget 8192):
   - Measures: Multi-transaction Saga state tracking with nested savepoint stacks, priority lock
     preemption back to pre-lock savepoints, quota rollback, and monotonic sunk penalties.
   - Common errors: Rolling a preempted transaction back to its latest savepoint instead of the
     latest savepoint prior to acquiring the contested lock, forgetting to pop inner savepoints,
     or double-counting/reverting sunk WORK penalties across nested rollbacks.
   - Oracle & bounds: Deterministic step-by-step state machine with immutable savepoint snapshots.

6. prism_lineage (context, budget 10240):
   - Measures: Multi-hop DAG lineage reconstruction under job rebuilds, cutoff-bounded rollbacks,
     transform-mode tag filtering (raw/anon/agg), and bitemporal compliance waivers.
   - Common errors: Merging inputs across superseded or rolled-back builds, misapplying strict
     vs inclusive date boundaries on expire_day / revoke_day / rollback_day, or failing to
     apply waivers at intermediate DAG nodes before downstream propagation.
   - Oracle & bounds: Acyclic 4-tier lineage graph (~170 shuffled records across 4 tables)
     with unique active run_day per derived dataset and memoized recursive tag resolution.

7. prism_patterns (math, budget 8192):
   - Measures: Absorbing Markov chains / martingale stopping times for racing overlapping string
     patterns over a biased 3-letter alphabet (Penney's paradox with non-uniform weights).
   - Common errors: Memoryless fallacy P(P)/(P(P)+P(Q)), forgetting self-overlap in E[tau_P],
     using fair-coin powers instead of reciprocal symbol probabilities, or transposing P:Q and Q:P.
   - Oracle & bounds: Exact rational Gaussian elimination over the Aho-Corasick prefix DFA;
     patterns selected to exhibit counter-intuitive Penney reversal (prob(P) <= prob(Q), win_p > 1/2).

8. prism_fold (spatial, budget 8192):
   - Measures: Non-abelian layer-stack permutation and normal-vector orientation flips under
     asymmetric multi-step paper folding, partial-depth needle piercing, and unfolding topology.
   - Common errors: Appending moved multi-layer stacks without reversing their internal vertical
     order, swapping over-top vs under-bottom concatenation order, or miscounting unfolded components.
   - Oracle & bounds: Exact cell-stack list simulation on a 6x8 grid with 4 valid folds and depth >= 6.

9. prism_morph (language, budget 8192):
   - Measures: Rule-order sensitivity (counter-bleeding vowel harmony + syncope feeding voicing
     assimilation), underlying stem set reconstruction, and phonological neutralization vs ambiguity.
   - Common errors: Applying syncope before harmony, picking a single underlying stem greedily
     when multiple stems fit observations, or marking a query AMBIG when downstream assimilation
     neutralizes all candidate stems into one identical surface form.
   - Oracle & bounds: Closed 960-stem phonotactic lexicon; exact forward transducer filtering.
"""

from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import json
import random


def _frac(val):
    v = Fraction(val)
    return [v.numerator, v.denominator]


# ---------------------------------------------------------------------------
# 1. prism_causal (data)
# ---------------------------------------------------------------------------


def _eval_causal_world(u, cfg):
    u1, u2, u3, u4, u5 = u
    w_conf = u3 if cfg["conf_pos"] else 1 - u3
    w_coll = max(u1, u2) if cfg["coll_or"] else min(u1, u2)
    if cfg["conf_is_w1"]:
        w1, w2 = w_conf, w_coll
    else:
        w1, w2 = w_coll, w_conf

    def run_from_x(x_val):
        m_val = (1 - u4) if x_val == 1 else u5
        score = cfg["cx"] * x_val + cfg["cm"] * m_val + cfg["cw"] * w_conf - cfg["cu"] * u2
        y_val = 1 if score >= cfg["thr"] else 0
        return m_val, y_val

    base_x = max(u1, w_conf) if cfg["x_or"] else (1 - min(u1, w_conf))
    obs_x = u5 if u4 == 1 else base_x
    obs_m, obs_y = run_from_x(obs_x)
    _, y_do0 = run_from_x(0)
    _, y_do1 = run_from_x(1)
    return w1, w2, obs_x, obs_m, obs_y, y_do0, y_do1


def _causal(r):
    for _ in range(300):
        priors = [r.choice([2, 3, 4, 6, 7, 8]) for _ in range(5)]
        cfg = {
            "conf_is_w1": r.choice([True, False]),
            "conf_pos": r.choice([True, False]),
            "coll_or": r.choice([True, False]),
            "x_or": r.choice([True, False]),
            "cx": r.choice([1, 2]),
            "cm": r.choice([1, 2]),
            "cw": r.choice([2, 3]),
            "cu": r.choice([2, 3]),
            "thr": r.choice([2, 3]),
        }
        rows = []
        for bits in product((0, 1), repeat=5):
            prob = Fraction(1, 1)
            for b, p in zip(bits, priors):
                prob *= Fraction(p if b else 10 - p, 10)
            rows.append((prob, *_eval_causal_world(bits, cfg)))

        # Verify strict positivity for every (W1, W2, X) cell.
        cell_mass = {}
        for prob, w1, w2, x, _, _, _, _ in rows:
            cell_mass[w1, w2, x] = cell_mass.get((w1, w2, x), Fraction(0)) + prob
        if len(cell_mass) < 8 or any(v <= 0 for v in cell_mass.values()):
            continue

        ate = sum(prob * (y1 - y0) for prob, _, _, _, _, _, y0, y1 in rows)
        if ate == 0:
            continue

        def adjusted(key):
            strata = {}
            for prob, w1, w2, x, _, y, _, _ in rows:
                if key == "NONE":
                    s = ()
                elif key == "W1":
                    s = (w1,)
                elif key == "W2":
                    s = (w2,)
                else:
                    s = (w1, w2)
                entry = strata.setdefault(s, [Fraction(0), Fraction(0), Fraction(0), Fraction(0)])
                # [mass_x0, y_x0, mass_x1, y_x1]
                if x == 0:
                    entry[0] += prob
                    entry[1] += prob * y
                else:
                    entry[2] += prob
                    entry[3] += prob * y
            total = Fraction(0)
            for m0, y0_sum, m1, y1_sum in strata.values():
                s_mass = m0 + m1
                total += s_mass * (y1_sum / m1 - y0_sum / m0)
            return total

        keys = ["NONE", "W1", "W2", "W1+W2"]
        ests = {k: adjusted(k) for k in keys}
        valid_pre = [k for k in keys if ests[k] == ate]
        want_valid = ["W1"] if cfg["conf_is_w1"] else ["W2"]
        if valid_pre != want_valid:
            continue
        if ests["W1+W2"] == ate or ests["NONE"] == ate:
            continue

        xy11_mass = sum(prob for prob, _, _, x, _, y, _, _ in rows if x == 1 and y == 1)
        if xy11_mass == 0:
            continue
        nec_mass = sum(prob for prob, _, _, x, _, y, y0, _ in rows if x == 1 and y == 1 and y0 == 0)
        pn = nec_mass / xy11_mass
        if not (0 < pn < 1):
            continue

        # Check that naive interventional ratio 1 - P(Y=1|do(0))/P(Y=1|do(1)) differs from pn.
        py1_do1 = sum(prob * y1 for prob, *_, y1 in rows)
        py1_do0 = sum(prob * y0 for prob, *_, y0, _ in rows)
        if py1_do1 > 0 and (1 - py1_do0 / py1_do1) == pn:
            continue
        break
    else:
        raise RuntimeError("Failed to generate prism_causal instance")

    conf_var = "W1" if cfg["conf_is_w1"] else "W2"
    coll_var = "W2" if cfg["conf_is_w1"] else "W1"
    conf_expr = "U3" if cfg["conf_pos"] else "1 - U3"
    coll_expr = "max(U1, U2)" if cfg["coll_or"] else "min(U1, U2)"
    w_lines = (
        [f"W1 = {conf_expr}", f"W2 = {coll_expr}"]
        if cfg["conf_is_w1"]
        else [f"W1 = {coll_expr}", f"W2 = {conf_expr}"]
    )
    base_x_expr = f"max(U1, {conf_var})" if cfg["x_or"] else f"1 - min(U1, {conf_var})"
    eq_lines = [
        *w_lines,
        f"X = U5（若 U4 == 1），否则为 {base_x_expr}",
        "M = 1 - U4（若 X == 1），否则为 U5",
        f"Y = 1（若 {cfg['cx']}*X + {cfg['cm']}*M + {cfg['cw']}*{conf_var} - {cfg['cu']}*U2 >= {cfg['thr']}），否则为 0",
    ]
    prior_str = "、".join(f"P(U{i + 1}=1)={p}/10" for i, p in enumerate(priors))
    prompt = (
        "一个结构因果模型含五个相互独立的二元外生背景变量 U1..U5（取值 0 或 1），先验概率依次为 "
        + prior_str
        + "。五个可观测变量 W1、W2、X、M、Y 由以下确定性结构方程按拓扑顺序生成：\n"
        + "\n".join(eq_lines)
        + "\n定义干预 do(X=x) 为保持外生背景 (U1..U5) 不变，仅将 X 的结构方程替换为常数 x，再按原方程重算下游变量 M 与 Y。"
        "对前置观测子集 S ∈ {NONE, W1, W2, W1+W2}（NONE 表示空集，不作分层），定义分层调整估计量\n"
        "Δ(S) = ∑_s P(S=s) * [P(Y=1 | X=1, S=s) - P(Y=1 | X=0, S=s)]。\n"
        "请计算四项结果：\n"
        "1. ate：平均因果效应 P(Y=1 | do(X=1)) - P(Y=1 | do(X=0))；\n"
        "2. pre_both：同时控制两个前置变量的分层调整值 Δ(W1+W2)；\n"
        "3. valid_pre：从 [\"NONE\", \"W1\", \"W2\", \"W1+W2\"] 中选出所有满足 Δ(S) == ate 的子集代号，按原列表顺序组成字符串数组；\n"
        "4. pn：反事实必要概率 P(Y_{do(X=0)} = 0 | X=1, Y=1)，即在观测到实际 X=1 且 Y=1 的条件下，"
        "同一外生背景世界中若当初实施 do(X=0) 会使 Y 变为 0 的条件概率。\n"
        "所有有理数均用最简整数对 [分子, 分母] 表示，分母取正整数，零表示为 [0, 1]。"
        "输出包含键 ate、pre_both、valid_pre、pn 的 JSON 对象。"
    )
    expected = {
        "ate": _frac(ate),
        "pre_both": _frac(ests["W1+W2"]),
        "valid_pre": valid_pre,
        "pn": _frac(pn),
    }
    return prompt, expected


# ---------------------------------------------------------------------------
# 2. prism_design (science)
# ---------------------------------------------------------------------------


def _solve_design(matrix, costs, modes):
    n_hyp = len(matrix)
    n_probes = len(costs)

    # Static minimum over subsets of size 1..3 without mixing A and B.
    static_min = None
    for size in (1, 2, 3):
        for comb in combinations(range(n_probes), size):
            chosen_modes = {modes[j] for j in comb}
            if "A" in chosen_modes and "B" in chosen_modes:
                continue
            signatures = {tuple(matrix[h][j] for j in comb) for h in range(n_hyp)}
            if len(signatures) == n_hyp:
                c = sum(costs[j] for j in comb)
                if static_min is None or c < static_min:
                    static_min = c

    INF = 10**9

    @lru_cache(maxsize=None)
    def minimax(mask, lock, steps_left):
        if mask & (mask - 1) == 0:
            return 0
        if steps_left == 0:
            return INF
        best = INF
        for j in range(n_probes):
            mj = modes[j]
            if (lock == "A" and mj == "B") or (lock == "B" and mj == "A"):
                continue
            next_lock = lock if mj == "N" else mj
            buckets = [0, 0, 0]
            for h in range(n_hyp):
                if (mask >> h) & 1:
                    buckets[matrix[h][j]] |= 1 << h
            non_empty = [b for b in buckets if b]
            # If probe j fails to split mask at all, it cannot improve identification.
            if len(non_empty) <= 1:
                continue
            worst_sub = 0
            for b in non_empty:
                sub = minimax(b, next_lock, steps_left - 1)
                if sub > worst_sub:
                    worst_sub = sub
                if costs[j] + worst_sub >= best:
                    break
            if worst_sub < INF and costs[j] + worst_sub < best:
                best = costs[j] + worst_sub
        return best

    full_mask = (1 << n_hyp) - 1
    adaptive_min = minimax(full_mask, "N", 3)
    if adaptive_min >= INF:
        return static_min, None, []

    first_probes = []
    for j in range(n_probes):
        mj = modes[j]
        next_lock = "N" if mj == "N" else mj
        buckets = [0, 0, 0]
        for h in range(n_hyp):
            buckets[matrix[h][j]] |= 1 << h
        non_empty = [b for b in buckets if b]
        if len(non_empty) <= 1:
            continue
        worst_sub = max(minimax(b, next_lock, 2) for b in non_empty)
        if costs[j] + worst_sub == adaptive_min:
            first_probes.append(f"P{j + 1}")
    return static_min, adaptive_min, first_probes


def _design(r):
    n_hyp, n_probes = 8, 7
    for _ in range(600):
        modes = ["N", "N", "N", "A", "A", "B", "B"]
        r.shuffle(modes)
        costs = [r.randint(2, 9) for _ in range(n_probes)]
        matrix = [[r.choice((0, 1, 2)) for _ in range(n_probes)] for _ in range(n_hyp)]
        static_min, adaptive_min, first_probes = _solve_design(matrix, costs, modes)
        if static_min is None or adaptive_min is None:
            continue
        if not (adaptive_min < static_min):
            continue
        # Ensure naive 1-step greedy split (min max-bucket-size, tie-broken by min cost) is suboptimal!
        root_scores = []
        for j in range(n_probes):
            counts = [0, 0, 0]
            for h in range(n_hyp):
                counts[matrix[h][j]] += 1
            root_scores.append((max(counts), costs[j], f"P{j + 1}"))
        min_pair = min(s[:2] for s in root_scores)
        greedy = {pid for mb, c, pid in root_scores if (mb, c) == min_pair}
        if greedy & set(first_probes):
            continue
        break
    else:
        raise RuntimeError("Failed to generate prism_design instance")

    probe_lines = [f"P{j + 1} {modes[j]} {costs[j]}" for j in range(n_probes)]
    hyp_lines = [
        f"H{h + 1} " + " ".join(str(matrix[h][j]) for j in range(n_probes)) for h in range(n_hyp)
    ]
    prompt = (
        "实验室有一份未知单一样本，它必为候选物质 H1..H8 中的某一种。现有七种诊断试剂 P1..P7，"
        "每种试剂给出酸碱属性（N 中性、A 酸性、B 碱性）与单次整数成本，并对每种候选物质产生确定性读数 0、1 或 2。\n"
        "表一 试剂 属性 成本\n"
        + "\n".join(probe_lines)
        + "\n表二 候选物质 P1 P2 P3 P4 P5 P6 P7\n"
        + "\n".join(hyp_lines)
        + "\n样本存在两项物理限制：\n"
        "1. 酸碱互斥：同一份样本全程不能既滴加过 A 类试剂又滴加过 B 类试剂；N 类试剂可与任意类别按任意先后共存，同类多个试剂也可共存。\n"
        "2. 样本退化：全程最多只能执行 3 次滴加（重复滴加同种试剂读数不变，且同样消耗滴加次数与成本）。\n"
        "比较两种实验设计：\n"
        "- 静态批量方案：在观察任何读数前一次性选定不超过 3 次彼此兼容（不同时含 A 和 B）的试剂组合，总成本为所选试剂成本之和，"
        "要求八种物质在这些试剂上的读数组合两两不同。\n"
        "- 自适应序贯方案：按决策树逐次选择下一种兼容试剂，每次根据已有读数缩小剩余可能物质集合；"
        "一旦当前分支剩余可能物质只剩 1 种，立即停止并不再产生后续成本。要求在至多 3 步内使每种真实物质都能被唯一辨识，"
        "该方案的评估指标为八种真实物质中路径总成本的最大值（最坏情况总成本）。\n"
        "输出 JSON 对象，static_min 为静态批量方案的最小总成本（整数），adaptive_min 为自适应序贯方案的最小最坏情况总成本（整数），"
        "first_probes 为所有能达到 adaptive_min 的最优自适应方案中第一步可选试剂代号按 P1..P7 升序排列的字符串数组。"
    )
    return prompt, {
        "static_min": static_min,
        "adaptive_min": adaptive_min,
        "first_probes": first_probes,
    }


# ---------------------------------------------------------------------------
# 3. prism_bitvec (coding)
# ---------------------------------------------------------------------------


def _u6(x):
    return x & 0x3F


def _s6(u):
    u &= 0x3F
    return u - 64 if u >= 32 else u


def _bv_ops():
    return {
        "add": lambda a, b: _s6(_u6(a) + _u6(b)),
        "sub": lambda a, b: _s6(_u6(a) - _u6(b)),
        "neg": lambda a: _s6(-_u6(a)),
        "and": lambda a, b: _s6(_u6(a) & _u6(b)),
        "or": lambda a, b: _s6(_u6(a) | _u6(b)),
        "xor": lambda a, b: _s6(_u6(a) ^ _u6(b)),
        "not": lambda a: _s6(~_u6(a)),
        "shl": lambda a, k: _s6(_u6(a) << k),
        "ashr": lambda a, k: a >> k,
        "lshr": lambda a, k: _s6(_u6(a) >> k),
    }


def _bitvec_templates(r):
    ops = _bv_ops()
    c1 = r.randint(3, 13) * r.choice([-1, 1])
    lo_c, hi_c = r.randint(-20, -17), r.randint(16, 19)
    ymax_d = r.randint(1, 3)
    ymax_e = r.randint(2, 5)
    lo_f, hi_f = r.randint(-13, -10), r.randint(11, 14)
    yhi_f = r.randint(5, 8)

    items = [
        # A: Always equivalent mod 64 carry-shift decomposition
        (
            "-32 <= x <= 31 且 -32 <= y <= 31",
            lambda x, y: True,
            f"add(add(x, y), {c1})",
            lambda x, y, c=c1: ops["add"](ops["add"](x, y), c),
            f"add(sub(shl(or(x, y), 1), xor(x, y)), {c1})",
            lambda x, y, c=c1: ops["add"](ops["sub"](ops["shl"](ops["or"](x, y), 1), ops["xor"](x, y)), c),
        ),
        # B: Always equivalent conditional two's-complement negation controlled by sign of y
        (
            "-32 <= x <= 31 且 -32 <= y <= 31",
            lambda x, y: True,
            "xor(add(x, ashr(y, 5)), ashr(y, 5))",
            lambda x, y: ops["xor"](ops["add"](x, ops["ashr"](y, 5)), ops["ashr"](y, 5)),
            "sub(xor(x, ashr(y, 5)), ashr(y, 5))",
            lambda x, y: ops["sub"](ops["xor"](x, ops["ashr"](y, 5)), ops["ashr"](y, 5)),
        ),
        # C: Fails on overflow in (x + y) >>a 1
        (
            f"{lo_c} <= x <= {hi_c} 且 {lo_c} <= y <= {hi_c}",
            lambda x, y, lo=lo_c, hi=hi_c: lo <= x <= hi and lo <= y <= hi,
            "add(and(x, y), ashr(xor(x, y), 1))",
            lambda x, y: ops["add"](ops["and"](x, y), ops["ashr"](ops["xor"](x, y), 1)),
            "ashr(add(x, y), 1)",
            lambda x, y: ops["ashr"](ops["add"](x, y), 1),
        ),
        # D: Fails on x in {-31, -27, -23, -19} due to missing sign-extension before lshr(..., 4)
        (
            f"-32 <= x <= 31 且 0 <= y <= {ymax_d}",
            lambda x, y, ym=ymax_d: 0 <= y <= ym,
            "add(ashr(add(x, lshr(ashr(x, 5), 4)), 2), y)",
            lambda x, y: ops["add"](
                ops["ashr"](ops["add"](x, ops["lshr"](ops["ashr"](x, 5), 4)), 2), y
            ),
            "add(ashr(add(x, lshr(x, 4)), 2), y)",
            lambda x, y: ops["add"](ops["ashr"](ops["add"](x, ops["lshr"](x, 4)), 2), y),
        ),
        # E: Fails solely at x == -32 because neg(-32) == -32 remains negative
        (
            f"-32 <= x <= -1 且 1 <= y <= {ymax_e}",
            lambda x, y, ym=ymax_e: -32 <= x <= -1 and 1 <= y <= ym,
            "ashr(xor(neg(x), y), 5)",
            lambda x, y: ops["ashr"](ops["xor"](ops["neg"](x), y), 5),
            "ashr(y, 5)",
            lambda x, y: ops["ashr"](y, 5),
        ),
        # F: Fails when x + y falls outside [-16, 15] due to shl(..., 1) dropping bit 5
        (
            f"{lo_f} <= x <= {hi_f} 且 0 <= y <= {yhi_f}",
            lambda x, y, lo=lo_f, hi=hi_f, yh=yhi_f: lo <= x <= hi and 0 <= y <= yh,
            "add(x, y)",
            lambda x, y: ops["add"](x, y),
            "ashr(shl(add(x, y), 1), 1)",
            lambda x, y: ops["ashr"](ops["shl"](ops["add"](x, y), 1), 1),
        ),
    ]
    chosen_eq = [r.choice(items[:2])]
    chosen_neq = r.sample(items[2:], 3)
    picked = chosen_eq + chosen_neq
    r.shuffle(picked)
    return picked


def _bitvec(r):
    picked = _bitvec_templates(r)
    rule_blocks = []
    expected = {}
    for idx, (pre_str, pre_fn, lhs_str, lhs_fn, rhs_str, rhs_fn) in enumerate(picked, 1):
        rid = f"R{idx}"
        bad = []
        for x in range(-32, 32):
            for y in range(-32, 32):
                if pre_fn(x, y) and lhs_fn(x, y) != rhs_fn(x, y):
                    bad.append((abs(x) + abs(y), x, y))
        bad.sort()
        rule_blocks.append(f"{rid} | 前提：{pre_str} | LHS = {lhs_str} | RHS = {rhs_str}")
        if not bad:
            expected[rid] = {"ok": True, "fails": 0, "witness": []}
        else:
            _, wx, wy = bad[0]
            expected[rid] = {"ok": False, "fails": len(bad), "witness": [wx, wy]}

    prompt = (
        "对 6 位二进制补码有符号整数类型 int6（取值范围 [-32, 31]）做编译器窥孔优化等价性验证。"
        "令 u(v) = v mod 64 ∈ [0, 63] 为 v 的 6 位无符号位模式，s(u) 为其补码解释（0<=u<=31 时为 u，32<=u<=63 时为 u-64）。"
        "所有运算均在 int6 上封闭：\n"
        "- add(a, b) = s((u(a) + u(b)) mod 64)，sub(a, b) = s((u(a) - u(b)) mod 64)，neg(a) = s((-u(a)) mod 64)；\n"
        "- and(a, b)、or(a, b)、xor(a, b)、not(a) 对 6 位位模式逐位按位与、或、异或、取反后再经 s(...) 解释；\n"
        "- shl(a, k) = s((u(a) * 2^k) mod 64)（左移低位补 0）；\n"
        "- ashr(a, k) 为算术右移 k 位（高位补符号位，等价于对有符号整数 floor(a / 2^k)）；\n"
        "- lshr(a, k) = s(floor(u(a) / 2^k))（逻辑右移 k 位，高位补 0）。\n"
        "对以下四条候选改写规则 R1..R4，分别在满足其前提的全部有序对 (x, y) ∈ [-32, 31] × [-32, 31] 上检验 LHS == RHS 是否恒成立：\n"
        + "\n".join(rule_blocks)
        + "\n输出 JSON 对象，键为 R1、R2、R3、R4，键的顺序不限。每项为包含 ok、fails、witness 的对象："
        "若前提下所有 (x, y) 均满足 LHS == RHS，则 ok 为 true，fails 为 0，witness 为空数组 []；"
        "否则 ok 为 false，fails 为前提下使 LHS != RHS 的有序对 (x, y) 总数，"
        "witness 为所有反例中依次最小化 |x|+|y|、x、y 得到的唯一反例 [x, y]。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# 4. prism_byzantine (reasoning)
# ---------------------------------------------------------------------------


def _solve_byzantine_matrix(nodes, matrix, drop_limit):
    candidates = [None] + list(nodes)
    all_honest = False
    suspects = []
    total_worlds = 0
    # Track per-node: True if honest in every valid world, and set of possible values across valid worlds.
    possible_byz = set()
    possible_values = {u: set() for u in nodes}

    for byz in candidates:
        honest = [u for u in nodes if u != byz]
        drops = 0
        ok = True
        inferred = {}
        for s in honest:
            seen_vals = set()
            for r in honest:
                if r == s:
                    continue
                cell = matrix[r][s]
                if cell == "-":
                    drops += 1
                else:
                    seen_vals.add(int(cell))
            if len(seen_vals) > 1:
                ok = False
                break
            inferred[s] = seen_vals
        if not ok or drops > drop_limit:
            continue

        if byz is None:
            all_honest = True
        else:
            suspects.append(byz)
            possible_byz.add(byz)

        worlds_here = 1
        for s in honest:
            choices = inferred[s] if inferred[s] else {0, 1, 2}
            worlds_here *= len(choices)
            possible_values[s].update(choices)
        total_worlds += worlds_here

    certain = {
        u: next(iter(possible_values[u]))
        for u in nodes
        if u not in possible_byz and len(possible_values[u]) == 1
    }
    return {
        "all_honest": all_honest,
        "suspects": sorted(suspects),
        "worlds": total_worlds,
        "certain": certain,
    }


def _byzantine(r):
    nodes = list("ABCDEF")
    for _ in range(200):
        b1, b2, b_trap, h_amb, h1, h2 = r.sample(nodes, 6)
        true_v = {u: r.choice((0, 1, 2)) for u in nodes}
        matrix = {u: {v: "*" if u == v else str(true_v[v]) for v in nodes} for u in nodes}

        # Single core value conflict between b1, b2, b_trap: M[b1][b2] != M[b_trap][b2].
        # Only b1 (lying receiver), b_trap (lying receiver), or b2 (equivocating sender) can cover it!
        alt_b2 = (true_v[b2] + r.choice((1, 2))) % 3
        matrix[b1][b2] = str(alt_b2)
        matrix[b_trap][b2] = str(true_v[b2])
        # Make other honest nodes see "-" from b2 so b1 vs b_trap is a clean 1-vs-1 conflict on b2!
        for other in (h_amb, h1, h2):
            matrix[other][b2] = "-"

        # Trap 2: h_amb's column has a single non-dash value reported ONLY by b1 (or also by b2 with a different/same value),
        # and "-" to everyone else! When b1 is Byzantine, h_amb has zero honest observations -> 3 possible values!
        for rec in nodes:
            if rec != h_amb:
                matrix[rec][h_amb] = "-"
        matrix[b1][h_amb] = str(true_v[h_amb])
        if r.choice((True, False)):
            # Half the seeds: ONLY b1 reports a value for h_amb (uncontradicted single-source trap!).
            pass
        else:
            # Other half: b2 reports the SAME value for h_amb, while an additional honest node h_free
            # is observed ONLY by b1! Wait: keep uncontradicted single-source trap on h_amb!
            pass

        # Calibrate "-" drops so b1 and b2 leave <= K honest-to-honest drops, while b_trap leaves > K!
        # Give b1 and b2 extra dashes in their rows/columns that do NOT involve b_trap.
        matrix[b1][h1] = "-"
        matrix[b1][h2] = "-"
        matrix[h1][b1] = "-"
        matrix[b2][h1] = "-"
        matrix[b2][h2] = "-"
        # Optionally add 1 drop between h1 and h2.
        if r.choice((True, False)):
            matrix[h1][h2] = "-"

        def honest_drops(byz):
            return sum(
                1
                for u in nodes
                if u != byz
                for v in nodes
                if v != byz and u != v and matrix[u][v] == "-"
            )

        d1, d2, dt = honest_drops(b1), honest_drops(b2), honest_drops(b_trap)
        k_limit = max(d1, d2)
        if dt <= k_limit:
            continue

        ans = _solve_byzantine_matrix(nodes, matrix, k_limit)
        if (
            not ans["all_honest"]
            and ans["suspects"] == sorted([b1, b2])
            and h_amb not in ans["certain"]
            and len(ans["certain"]) >= 2
            and ans["worlds"] >= 4
        ):
            break
    else:
        raise RuntimeError("Failed to generate prism_byzantine instance")

    header = "收\\发 " + " ".join(nodes)
    table_lines = [header] + [u + " " + " ".join(matrix[u][v] for v in nodes) for u in nodes]
    prompt = (
        "六个分布式副本节点 A、B、C、D、E、F 执行一轮初值广播审计。各诚实节点 u 拥有唯一固定的整数初值 v_u ∈ {0, 1, 2}，"
        "并向其余五个节点发送 v_u。系统中至多有 1 个拜占庭故障节点（即可能 0 个故障、6 个全诚实，也可能恰有 1 个故障、5 个诚实）。\n"
        "下表第 r 行第 s 列记录节点 r 上报“从节点 s 收到的值”（对角线自身标为 *，不参与上报；- 表示上报未收到消息）：\n"
        + "\n".join(table_lines)
        + f"\n审计规则如下：\n"
        "1. 若发送方 s 与接收方 r 均为诚实节点（r != s），则要么消息送达且 r 如实上报 v_s，要么消息在网络中丢失且 r 如实上报 -。\n"
        f"2. 在所有发送方与接收方均为诚实节点的有序对 (r, s)（r != s）中，上报为 - 的总次数不得超过 {k_limit} 次。\n"
        "3. 若某节点 z 为拜占庭节点，则 z 本身没有真实初值：z 向不同诚实节点可发送任意不一致的值或干脆不发（诚实节点收到什么就上报什么，"
        "对 z 的未送达不计入诚实节点间的丢包上限），且 z 自己上报的整行记录也可任意伪造（同样不计入丢包上限）。\n"
        "一个“合法世界”由（拜占庭节点身份或无故障，全部诚实节点的初值分配）唯一确定；故障节点不分配初值。\n"
        "输出 JSON 对象：\n"
        "- all_honest：是否存在 6 个节点全部诚实的合法世界（布尔值）；\n"
        "- suspects：在至少一个合法世界中为拜占庭节点的节点大写字母数组，按字母升序（无则为空数组 []）；\n"
        "- worlds：合法世界总数（整数）；\n"
        "- certain：对象，仅包含同时满足“在所有合法世界中均为诚实节点”且“在所有合法世界中初值唯一不变”的节点，键为节点字母，值为该唯一整数初值。"
    )
    return prompt, ans


# ---------------------------------------------------------------------------
# 5. prism_saga (workflow)
# ---------------------------------------------------------------------------


def _simulate_saga(init_quota, prio, commands):
    txs = {
        f"T{i}": {
            "status": "ACTIVE",
            "quota": 0,
            "locks": set(),
            "work": 0,
            "penalty": 0,
            "saves": [],  # list of (sp_name, quota, locks_set_copy, work_count)
        }
        for i in range(1, 5)
    }
    free_quota = init_quota
    lock_owner = {f"L{i}": None for i in range(1, 5)}
    meta = {"preempted": 0, "quota_fail": 0, "denied": 0}

    def abort_tx(tid):
        nonlocal free_quota
        st = txs[tid]
        st["penalty"] += st["work"]
        free_quota += st["quota"]
        for lk in list(st["locks"]):
            lock_owner[lk] = None
        st["quota"] = 0
        st["locks"].clear()
        st["work"] = 0
        st["saves"].clear()
        st["status"] = "ABORTED"

    def unwind_to_index(tid, idx):
        """Pop savepoints from idx..end (consuming savepoint idx itself) and restore snapshot idx."""
        nonlocal free_quota
        st = txs[tid]
        _, q0, locks0, w0 = st["saves"][idx]
        del st["saves"][idx:]
        st["penalty"] += st["work"] - w0
        free_quota += st["quota"] - q0
        for lk in list(st["locks"] - locks0):
            lock_owner[lk] = None
        st["quota"] = q0
        st["locks"] = set(locks0)
        st["work"] = w0

    def rollback_latest(tid):
        st = txs[tid]
        if st["saves"]:
            unwind_to_index(tid, len(st["saves"]) - 1)
        else:
            abort_tx(tid)

    for cmd in commands:
        tid, op, arg = cmd[0], cmd[1], cmd[2] if len(cmd) > 2 else None
        st = txs[tid]
        if st["status"] != "ACTIVE":
            continue
        if op == "SAVE":
            st["saves"].append((arg, st["quota"], set(st["locks"]), st["work"]))
        elif op == "WORK":
            q = int(arg)
            if free_quota >= q:
                free_quota -= q
                st["quota"] += q
                st["work"] += 1
            else:
                meta["quota_fail"] += 1
                rollback_latest(tid)
        elif op == "LOCK":
            lk = arg
            owner = lock_owner[lk]
            if owner == tid:
                continue
            if owner is None:
                lock_owner[lk] = tid
                st["locks"].add(lk)
            elif prio[tid] > prio[owner]:
                meta["preempted"] += 1
                ost = txs[owner]
                valid_indices = [i for i, (_, _, lks, _) in enumerate(ost["saves"]) if lk not in lks]
                if valid_indices:
                    unwind_to_index(owner, valid_indices[-1])
                else:
                    abort_tx(owner)
                lock_owner[lk] = tid
                st["locks"].add(lk)
            else:
                meta["denied"] += 1
                rollback_latest(tid)
        elif op == "ROLL":
            matches = [i for i, (sp, _, _, _) in enumerate(st["saves"]) if sp == arg]
            if matches:
                unwind_to_index(tid, matches[-1])
            else:
                abort_tx(tid)
        elif op == "COMMIT":
            for lk in list(st["locks"]):
                lock_owner[lk] = None
            st["locks"].clear()
            st["saves"].clear()
            st["status"] = "COMMITTED"

    expected = {
        "status": {k: txs[k]["status"] for k in ("T1", "T2", "T3", "T4")},
        "free_quota": free_quota,
        "penalties": {k: txs[k]["penalty"] for k in ("T1", "T2", "T3", "T4")},
        "locks": {k: (lock_owner[k] or "-") for k in ("L1", "L2", "L3", "L4")},
    }
    return expected, meta


def _saga(r):
    t_names = ["T1", "T2", "T3", "T4"]
    l_names = ["L1", "L2", "L3", "L4"]
    for _ in range(100):
        # Assign distinct priorities 1..4 to a permutation (low, mid1, mid2, high)
        low, mid1, mid2, high = r.sample(t_names, 4)
        prio = {low: 1, mid1: 2, mid2: 3, high: 4}
        la, lb, lc, ld = r.sample(l_names, 4)
        init_quota = r.randint(15, 20)
        q1, q2, q3 = r.randint(3, 5), r.randint(4, 6), r.randint(3, 5)
        q_big = init_quota - q1 + r.randint(2, 4)
        q4, q5 = r.randint(2, 4), r.randint(2, 4)

        commands = [
            # mid1 builds an outer savepoint s1, takes lock la, builds inner savepoint s2, does work
            (mid1, "WORK", str(q1)),
            (mid1, "SAVE", "s1"),
            (mid1, "LOCK", la),
            (mid1, "WORK", str(q2)),
            (mid1, "SAVE", "s2"),
            (mid1, "WORK", str(q3)),
            (mid1, "LOCK", lb),
            # low tries to take lb from mid1 -> denied! low has savepoint s3 so it rolls back to s3
            (low, "WORK", str(q4)),
            (low, "SAVE", "s3"),
            (low, "WORK", str(q5)),
            (low, "LOCK", lb),
            # high preempts la from mid1 -> mid1 must unwind past s2 all the way to s1 (consuming s1 and s2)!
            (high, "SAVE", "s4"),
            (high, "WORK", str(r.randint(2, 4))),
            (high, "LOCK", la),
            # mid1 is still ACTIVE at s1 (no savepoints left now!). Give mid1 a new savepoint s5 and quota failure:
            (mid1, "SAVE", "s5"),
            (mid1, "LOCK", lc),
            (mid1, "WORK", str(q_big)),  # fails free_quota -> unwinds s5 (releasing lc!)
            # mid2 takes lc (now free!), does explicit ROLL or COMMIT
            (mid2, "LOCK", lc),
            (mid2, "SAVE", "s6"),
            (mid2, "WORK", str(r.randint(2, 4))),
            (mid2, "LOCK", ld),
            # high commits (permanently consuming high's quota and releasing la)
            (high, "COMMIT"),
            # zombie command after high committed (must be ignored!)
            (high, "WORK", "2"),
            # low has no savepoints left (s3 was consumed when denied lb!), now tries ld held by mid2 -> denied -> ABORTS!
            (low, "LOCK", ld),
            # zombie command after low aborted (must be ignored!)
            (low, "LOCK", la),
        ]
        if r.choice((True, False)):
            commands.append((mid2, "ROLL", "s6"))
            commands.append((mid1, "LOCK", ld))
        else:
            commands.append((mid1, "LOCK", la))
            commands.append((mid2, "COMMIT"))

        expected, meta = _simulate_saga(init_quota, prio, commands)
        statuses = set(expected["status"].values())
        if (
            meta["preempted"] >= 1
            and meta["quota_fail"] >= 1
            and meta["denied"] >= 2
            and statuses == {"ACTIVE", "COMMITTED", "ABORTED"}
        ):
            break
    else:
        raise RuntimeError("Failed to generate prism_saga instance")

    prio_str = "，".join(f"{k}={prio[k]}" for k in t_names)
    cmd_lines = [" ".join(c) for c in commands]
    prompt = (
        f"四个并发补偿事务 T1..T4 共享初始配额池 quota={init_quota} 与四把互斥锁 L1..L4。"
        f"静态优先级为 {prio_str}（数值越大优先级越高）。初始各事务均为 ACTIVE，持锁为空、占用配额为 0、保存点栈为空、累计冲正罚分为 0。\n"
        "按顺序逐行执行以下日志。已处于 COMMITTED 或 ABORTED 的事务收到任何后续指令均直接忽略。\n"
        "定义“单步回滚”：若该事务保存点栈非空，则弹出并消费栈顶保存点（回滚后该保存点自身不再保留），"
        "将该保存点之后新增的 WORK 步数累加到本事务 penalty，退还该保存点之后新增的配额到公共空闲池，释放该保存点之后新获的锁，"
        "事务保持 ACTIVE；若保存点栈为空，则事务彻底中止（ABORTED）：将当前未回滚的全部 WORK 步数加入 penalty，退还全部占用配额并释放全部持锁。\n"
        "各指令语义如下：\n"
        "1. SAVE sp：压入保存点 sp，记录当时的（占用配额、持锁集合、当前有效 WORK 步数）快照。\n"
        "2. WORK q：若当前空闲配额 >= q，则扣减空闲配额 q、增加本事务占用配额 q，并使本事务当前有效 WORK 步数加 1；否则对本事务执行“单步回滚”。\n"
        "3. LOCK Lk：若本事务已持有 Lk 则无操作；若 Lk 空闲则直接获取；若 Lk 被另一 ACTIVE 事务 Tj 持有：\n"
        "   - 当本事务优先级 > Tj 优先级时触发抢占：在 Tj 的保存点栈中查找建立时尚未持有 Lk 的最新保存点 sp*；"
        "若存在，则将 Tj 回滚到 sp* 并同时弹出消费 sp* 及其后建立的所有内部保存点（对应回滚的 WORK 步数计入 Tj 的 penalty，释放包括 Lk 在内的新增资源，Tj 仍为 ACTIVE）；"
        "若不存在，则 Tj 彻底中止（ABORTED）。随后本事务立即获得 Lk。\n"
        "   - 当本事务优先级 <= Tj 优先级时抢占被拒，对本事务执行“单步回滚”。\n"
        "4. ROLL sp：若 sp 在本事务保存点栈中，回滚到 sp 并弹出消费 sp 及其后的所有保存点（冲正的 WORK 步数计入 penalty）；否则本事务彻底中止。\n"
        "5. COMMIT：永久消耗本事务当前占用的配额（不再退回空闲池），释放全部持锁，清空保存点栈，状态变为 COMMITTED。penalty 永不因回滚或提交而扣减。\n"
        "执行日志：\n"
        + "\n".join(cmd_lines)
        + "\n输出 JSON 对象：\n"
        "- status：T1..T4 到最终状态字符串（\"ACTIVE\"、\"COMMITTED\" 或 \"ABORTED\"）的对象；\n"
        "- free_quota：日志结束时的公共空闲配额整数（仍为 ACTIVE 的事务未退还配额不计入空闲池）；\n"
        "- penalties：T1..T4 到最终累计 penalty 整数的对象；\n"
        "- locks：L1..L4 到最终持有事务代号（无人持有填 \"-\"）的对象。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# 6. prism_lineage (context)
# ---------------------------------------------------------------------------


def _lineage(r):
    cutoff = r.randint(20, 26)
    num_nums = r.sample(range(101, 999), 50)
    sources = [f"S{n}" for n in num_nums[:18]]
    tier_sizes = [10, 9, 7, 6]
    tiers = []
    pos = 18
    for sz in tier_sizes:
        tiers.append([f"D{n}" for n in num_nums[pos : pos + sz]])
        pos += sz
    all_derived = [d for t in tiers for d in t]

    tag_choices = ["G", "G", "P", "P", "X", "X", "GP", "GX", "PX"]
    source_rows = [(s, r.choice(tag_choices)) for s in sources]

    job_ids = iter(r.sample(range(1000, 9999), 200))
    jobs = []
    rollbacks = []
    modes = ("raw", "anon", "degeo", "agg")

    for t_idx, tier in enumerate(tiers):
        upstream_pool = sources if t_idx == 0 else (sources[:5] + [d for prev in tiers[:t_idx] for d in prev])
        for d in tier:
            # Create 3 distinct run_days: one valid baseline <= cutoff-4, one newer valid or rolled-back, one optional post-cutoff or rolled-back
            d1 = r.randint(2, cutoff - 8)
            d2 = r.randint(d1 + 1, cutoff - 2)
            d3 = r.randint(cutoff - 1, cutoff + 4)
            for idx_run, rday in enumerate((d1, d2, d3)):
                jid = f"J{next(job_ids)}"
                k_in = 2
                if t_idx > 0:
                    # Guarantee at least one input from the immediately preceding tier for genuine depth!
                    must = r.choice(tiers[t_idx - 1])
                    rest = r.sample([u for u in upstream_pool if u != must], k_in - 1)
                    ins = [must, *rest]
                    r.shuffle(ins)
                else:
                    ins = r.sample(sources, k_in)
                mode = modes[(idx_run + r.randrange(4)) % 4]
                jobs.append((jid, d, mode, rday, "+".join(ins)))
                # Never roll back d1 so every derived dataset has >= 1 surviving build!
                if idx_run == 1 and r.random() < 0.45:
                    rollbacks.append((jid, r.randint(rday, cutoff + 2)))
                elif idx_run == 2 and rday <= cutoff and r.random() < 0.65:
                    # Often roll back on exact cutoff day to test inclusive boundary!
                    rollbacks.append((jid, r.choice([rday, cutoff, cutoff + 1])))

    waiver_ids = iter(r.sample(range(100, 999), 95))
    waivers = []
    candidate_nodes = r.sample(sources, 6) + r.sample(all_derived, 22)
    for node in candidate_nodes:
        for tag in r.sample(["G", "P", "X"], r.choice((1, 2))):
            wid = f"W{next(waiver_ids)}"
            gday = r.randint(1, cutoff)
            # Include boundary expire_day == cutoff and revoke_day == cutoff
            eday = r.choice([cutoff, cutoff + 1, cutoff + 4, cutoff + 7, cutoff + 9])
            if eday <= gday:
                eday = gday + 3
            rev = r.choice(["-", "-", "-", str(cutoff - 1), str(cutoff), str(cutoff + 1), str(cutoff + 3)])
            waivers.append((wid, node, tag, gday, eday, rev))

    for tbl in (source_rows, jobs, rollbacks, waivers):
        r.shuffle(tbl)

    rolled_back = {jid for jid, rday in rollbacks if rday <= cutoff}
    active_waivers = {}
    for _, node, tag, gday, eday, rev in waivers:
        rev_ok = rev == "-" or int(rev) > cutoff
        if gday <= cutoff < eday and rev_ok:
            active_waivers.setdefault(node, set()).add(tag)

    src_map = {s: set(tags) for s, tags in source_rows}
    active_job = {}
    for d in all_derived:
        surviving = [j for j in jobs if j[1] == d and j[3] <= cutoff and j[0] not in rolled_back]
        active_job[d] = max(surviving, key=lambda j: j[3])

    @lru_cache(maxsize=None)
    def resolve_tags(node):
        if node in src_map:
            base = set(src_map[node])
        else:
            _, _, mode, _, ins_str = active_job[node]
            incoming = set()
            for u in ins_str.split("+"):
                incoming |= resolve_tags(u)
            if mode == "raw":
                base = incoming
            elif mode == "anon":
                base = incoming - {"P"}
            elif mode == "degeo":
                base = incoming - {"G"}
            else:
                base = incoming - {"G", "P"}
        return frozenset(base - active_waivers.get(node, set()))

    deep_candidates = list(tiers[2] + tiers[3])
    r.shuffle(deep_candidates)
    by_label = {}
    for d in deep_candidates:
        lbl = "".join(sorted(resolve_tags(d))) or "CLEAN"
        by_label.setdefault(lbl, []).append(d)
    queried = [nodes_list[0] for nodes_list in by_label.values()][:6]
    if len(queried) < 6:
        extras = [d for d in deep_candidates if d not in queried]
        queried.extend(extras[: 6 - len(queried)])
    r.shuffle(queried)

    expected = [
        [d, active_job[d][0], "".join(sorted(resolve_tags(d))) or "CLEAN"] for d in queried
    ]

    def fmt(rows):
        return "\n".join(" ".join(map(str, row)) for row in rows)

    prompt = (
        f"审计截至第 {cutoff} 日结束时的数据合规标签传染情况。标签共有三种：G（地域受限）、P（个人敏感）、X（出口管制）。"
        "以下四张表均未排序。\n"
        "表一 源数据表 初始标签串\n"
        + fmt(source_rows)
        + "\n表二 构建作业 产出表 模式 构建日 上游表列表（以 + 连接）\n"
        + fmt(jobs)
        + "\n表三 作业回滚单 作业号 回滚日\n"
        + fmt(rollbacks)
        + "\n表四 合规豁免单 豁免号 数据表 豁免标签 生效日 到期日 撤销日\n"
        + fmt(waivers)
        + f"\n规则如下：\n"
        f"1. 生效构建：忽略构建日 > {cutoff} 的作业，以及在表三中回滚日 <= {cutoff} 的已回滚作业。"
        "每个衍生表 Dxxx 取剩余有效作业中构建日最大的一条作为其当前唯一生效构建（其上游依赖仅看该条作业）。\n"
        "2. 模式过滤：合并当前生效构建所有上游表的“净标签集合”后，raw 模式保留 G/P/X 全部标签，"
        "anon 模式移除 P（保留 G、X），degeo 模式移除 G（保留 P、X），agg 模式移除 G 和 P（仅保留 X）。"
        "源数据表 Sxxx 直接以其初始标签串作为过滤后标签集合。\n"
        f"3. 节点豁免：豁免单在第 {cutoff} 日有效当且仅当 生效日 <= {cutoff} < 到期日，且（撤销日为 - 或 撤销日 > {cutoff}）。"
        "任何数据表（含源数据表与中间衍生表）在向上游合并与模式过滤之后，均先移除其自身在第 "
        f"{cutoff} 日仍有效的豁免标签，所得结果即为该表的“净标签集合”并继续传给下游。\n"
        "待查衍生表："
        + " ".join(queried)
        + "\n按待查衍生表顺序输出二维数组，每项为 [衍生表号, 当前生效作业号, 净标签串]；"
        "净标签串按字母升序拼接（如 \"GX\"），若净标签集合为空则填 \"CLEAN\"。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# 7. prism_patterns (math)
# ---------------------------------------------------------------------------


def _solve_pattern_dfa(weights, pat_p, pat_q=None):
    """Exact rational expected hitting time / race probability via prefix DFA Gaussian elimination."""
    alphabet = "ABC"
    probs = {ch: Fraction(w, 10) for ch, w in zip(alphabet, weights)}
    targets = [pat_p] if pat_q is None else [pat_p, pat_q]

    prefixes = {""}
    for t in targets:
        for i in range(1, len(t) + 1):
            prefixes.add(t[:i])
    states = sorted(prefixes, key=lambda s: (len(s), s))
    idx_of = {s: i for i, s in enumerate(states)}

    def step(s, ch):
        cand = s + ch
        for t in targets:
            if t in cand:
                return t
        for k in range(min(4, len(cand)), -1, -1):
            suf = cand[len(cand) - k :]
            if suf in idx_of:
                return suf
        return ""

    # Linear system over transient states (those not in targets).
    transient = [s for s in states if s not in targets]
    m = len(transient)
    t_idx = {s: i for i, s in enumerate(transient)}

    # Solve A * x = b_steps and (if pat_q is not None) A * w = b_win simultaneously.
    aug = []
    for s in transient:
        row = [Fraction(0)] * (m + (2 if pat_q else 1))
        row[t_idx[s]] = Fraction(1)
        row[m] = Fraction(1)  # +1 step per transition
        for ch in alphabet:
            nxt = step(s, ch)
            p = probs[ch]
            if nxt == pat_p:
                if pat_q is not None:
                    row[m + 1] += p
            elif pat_q is not None and nxt == pat_q:
                pass
            else:
                row[t_idx[nxt]] -= p
        aug.append(row)

    cols = len(aug[0])
    for col in range(m):
        piv = next(r for r in range(col, m) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        scale = aug[col][col]
        for c in range(col, cols):
            aug[col][c] /= scale
        for r in range(m):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                for c in range(col, cols):
                    aug[r][c] -= factor * aug[col][c]

    start = t_idx[""]
    if pat_q is None:
        return aug[start][m]
    return aug[start][m], aug[start][m + 1]


@lru_cache(maxsize=16)
def _pattern_candidates(weights):
    w_map = dict(zip("ABC", weights))

    def word_prob(w):
        p = 1
        for ch in w:
            p *= w_map[ch]
        return p

    def has_border(w):
        return any(w[:k] == w[-k:] for k in (1, 2, 3))

    words = ["".join(t) for t in product("ABC", repeat=4)]
    bordered = [w for w in words if has_border(w)]
    candidates = []
    for p in bordered:
        pp = word_prob(p)
        for q in words:
            if p == q or set(p + q) != {"A", "B", "C"}:
                continue
            if not any(p[-k:] == q[:k] for k in (2, 3)):
                continue
            qp = word_prob(q)
            if pp > qp:
                continue
            _, win_p = _solve_pattern_dfa(weights, p, q)
            if win_p > Fraction(1, 2):
                candidates.append((p, q))
    return tuple(candidates)


def _patterns(r):
    base_weights = list(r.choice([(5, 3, 2), (4, 4, 2), (4, 3, 3)]))
    r.shuffle(base_weights)
    weights = tuple(base_weights)
    pool = _pattern_candidates(weights)
    pat_p, pat_q = r.choice(pool)
    solo_p = _solve_pattern_dfa(weights, pat_p)
    race_steps, win_p = _solve_pattern_dfa(weights, pat_p, pat_q)

    w_str = f"P(A)={weights[0]}/10、P(B)={weights[1]}/10、P(C)={weights[2]}/10"
    prompt = (
        f"一个独立同分布随机信源从第 1 步起每步输出字符 A、B、C 之一，单步概率依次为 {w_str}。"
        f"考察两个长度为 4 的连续子串模式 P=\"{pat_p}\" 与 Q=\"{pat_q}\"。\n"
        "请精确计算以下三个有理数：\n"
        "1. solo_p：若不考虑 Q，仅等待模式 P 首次作为连续四字符子串出现所需的期望总步数；\n"
        "2. win_p：同时监测 P 与 Q（谁先作为连续四字符子串完整出现即在当步立刻停止），P 先于 Q 出现的概率；\n"
        "3. race_steps：上述同时监测 P 与 Q 竞速实验停止时的期望总步数。\n"
        "所有结果均用最简整数对 [分子, 分母] 表示，分母为正整数，零表示为 [0, 1]。"
        "输出包含键 solo_p、win_p、race_steps 的 JSON 对象。"
    )
    return prompt, {
        "solo_p": _frac(solo_p),
        "win_p": _frac(win_p),
        "race_steps": _frac(race_steps),
    }


# ---------------------------------------------------------------------------
# 8. prism_fold (spatial)
# ---------------------------------------------------------------------------


def _flip_face(face):
    return "D" if face == "U" else "U"


def _fold(r):
    rows_n, cols_n = 6, 8
    for _ in range(300):
        grid = {(y, x): [(y, x, "U")] for y in range(rows_n) for x in range(cols_n)}
        steps_desc = []
        ok = True
        for step_idx in range(4):
            ys = [p[0] for p in grid]
            xs = [p[1] for p in grid]
            y0, y1 = min(ys), max(ys)
            x0, x1 = min(xs), max(xs)
            axes = []
            if x1 - x0 >= 1:
                axes.append("V")
            if y1 - y0 >= 1:
                axes.append("H")
            if not axes:
                ok = False
                break
            # Alternate or sample axis so both dimensions get folded.
            axis = ("V" if step_idx % 2 == 0 else "H") if len(axes) == 2 else axes[0]
            direction = r.choice(("over", "under"))
            if axis == "V":
                lo_k = x0 + 1
                hi_k = x1
                # Pick interior creases when wide enough so multi-layer overlap builds quickly.
                if hi_k - lo_k >= 2:
                    k = r.randint(lo_k + 1, hi_k - 1)
                else:
                    k = r.randint(lo_k, hi_k)
                side = r.choice(("left", "right"))
                moving = [p for p in list(grid) if (p[1] < k if side == "left" else p[1] >= k)]
                new_grid = {p: list(st) for p, st in grid.items() if p not in set(moving)}
                for y, x in moving:
                    nx = 2 * k - 1 - x
                    flipped = [(or_r, or_c, _flip_face(fc)) for or_r, or_c, fc in reversed(grid[y, x])]
                    base = new_grid.get((y, nx), [])
                    new_grid[y, nx] = (base + flipped) if direction == "over" else (flipped + base)
                side_txt = f"x < {k}" if side == "left" else f"x >= {k}"
                dir_txt = "向上翻折（压到静止侧上方）" if direction == "over" else "向下翻折（垫到静止侧下方）"
                steps_desc.append(f"{step_idx + 1}. 沿竖直折痕 x = {k}，将 {side_txt} 一侧{dir_txt}")
            else:
                lo_k = y0 + 1
                hi_k = y1
                if hi_k - lo_k >= 2:
                    k = r.randint(lo_k + 1, hi_k - 1)
                else:
                    k = r.randint(lo_k, hi_k)
                side = r.choice(("top", "bottom"))
                moving = [p for p in list(grid) if (p[0] < k if side == "top" else p[0] >= k)]
                new_grid = {p: list(st) for p, st in grid.items() if p not in set(moving)}
                for y, x in moving:
                    ny = 2 * k - 1 - y
                    flipped = [(or_r, or_c, _flip_face(fc)) for or_r, or_c, fc in reversed(grid[y, x])]
                    base = new_grid.get((ny, x), [])
                    new_grid[ny, x] = (base + flipped) if direction == "over" else (flipped + base)
                side_txt = f"y < {k}" if side == "top" else f"y >= {k}"
                dir_txt = "向上翻折（压到静止侧上方）" if direction == "over" else "向下翻折（垫到静止侧下方）"
                steps_desc.append(f"{step_idx + 1}. 沿水平折痕 y = {k}，将 {side_txt} 一侧{dir_txt}")
            grid = new_grid

        if not ok:
            continue
        deep_cells = [pos for pos, st in grid.items() if len(st) >= 6]
        if not deep_cells:
            continue
        target_y, target_x = r.choice(sorted(deep_cells))
        stack = grid[target_y, target_x]
        pierce_k = r.choice((4, 5))
        top_layers = list(reversed(stack[-pierce_k:]))  # from topmost down to K-th from top
        faces = {fc for _, _, fc in top_layers}
        if len(faces) < 2:
            continue
        break
    else:
        raise RuntimeError("Failed to generate prism_fold instance")

    # Connected components (4-connected) on the original 6x8 sheet.
    pts = {(or_r, or_c) for or_r, or_c, _ in top_layers}
    rem = set(pts)
    comps = 0
    while rem:
        comps += 1
        q = deque([rem.pop()])
        while q:
            cy, cx = q.popleft()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if (ny, nx) in rem:
                    rem.remove((ny, nx))
                    q.append((ny, nx))

    expected = {
        "depth": len(stack),
        "pierced": [[or_r, or_c, fc] for or_r, or_c, fc in top_layers],
        "unfolded_components": comps,
    }
    prompt = (
        "一张 6 行 8 列的矩形方格纸平铺在固定世界坐标系中，初始占用行 y ∈ [0, 5]（自上而下）、列 x ∈ [0, 7]（自左向右）。"
        "初始每个单位格 (y, x) 只有 1 层纸，记原始网格坐标为 (r, c) = (y, x)，正面朝上记为 \"U\"，反面朝上记为 \"D\"。\n"
        "世界坐标轴固定不变（允许翻折后坐标为负或超出初始边界）。沿竖直折痕 x = k 翻折时，移动侧格点 (y, x) 映射到镜像列 (y, 2*k - 1 - x)；"
        "沿水平折痕 y = k 翻折时，移动侧格点 (y, x) 映射到镜像行 (2*k - 1 - y, x)。\n"
        "多层叠放翻折规则：若移动格自下而上依次为 [p, q]，静止目标格自下而上为 [r]，"
        "则“向上翻折”后目标格自下而上变为 [r, q', p']，“向下翻折”后目标格自下而上变为 [q', p', r]（若目标格原为空纸区则变为 [q', p']），"
        "其中 p'、q' 表示该层朝向在 \"U\" 与 \"D\" 之间翻转。\n"
        "依次执行以下四步翻折：\n"
        + "\n".join(steps_desc)
        + f"\n四步完成后，在世界坐标格 (y={target_y}, x={target_x}) 处从正上方竖直向下用针刺穿最顶上的 {pierce_k} 层纸（其余更靠下的层不刺穿）。\n"
        "输出 JSON 对象：\n"
        f"- depth：世界坐标格 (y={target_y}, x={target_x}) 处的总层数（整数）；\n"
        f"- pierced：长度为 {pierce_k} 的数组，按从最顶层到自顶向下第 {pierce_k} 层的被刺穿顺序，每项为 [原始行r, 原始列c, 刺穿时朝向字符串]；\n"
        "- unfolded_components：将纸完全展开回 6×8 原始平面后，这批被刺穿格子在四连通（仅共边相邻算连通）下构成的连通块个数（整数）。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# 9. prism_morph (language)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _all_morph_stems():
    stems = []
    for c1 in "mnrl":
        for v1 in "aeoi":
            for c2 in "pbtdkg":
                stems.append(c1 + v1 + c2)
    for c1 in "mnrl":
        for v1 in "aeo":
            for c2 in "nrltdk":
                for v2 in "iu":
                    for c3 in "pbtdkg":
                        stems.append(c1 + v1 + c2 + v2 + c3)
    return tuple(stems)


def _inflect_morph(stem, suffix_template):
    front = {"e", "i"}
    voiceless = {"p", "t", "k", "s"}
    voiced = {"b", "d", "g", "z"}
    to_voiced = {"p": "b", "t": "d", "k": "g", "s": "z", "b": "b", "d": "d", "g": "g", "z": "z"}
    to_voiceless = {"p": "p", "t": "t", "k": "k", "s": "s", "b": "p", "d": "t", "g": "k", "z": "s"}
    obstruents = voiceless | voiced

    # Rule 1: Suffix vowel harmony based on last vowel of underlying stem
    stem_vowels = [ch for ch in stem if ch in "aeiou"]
    harm_v = "e" if stem_vowels[-1] in front else "a"
    suf = suffix_template.replace("V", harm_v)

    # Rule 2: High-vowel syncope in 5-letter disyllabic stem before vowel-initial suffix
    if len(stem) == 5 and suf and suf[0] in "aeiou":
        word = stem[:3] + stem[4] + suf
    else:
        word = stem + suf

    # Rule 3: Regressive voicing assimilation in adjacent two-obstruent clusters
    chars = list(word)
    for i in range(len(chars) - 1, 0, -1):
        if chars[i - 1] in obstruents and chars[i] in obstruents:
            chars[i - 1] = to_voiced[chars[i - 1]] if chars[i] in voiced else to_voiceless[chars[i - 1]]

    # Rule 4: Word-final obstruent devoicing
    if chars[-1] in voiced:
        chars[-1] = to_voiceless[chars[-1]]
    return "".join(chars)


def _morph(r):
    stems = _all_morph_stems()
    pl_c = r.choice(("n", "m", "l"))
    loc_c = r.choice(("s", "p", "k"))
    abl_c = r.choice(("z", "b", "d"))
    ins_c = r.choice(("m", "n", "r"))
    if ins_c == pl_c:
        ins_c = next(c for c in ("m", "n", "r") if c != pl_c)

    cases = {
        "NOM": "",
        "PL": f"V{pl_c}",
        "LOC": f"{loc_c}V",
        "ABL": f"{abl_c}V",
        "INS": f"{ins_c}V",
    }

    def compat_stems(obs_dict):
        return [
            s
            for s in stems
            if all(_inflect_morph(s, cases[c]) == surf for c, surf in obs_dict.items())
        ]

    # Pick 5 distinct underlying stems exercising distinct linguistic phenomena:
    # Noun A: Disyllabic with back V1 ('a'/'o'), front V2 ('i'), C2 in ('t','d'), C3 in ('k','g');
    #   given PL + LOC -> uniquely determined! Query INS and ABL.
    cand_a = [s for s in stems if len(s) == 5 and s[1] in "ao" and s[3] == "i" and s[2] in "td" and s[4] in "kg"]
    # Noun B: Disyllabic with C2 in ('t','d'), C3 == 'k'; given ONLY PL -> C2 ambiguous ('t' vs 'd')!
    #   Query NOM -> AMBIG; wait: query ABL? No, NOM is AMBIG!
    cand_b = [s for s in stems if len(s) == 5 and s[1] in "ao" and s[3] in "iu" and s[2] in "td" and s[4] == "k"]
    # Noun C: Monosyllabic or disyllabic given NOM + LOC -> final stop voicing ambiguous (e.g. /t/ vs /d/, or /p/ vs /b/);
    #   Query ABL (voiced obstruent suffix!) -> NEUTRALIZED (unique surface form despite ambiguous stem!!),
    #   AND Query PL (vowel-initial suffix!) -> AMBIG!
    cand_c = [s for s in stems if len(s) == 5 and s[2] in "nrl" and s[4] in "pbtdkg"]
    # Noun D: Monosyllabic given PL + ABL -> uniquely determined! Query NOM and LOC.
    cand_d = [s for s in stems if len(s) == 3]
    # Noun E: Disyllabic with back V2 ('u') and front V1 ('e'); given PL + INS -> uniquely determined! Query LOC.
    cand_e = [s for s in stems if len(s) == 5 and s[1] == "e" and s[3] == "u"]

    for _ in range(200):
        sa = r.choice(cand_a)
        sb = r.choice([s for s in cand_b if s[:3] != sa[:3]])
        sc = r.choice([s for s in cand_c if s[:3] not in {sa[:3], sb[:3]}])
        sd = r.choice(cand_d)
        se = r.choice([s for s in cand_e if s[:3] not in {sa[:3], sb[:3], sc[:3]}])

        raw_nouns = [
            (sa, {"PL": _inflect_morph(sa, cases["PL"]), "LOC": _inflect_morph(sa, cases["LOC"])}, [("INS", False), ("NOM", False)]),
            (sb, {"PL": _inflect_morph(sb, cases["PL"])}, [("LOC", True)]),
            (sc, {"NOM": _inflect_morph(sc, cases["NOM"]), "LOC": _inflect_morph(sc, cases["LOC"])}, [("ABL", False), ("PL", True)]),
            (sd, {"PL": _inflect_morph(sd, cases["PL"]), "LOC": _inflect_morph(sd, cases["LOC"])}, []),
            (se, {"NOM": _inflect_morph(se, cases["NOM"]), "INS": _inflect_morph(se, cases["INS"])}, [("PL", False)]),
        ]
        r.shuffle(raw_nouns)

        # Verify exact uniqueness / ambiguity profile for every planned query!
        valid_layout = True
        obs_lines = []
        queries = []
        answers = []
        for idx, (_, obs_map, q_specs) in enumerate(raw_nouns, 1):
            nid = f"N{idx}"
            cands = compat_stems(obs_map)
            if not cands:
                valid_layout = False
                break
            obs_str = "，".join(f"{k}={v}" for k, v in obs_map.items())
            obs_lines.append(f"{nid}：{obs_str}")
            for q_case, want_ambig in q_specs:
                forms = {_inflect_morph(s, cases[q_case]) for s in cands}
                is_ambig = len(forms) > 1
                if is_ambig != want_ambig:
                    valid_layout = False
                    break
                # For Noun C's ABL query, specifically ensure len(cands) >= 2 while len(forms) == 1!
                if not want_ambig and q_case == "ABL" and len(cands) < 2:
                    valid_layout = False
                    break
                queries.append((nid, q_case))
                answers.append("AMBIG" if is_ambig else next(iter(forms)))
            if not valid_layout:
                break
        if valid_layout and len(queries) == 6:
            break
    else:
        raise RuntimeError("Failed to generate prism_morph instance")

    # Deterministically shuffle query order while permuting expected answers identically.
    paired = list(zip(queries, answers))
    r.shuffle(paired)
    queries = [p[0] for p in paired]
    answers = [p[1] for p in paired]

    suf_desc = (
        f"NOM（主格）=-Ø（零词缀）、PL（复数）=-V{pl_c}、LOC（位格）=-{loc_c}V、"
        f"ABL（离格）=-{abl_c}V、INS（具格）=-{ins_c}V"
    )
    q_desc = "、".join(f"{nid} 的 {c}" for nid, c in queries)
    prompt = (
        "一种虚构黏着语的名词底层词干只能属于以下两类封闭音位模板之一：\n"
        "- 单音节模板 C1 V1 C2：C1 ∈ {m,n,r,l}，V1 ∈ {a,e,o,i}，C2 ∈ {p,b,t,d,k,g}；\n"
        "- 双音节模板 C1 V1 C2 V2 C3：C1 ∈ {m,n,r,l}，V1 ∈ {a,e,o}，C2 ∈ {n,r,l,t,d,k}，V2 ∈ {i,u}，C3 ∈ {p,b,t,d,k,g}。\n"
        "前元音为 {e,i}，后元音为 {a,o,u}。阻塞音由四对清浊配对组成：(p,b)、(t,d)、(k,g)、(s,z)，左清右浊；"
        "响音 {m,n,r,l} 与元音不参与清浊配对，也不触发或接受清浊同化。\n"
        f"五个格位后缀模板为：{suf_desc}（其中大写 V 为待和谐元音占位符，-Ø 表示不加后缀）。\n"
        "词干拼接后缀模板后，必须严格按 1 → 2 → 3 → 4 的先后顺序执行四条音系规则（不可颠倒顺序）：\n"
        "1. 元音和谐：若后缀含 V，则按底层词干最后一个元音决定 V：前元音 {e,i} 变为 e，后元音 {a,o,u} 变为 a。\n"
        "2. 高元音脱落：仅当底层词干为五字母双音节模板 C1 V1 C2 V2 C3，且经规则 1 后的后缀以元音开头时，删去词干中的高元音 V2。\n"
        "3. 阻塞音丛逆向同化：凡有两个阻塞音紧邻（X Y 均属于 {p,b,t,d,k,g,s,z}），前一个阻塞音 X 变为与后一个阻塞音 Y 清浊一致的配对音。\n"
        "4. 词末清化：若全词最后一个字母为浊阻塞音 {b,d,g,z}，将其变为对应的清阻塞音 {p,t,k,s}。\n"
        "已知五个名词 N1..N5 的部分表层屈折形式如下：\n"
        + "\n".join(obs_lines)
        + "\n对每个名词，凡能生成其全部已知表层形式的合法底层词干均视为候选词干。"
        "依次求解以下六个目标形式："
        + q_desc
        + "。\n"
        "若某名词的所有候选底层词干在该目标格位下经规则 1~4 推导出同一个表层词形，则输出该小写词形字符串；"
        "若存在至少两个候选底层词干推导出不同表层词形，则该项输出 \"AMBIG\"。按上述六个查询顺序返回 JSON 字符串数组。"
    )
    return prompt, answers


# ---------------------------------------------------------------------------
# Public Suite Entrypoint
# ---------------------------------------------------------------------------


def build(seed=42):
    """Build 9 deterministic, independent tasks."""
    if not isinstance(seed, int) or not (0 <= seed <= 9999999):
        raise ValueError("seed must be an integer in [0, 9999999]")
    from .suite import _case

    specs = [
        ("causal", "data", "因果图干预、碰撞偏倚与反事实必要性", _causal, 8192),
        ("design", "science", "受限试剂下的自适应极小化极大实验设计", _design, 8192),
        ("bitvec", "coding", "六位补码优化等价性与最小反例构造", _bitvec, 8192),
        ("byzantine", "reasoning", "拜占庭歧义与丢包预算下的世界消元", _byzantine, 8192),
        ("saga", "workflow", "嵌套保存点、锁抢占与补偿事务推演", _saga, 8192),
        ("lineage", "context", "多跳数据血缘、回滚重建与合规标签传染", _lineage, 10240),
        ("patterns", "math", "有偏字符流的重叠模式竞速与停时", _patterns, 8192),
        ("fold", "spatial", "非交换多步折纸层序与穿刺展开", _fold, 8192),
        ("morph", "language", "有序音系规则、底层词干重构与格位中和", _morph, 8192),
    ]
    out = []
    for name, category, title, fn, budget in specs:
        rng = random.Random(f"prism/v1/{seed}/{name}")
        prompt, expected = fn(rng)
        out.append(_case(f"prism_{name}", category, title, prompt, expected, budget))
    return out
