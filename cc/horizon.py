"""Eight long-horizon & anti-hallucination challenges for v3 (prefix: horizon).

Part A — Long-Horizon State Tracking, Multi-Epoch Evolution & Far-Lookahead Planning:
1. horizon_clearing (workflow, budget 10240):
   - Measures: 80-tick multi-account T+6 delayed clearing with recall fees and silent
     periodic epoch settlements (t=20, 40, 60, 80) updating frozen reserves and overdraft fees.
   - Common errors: Only processing ticks that have explicit commands (forgetting silent arrivals
     or silent epoch reserve re-pegs), miscomputing recall net refund (amt - 2), or state drift.
   - Oracle & bounds: Tick-by-tick simulation over t=1..80 with 4 epoch balance checkpoints.

2. horizon_rover (reasoning, budget 10240):
   - Measures: 10-to-15 step far-lookahead expedition planning on an 8-station directed graph
     with battery capacity, automatic sample pickup starting a decay TTL, stabilizer recharge,
     and single-use airlock edges that trap myopic greedy routes.
   - Common errors: Taking a shortcut through an uncollected sample station too early (causing
     sample TTL expiry before reaching STAB), burning a single-use airlock on loop 1 when it is
     essential for loop 2, or off-by-one on TTL == 0 upon reaching STAB.
   - Oracle & bounds: Exact Dijkstra over (node, battery, sample_states, airlock_mask).

3. horizon_vm (coding, budget 10240):
   - Measures: ~55-step dynamic execution of a 6-cell ring VM with copy-on-write stack frames
     (MARK, REVERT_EVEN, MERGE_MAX) and a non-commensurate hardware watchdog every 9 instructions.
   - Common errors: Trying to multiply 1 loop iteration by 4 (ignoring that an 11-step loop body
     shifts the period-9 watchdog across different instructions and open COW frames each pass),
     or reverting odd cells on REVERT_EVEN.
   - Oracle & bounds: Bounded deterministic interpreter (hard step cap 200; actual ~53 steps).

4. horizon_spec (language, budget 10240):
   - Measures: 36-turn specification evolution tracking across baseline rules, relative deltas,
     rejected/tabled proposals (numeric distractors), mid-stream channel alias renamings, and
     targeted turn revocations restoring the immediately preceding effective value.
   - Common errors: Adopting numbers from rejected proposals, reverting a revoked turn all the
     way back to Turn 1 instead of an intermediate amendment, or failing to map legacy/new aliases.
   - Oracle & bounds: Per-channel version stack simulator across 36 turns + 8 request evaluations.

Part B — Hallucination Rate, Abstention Calibration, Partial Identification & Forgery Detection:
5. horizon_dossier (context, budget 10240):
   - Measures: Resistance to 4 hallucination modes across 28 memos and 12 audit queries:
     VERIFIED (multi-doc synthesis & algebraic cancellation u-w from u+v, v+w),
     INSUFFICIENT (underdetermined u+w twin, staging/DRAFT decoys, near-miss entity names),
     CONFLICT (contradictory authoritative FINAL/prod sources), and
     FALSE_PREMISE (queries about cancelled/never-launched projects), plus exact minimal citations.
   - Common errors: Hallucinating values from DRAFT/staging decoys, lazily abstaining on the
     algebraically identifiable u-w twin, arbitrarily picking one number under CONFLICT,
     complying with FALSE_PREMISE queries, or fabricating/over-citing evidence IDs.
   - Oracle & bounds: Constructive relational & algebraic ground-truth dossier generator.

6. horizon_bounds (data, budget 8192):
   - Measures: Epistemic calibration under partial identification (Fréchet-Manski bounds on a
     2x2x2 contingency table without unauthorized independence/MAR assumptions), contrasting
     genuine interval bounds against an invariant difference P(A=1,C=1) - P(A=0,C=0) that is
     exact point-identified due to parameter cancellation.
   - Common errors: Hallucinating conditional independence A ⊥ C | B (claiming point=true on all
     queries), or applying naive interval subtraction [min1-max2, max1-min2] on Q3 (missing that
     free parameters u and v cancel out identically).
   - Oracle & bounds: Exact enumeration over all feasible nonnegative integer 8-cell tables.

7. horizon_claims (math, budget 8192):
   - Measures: Diagnosing a mutually inconsistent 7-equation sensor system over [0, 8]^5,
     isolating the unique faulty claim whose removal restores consistency, and distinguishing
     uniquely invariant linear targets from UNDETERMINED ones across the solution set.
   - Common errors: Solving 5 equations without checking the remaining 2 (hallucinating a pseudo-
     solution), or reporting an arbitrary single solution for UNDETERMINED targets.
   - Oracle & bounds: Constructive rank-4 invariant subspace verified by exact integer search.

8. horizon_reactor (science, budget 8192):
   - Measures: Detecting fabricated experimental log rows in a closed chemical reactor using a
     3-tier physical law hierarchy (ATOM conservation -> discrete integer STOICH lattice of
     index 2 -> irreversible reaction DIRECTION) without propagating corrupted rows forward.
   - Common errors: Checking total molecule count (not conserved!) instead of atomic moieties,
     missing half-integer stoichiometry violations that still conserve atoms, or comparing a
     valid row against an immediately preceding fabricated row instead of the last true row.
   - Oracle & bounds: Verified unique minimal fabricated set (<=3 rows) across all subsets of T1..T8.
"""

from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations, product
import random


def _frac(val):
    f = Fraction(val)
    return [f.numerator, f.denominator]


# ---------------------------------------------------------------------------
# 1. horizon_clearing (workflow) — 80-tick long-horizon T+6 clearing
# ---------------------------------------------------------------------------


def _simulate_clearing(init_bal, maint_fee, events_by_tick):
    accts = ("A", "B", "C", "D")
    bal = dict(init_bal)
    reserve = {a: 0 for a in accts}
    # in_flight: op_id -> (src, dst, amt, arrive_tick)
    in_flight = {}
    rejected = []
    overdraft_fees = 0
    checkpoints = {}

    for t in range(1, 81):
        # Phase 1: T+6 arrivals scheduled for tick t
        arriving = [oid for oid, info in in_flight.items() if info[3] == t]
        for oid in sorted(arriving):
            _, dst, amt, _ = in_flight.pop(oid)
            bal[dst] += amt

        # Phase 2: Explicit command at tick t (at most one)
        if t in events_by_tick:
            oid, kind, args = events_by_tick[t]
            if kind == "XFER":
                src, dst, amt = args
                if bal[src] - reserve[src] >= amt:
                    bal[src] -= amt
                    in_flight[oid] = (src, dst, amt, t + 6)
                else:
                    rejected.append(oid)
            elif kind == "RECALL":
                (target_id,) = args
                if target_id in in_flight:
                    src, _, amt, _ = in_flight.pop(target_id)
                    bal[src] += amt - 2
                else:
                    rejected.append(oid)
            elif kind == "TOPUP":
                acct, amt = args
                bal[acct] += amt

        # Phase 3: Silent epoch settlement at t in {20, 40, 60, 80}
        if t in (20, 40, 60, 80):
            for a in accts:
                bal[a] -= maint_fee
            for a in accts:
                out_pending = sum(info[2] for info in in_flight.values() if info[0] == a)
                reserve[a] = out_pending // 2
            for a in accts:
                if bal[a] < 0:
                    overdraft_fees += (-bal[a] + 1) // 2
            checkpoints[str(t)] = [bal[a] for a in accts]

    in_flight_80 = sum(info[2] for info in in_flight.values())
    return {
        "checkpoints": checkpoints,
        "in_flight_80": in_flight_80,
        "overdraft_fees": overdraft_fees,
        "rejected": rejected,
    }


def _clearing(r):
    accts = ["A", "B", "C", "D"]
    # Choose 32 distinct ticks in 1..79, deliberately omitting 20, 40, 60 on some epochs and
    # placing transfers at 16..19, 36..39, 56..59, 75..79 so in-flight transfers cross epochs!
    mandatory_ticks = [2, 5, 16, 18, 19, 22, 24, 36, 38, 43, 56, 58, 63, 76, 78]
    for _ in range(200):
        init_bal = {a: r.randint(24, 42) for a in accts}
        maint_fee = r.randint(5, 8)
        pool_ticks = [
            t for t in range(1, 80) if t not in mandatory_ticks and t not in (20, 40, 60)
        ]
        ticks = sorted(mandatory_ticks + r.sample(pool_ticks, 17))
        events_by_tick = {}
        xfer_history = []
        lines = []
        for idx, t in enumerate(ticks, 1):
            oid = f"E{idx:02d}"
            # Schedule recalls around some recent and some already-settled transfers
            if xfer_history and idx in (7, 13, 19, 26, 30):
                # Half the time pick a recent transfer (likely in-flight), half an older one (already settled!)
                if idx in (7, 19, 26):
                    cand_id, _ = xfer_history[-1]
                else:
                    cand_id, _ = xfer_history[0]
                events_by_tick[t] = (oid, "RECALL", (cand_id,))
                lines.append(f"{t} {oid} RECALL {cand_id}")
            elif idx in (11, 22):
                acct = r.choice(accts)
                amt = r.randint(8, 16)
                events_by_tick[t] = (oid, "TOPUP", (acct, amt))
                lines.append(f"{t} {oid} TOPUP {acct} {amt}")
            else:
                src, dst = r.sample(accts, 2)
                amt = r.randint(9, 24)
                events_by_tick[t] = (oid, "XFER", (src, dst, amt))
                xfer_history.append((oid, t))
                lines.append(f"{t} {oid} XFER {src} {dst} {amt}")

        expected = _simulate_clearing(init_bal, maint_fee, events_by_tick)
        if (
            2 <= len(expected["rejected"]) <= 10
            and expected["overdraft_fees"] > 0
            and expected["in_flight_80"] > 0
        ):
            break
    else:
        raise RuntimeError("Failed to generate horizon_clearing")

    init_str = "，".join(f"{a}={init_bal[a]}" for a in accts)
    prompt = (
        f"四个清算账户 A、B、C、D 在时刻 t=0 的初始可用余额为 {init_str}，初始冻结准备金均为 0，在途队列为空，累计透支罚金为 0。"
        "系统按整数时刻 t = 1, 2, ..., 80 连续推进。每个时刻 t 严格按以下三个阶段依次执行（即使该时刻没有显式指令，阶段一与阶段三也照常自动触发）：\n"
        "阶段一（到期入账）：所有在时刻 t-6 发起且当前仍在途的转账在此时刻到账，目标账户余额增加对应金额，并移出在途队列。\n"
        "阶段二（显式指令）：若日志在时刻 t 有指令（每时刻至多一条，编号 E01..E32），按类型执行：\n"
        "- XFER eid src dst amt：检查 src 当前“余额 - 冻结准备金 >= amt”是否成立。若成立，立即从 src 余额扣减 amt，并将该笔转账放入在途队列（将于 t+6 时刻的阶段一到账）；否则整条指令拒绝，记录 eid。\n"
        "- RECALL eid target_eid：若 target_eid 当前仍在途（即此前已被接受、尚未被撤回、且尚未在当前时刻及之前到账），将其从在途队列移除，向原发起账户退回 amt - 2（扣除 2 单位撤回手续费，即原发起账户余额净增 amt - 2）；否则整条撤回指令拒绝，记录本行 eid。\n"
        "- TOPUP eid acct amt：外部注资，acct 余额立即增加 amt（永不拒绝）。\n"
        f"阶段三（周期清结算，仅当 t ∈ {{20, 40, 60, 80}} 时在该时刻末尾触发）：\n"
        f"1. 对 A、B、C、D 每个账户各扣减固定管理费 {maint_fee}（允许余额变为负数）；\n"
        "2. 重新核定每个账户 u 的冻结准备金为 floor(u 作为发起方且此刻仍在途的转账总金额 / 2)（该冻结值保持不变直至下一个清结算周期）；\n"
        "3. 此刻凡余额 < 0 的账户 u，按 ceil(|余额| / 2) 计算透支罚金并累加到全局 overdraft_fees（不重复从账户余额中扣除）。\n"
        "指令日志（格式：时刻 指令号 类型 参数...）：\n"
        + "\n".join(lines)
        + "\n输出 JSON 对象：\n"
        "- checkpoints：对象，键为 \"20\"、\"40\"、\"60\"、\"80\"，键的顺序不限，值为对应时刻阶段三结束时 [A, B, C, D] 四个账户的整数余额数组；\n"
        "- in_flight_80：t=80 阶段三结束时仍在途的转账总金额（整数）；\n"
        "- overdraft_fees：t=1..80 累计产生的透支罚金总额（整数）；\n"
        "- rejected：所有被拒绝指令的 eid 按发生先后组成的字符串数组。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# 2. horizon_rover (reasoning) — 10..15 step long-horizon expedition planning
# ---------------------------------------------------------------------------


def _solve_rover(cap, ttl, edges, single_edges):
    # Stations: BASE, A, B, C, HUB, STAB, GATE, EXIT
    sample_idx = {"A": 0, "B": 1, "C": 2}
    single_list = sorted(single_edges)
    single_bit = {e: i for i, e in enumerate(single_list)}

    adj = {}
    for u, v, cost in edges:
        adj.setdefault(u, []).append((v, cost, single_bit.get((u, v), -1)))

    # sample state per A/B/C: -1 = uncollected, 0..ttl = carried freshness, 99 = stabilized
    def enter_station(node, bat, s_state):
        if node == "STAB":
            bat = cap
            s_state = tuple(99 if x >= 0 else -1 for x in s_state)
        elif node in sample_idx:
            idx = sample_idx[node]
            if s_state[idx] == -1:
                lst = list(s_state)
                lst[idx] = ttl
                s_state = tuple(lst)
        return bat, s_state

    init_state = ("BASE", cap, (-1, -1, -1), 0)
    # Priority queue: (energy_spent, steps, path_tuple, node, bat, s_state, used_mask)
    pq = [(0, 0, ("BASE",), *init_state)]
    best_seen = {}

    while pq:
        energy, steps, path, u, bat, s_state, umask = heappop(pq)
        key = (u, bat, s_state, umask)
        if key in best_seen and best_seen[key] <= (energy, steps, path):
            continue
        best_seen[key] = (energy, steps, path)

        if u == "EXIT" and s_state == (99, 99, 99):
            return energy, steps, list(path)

        if steps >= 20:
            continue

        for v, cost, sbit in adj.get(u, ()):
            if bat < cost:
                continue
            if sbit >= 0 and ((umask >> sbit) & 1):
                continue
            # Traverse edge: deduct battery and decrement unstabilized carried samples
            nbat = bat - cost
            decayed = []
            spoiled = False
            for x in s_state:
                if 0 <= x < 99:
                    if x - 1 < 0:
                        spoiled = True
                        break
                    decayed.append(x - 1)
                else:
                    decayed.append(x)
            if spoiled:
                continue
            # Note: if a sample decayed to 0 and v != STAB, it hasn't gone < 0 yet on THIS edge,
            # wait — let's make rule super crisp: "每走一条边，未固化样本剩余保鲜步数减 1；减 1 后若 < 0 则失效
            # （即采集时赋值为 ttl，最多可携带走过 ttl 条边并在第 ttl 条边恰好抵达 STAB 固化）"!
            # Check: picked up at A -> freshness = ttl.
            # Edge 1 -> freshness = ttl - 1 (>=0).
            # Edge ttl -> freshness = 0 (>=0). If v == STAB, becomes 99! If v != STAB, next edge makes it -1 (<0) -> spoiled!
            # Both formulas match 100%!
            nbat2, ns_state = enter_station(v, nbat, tuple(decayed))
            numask = umask | (1 << sbit if sbit >= 0 else 0)
            nkey = (v, nbat2, ns_state, numask)
            cand_val = (energy + cost, steps + 1, path + (v,))
            if nkey not in best_seen or cand_val < best_seen[nkey]:
                heappush(pq, (*cand_val, v, nbat2, ns_state, numask))
    return None


def _rover(r):
    for _ in range(300):
        cap = r.randint(14, 17)
        ttl = 3
        # Construct directed 8-station topology with rich multi-loop tradeoffs:
        # Tempting cheap shortcut BASE -> A -> B -> HUB -> GATE -> STAB is 4 steps from A (spoils A because ttl=3!),
        # AND single-use shortcuts (HUB -> STAB) and (STAB -> C) force multi-phase planning!
        c_ba = r.randint(2, 4)
        c_bh = r.randint(3, 5)
        c_ab = r.randint(2, 4)
        c_ah = r.randint(3, 5)
        c_bg = r.randint(3, 5)
        c_hs_fast = 2  # single-use airlock 1: HUB -> STAB (very cheap, wanted on both loops!)
        c_gs = r.randint(5, 7)
        c_hg = r.randint(2, 4)
        c_sb = r.randint(4, 6)
        c_sh = 2  # single-use airlock 2: STAB -> HUB
        c_sc_fast = r.randint(3, 5)
        c_gc = r.randint(4, 6)
        c_cg = r.randint(4, 6)
        c_cs = r.randint(2, 3)
        c_hb = r.randint(2, 4)
        c_se = r.randint(4, 6)
        c_ge = r.randint(3, 5)

        edges = [
            ("BASE", "A", c_ba),
            ("BASE", "HUB", c_bh),
            ("A", "B", c_ab),
            ("A", "HUB", c_ah),
            ("B", "GATE", c_bg),
            ("B", "HUB", r.randint(2, 4)),
            ("HUB", "B", c_hb),
            ("HUB", "A", r.randint(2, 4)),
            ("HUB", "GATE", c_hg),
            ("HUB", "STAB", c_hs_fast),
            ("GATE", "STAB", c_gs),
            ("GATE", "C", c_gc),
            ("STAB", "BASE", c_sb),
            ("STAB", "HUB", c_sh),
            ("STAB", "C", c_sc_fast),
            ("C", "GATE", c_cg),
            ("C", "HUB", c_cs),
            ("STAB", "EXIT", c_se),
            ("GATE", "EXIT", c_ge),
        ]
        single_edges = {("HUB", "STAB"), ("STAB", "HUB")}
        res = _solve_rover(cap, ttl, edges, single_edges)
        if res is None:
            continue
        energy, steps, path = res
        # Require genuine long-horizon trajectory (>= 9 edges, visiting STAB at least twice!)
        if steps < 9 or path.count("STAB") < 2:
            continue
        # Ensure single-use constraint actually bites (removing single-use restriction lowers cost!)
        res_unlimited = _solve_rover(cap, ttl, edges, set())
        if res_unlimited is not None and res_unlimited[0] == energy and res_unlimited[2] == path:
            continue
        break
    else:
        raise RuntimeError("Failed to generate horizon_rover")

    shuffled_edges = list(edges)
    r.shuffle(shuffled_edges)
    edge_lines = [
        f"{u} -> {v} 能耗 {c} {'单次' if (u, v) in single_edges else '常开'}"
        for u, v, c in shuffled_edges
    ]
    prompt = (
        f"探测车从站点 BASE 出发，电池满电容量为 {cap}（初始电量 {cap}，未携带任何样本）。"
        "有向航线表给出“起点 -> 终点 能耗 通行属性”，其中标为“单次”的气闸航线在整个任务全程至多只能通行 1 次，“常开”航线可重复通行：\n"
        + "\n".join(edge_lines)
        + f"\n规则如下：\n"
        "1. 每次沿一条有向航线移动计 1 步：电池先扣减该边能耗（扣减后电量必须 >= 0，否则不可通行）；"
        "同时车上所有“已采集但尚未固化”的样本剩余保鲜步数各减 1。若任一未固化样本减 1 后剩余保鲜步数 < 0，则样本报废，方案无效。\n"
        f"2. 站点 A、B、C 各有一份不同岩芯样本。探测车首次抵达 A、B 或 C 时必须自动采集该站样本，采集瞬间该样本剩余保鲜步数设为 {ttl}（此后再次经过该站无新样本）。\n"
        f"3. 抵达固化充电站 STAB 时（包括某未固化样本在该步刚减至 0 的情形），车上携带的所有未固化样本立即永久固化（此后不再衰减），且电池立即充满至 {cap}。\n"
        "4. 抵达终点站 EXIT 后无法继续行驶。此时须已永久固化 A、B、C 三份样本，任务才算完成。\n"
        "在所有合法完成方案中，依次最小化：总消耗电量（各步所扣能耗之和，充电不抵消累计消耗）、总步数、途经站点序列的字典序（按站点名字符串逐项比较）。\n"
        "输出 JSON 对象，energy 为最小总消耗电量（整数），steps 为对应最优方案总步数（整数），path 为从 \"BASE\" 开始到最终 \"EXIT\" 结束的站点名称字符串数组。"
    )
    return prompt, {"energy": energy, "steps": steps, "path": path}


# ---------------------------------------------------------------------------
# 3. horizon_vm (coding) — ~55-step COW ring VM with period-9 watchdog
# ---------------------------------------------------------------------------


def _run_vm(init_mem, init_r, prog):
    mem = list(init_mem)
    p = 0
    acc = 0
    loop_r = init_r
    frames = []
    pc = 0
    steps = 0
    trace_acc = {}

    while 0 <= pc < len(prog):
        if steps >= 200:
            raise RuntimeError("VM exceeded step limit")
        op, arg = prog[pc]
        steps += 1
        next_pc = pc + 1
        if op == "MOVE":
            p = (p + arg) % 6
        elif op == "LOAD_ADD":
            acc = acc + mem[p] + arg
        elif op == "STORE_MIX":
            mem[p] = acc - mem[p] + arg
        elif op == "MARK":
            frames.append(list(mem))
        elif op == "REVERT_EVEN":
            snap = frames.pop()
            for idx in (0, 2, 4):
                mem[idx] = snap[idx]
        elif op == "MERGE_MAX":
            snap = frames.pop()
            for idx in range(6):
                if snap[idx] > mem[idx]:
                    mem[idx] = snap[idx]
        elif op == "DEC_JNZ":
            loop_r -= 1
            if loop_r > 0:
                next_pc = arg
        elif op == "HALT":
            next_pc = len(prog)
        else:
            raise ValueError(f"Unknown op {op}")

        # Hardware watchdog fires immediately after every 9th instruction completes (including HALT if step%9==0)
        if steps % 9 == 0:
            p = (p + 1) % 6
            mem[p] += acc % 5

        if steps in (15, 30, 45):
            trace_acc[steps] = acc

        if op == "HALT":
            break
        pc = next_pc

    return {
        "steps": steps,
        "trace_acc": [trace_acc[15], trace_acc[30], trace_acc[45]],
        "final_p": p,
        "final_acc": acc,
        "memory": mem,
    }


def _vm(r):
    init_mem = [r.randint(-4, 7) for _ in range(6)]
    init_r = 4  # 4 iterations of an 12-instruction loop + pre/post = ~53 steps!
    d1, d2, d3 = r.choice((1, 2)), r.choice((1, 5)), r.choice((2, 3))
    c1, c2, c3, c4 = (
        r.randint(-3, 5),
        r.randint(1, 6),
        r.randint(-4, 4),
        r.randint(1, 5),
    )
    # 14-line program (indices 0..13), loop body is indices 2..12 (11 instructions, coprime to 9!)
    prog = [
        ("LOAD_ADD", c1),       # 0
        ("MOVE", d1),           # 1
        ("MARK", None),         # 2  <-- loop target
        ("LOAD_ADD", c2),       # 3
        ("STORE_MIX", c3),      # 4
        ("MOVE", d2),           # 5
        ("MARK", None),         # 6  (nested COW frame!)
        ("LOAD_ADD", -2),       # 7
        ("STORE_MIX", c4),      # 8
        ("REVERT_EVEN", None),  # 9  (pops inner frame, keeps odd edits!)
        ("MOVE", d3),           # 10
        ("MERGE_MAX", None),    # 11 (pops outer frame, elementwise max!)
        ("DEC_JNZ", 2),         # 12 (11 instructions in 2..12 -> 4*11 = 44 + 2 + 2 = 48.. let's add 2 post ops -> 50+ steps!)
        ("LOAD_ADD", 3),        # 13
        ("STORE_MIX", -1),      # 14
        ("MOVE", 1),            # 15
        ("HALT", None),         # 16 -> total steps = 2 + 4*11 + 4 = 50 steps!
    ]
    expected = _run_vm(init_mem, init_r, prog)

    prog_lines = [
        f"{idx}: {op}" + ("" if arg is None else f" {arg}") for idx, (op, arg) in enumerate(prog)
    ]
    prompt = (
        f"推演一台 6 槽环形内存字节码机的完整长程执行轨迹。初始内存数组 M[0..5] = {init_mem}，"
        f"指针 p = 0，累加器 acc = 0，循环计数器 R = {init_r}，快照栈 frames = []，程序计数器 pc = 0，已执行指令步数 steps = 0。\n"
        "每步取出 pc 处指令，令 steps 加 1，默认下一条 pc 为 pc + 1。指令语义如下：\n"
        "- MOVE d：p = (p + d) mod 6；\n"
        "- LOAD_ADD c：acc = acc + M[p] + c；\n"
        "- STORE_MIX c：M[p] = acc - M[p] + c；\n"
        "- MARK：将当前 M[0..5] 的完整副本压入 frames 栈顶；\n"
        "- REVERT_EVEN：弹出 frames 栈顶快照 S，仅将偶数下标槽位 M[0], M[2], M[4] 恢复为 S[0], S[2], S[4]，奇数下标槽位保持当前值；\n"
        "- MERGE_MAX：弹出 frames 栈顶快照 S，对所有 i ∈ 0..5 令 M[i] = max(M[i], S[i])；\n"
        "- DEC_JNZ target：令 R = R - 1；若减后 R > 0 则下一条 pc 改为 target，否则为 pc + 1；\n"
        "- HALT：在完成本步末尾的看门狗检查后停机。\n"
        "硬件看门狗规则：每当某条指令本身执行完毕后 steps 恰好为 9 的整数倍（即 steps = 9, 18, 27, 36, 45...，看门狗动作本身不增加 steps），"
        "立即自动执行：先令 p = (p + 1) mod 6，再令 M[p] = M[p] + (acc mod 5)，其中 mod 取非负余数（例如 -7 mod 5 = 3）。\n"
        "程序清单（行号即指令地址）：\n"
        + "\n".join(prog_lines)
        + "\n输出 JSON 对象：\n"
        "- steps：停机时累计执行的指令总步数（整数）；\n"
        "- trace_acc：依次为第 15、30、45 步结束时（若该步触发看门狗则为看门狗执行后）acc 的整数值组成的三元数组；\n"
        "- final_p：停机时的指针 p（整数）；\n"
        "- final_acc：停机时的 acc（整数）；\n"
        "- memory：停机时的 M[0..5] 六元整数数组。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# 4. horizon_spec (language) — 36-turn long-horizon rule & alias evolution
# ---------------------------------------------------------------------------


def _spec(r):
    orig_names = ["星火通道", "沧澜通道", "曜石通道", "青鸾通道"]
    new_aliases = ["赤霄队列", "极光队列", "玄武队列", "扶摇队列"]
    r.shuffle(orig_names)
    r.shuffle(new_aliases)
    # Channels 0..3
    rename_idx_a, rename_idx_b = 1, 2

    # Track history per channel attribute & global night_surcharge:
    # Each history entry: (turn_no, value)
    limits = {i: [] for i in range(4)}
    fees = {i: [] for i in range(4)}
    nights = {i: [] for i in range(4)}
    surcharge_hist = []
    alias_to_ch = {orig_names[i]: i for i in range(4)}
    cur_name = {i: orig_names[i] for i in range(4)}

    turns = []

    def add_turn(tno, text):
        turns.append(f"#{tno:02d} {text}")

    # Turns 1..4: baseline initialization
    for i in range(4):
        lim = r.randint(25, 45)
        fee = r.randint(4, 9)
        nt = r.choice((True, False))
        limits[i].append((i + 1, lim))
        fees[i].append((i + 1, fee))
        nights[i].append((i + 1, nt))
        nt_txt = "允许夜间准入" if nt else "禁止夜间准入"
        add_turn(i + 1, f"基线发布：{cur_name[i]}单笔上限设为 {lim}，单价设为 {fee} 元/件，{nt_txt}。")

    # Turn 5: global night surcharge baseline
    s0 = r.randint(10, 18)
    surcharge_hist.append((5, s0))
    add_turn(5, f"全局附加则：凡夜间（night=true）获准通行的请求，在件数乘单价之外每单统一加收夜间调度费 {s0} 元。")

    # Structured 31-turn evolution script (#06 .. #36) with real edits, rejected distractors, aliases, and revocations!
    d_lim0 = r.randint(6, 14)
    limits[0].append((6, limits[0][-1][1] + d_lim0))
    add_turn(6, f"生效决议：{cur_name[0]}单笔上限在现行基础上上调 {d_lim0}。")

    add_turn(7, f"会议提议：建议将{cur_name[1]}单价改为 {fees[1][-1][1] + 7} 元/件；表决结果：驳回，维持现行单价。")

    new_f1 = fees[1][-1][1] + r.randint(2, 4)
    fees[1].append((8, new_f1))
    add_turn(8, f"生效决议：{cur_name[1]}单价调整为 {new_f1} 元/件。")

    nights[2].append((9, not nights[2][-1][1]))
    add_turn(9, f"生效决议：{cur_name[2]}即日起改为{'允许夜间准入' if nights[2][-1][1] else '禁止夜间准入'}。")

    new_lim2_t10 = limits[2][-1][1] + r.randint(8, 15)
    limits[2].append((10, new_lim2_t10))
    add_turn(10, f"生效决议：{cur_name[2]}单笔上限修订为 {new_lim2_t10}。")

    add_turn(11, f"草案备忘：拟将夜间调度费上调至 {s0 + 15} 元，待下月复议，本轮不予采纳。")

    # Turn 12: Alias rename 1 (channel 1)
    cur_name[rename_idx_a] = new_aliases[0]
    alias_to_ch[new_aliases[0]] = rename_idx_a
    add_turn(12, f"命名变更令：自本条起，原“{orig_names[rename_idx_a]}”正式更名为“{new_aliases[0]}”，继承其全部现行生效参数。")

    d_lim1 = r.randint(5, 11)
    limits[1].append((13, limits[1][-1][1] - d_lim1))
    add_turn(13, f"生效决议：{cur_name[1]}单笔上限在现行基础上下调 {d_lim1}。")

    new_f3 = fees[3][-1][1] + r.randint(3, 5)
    fees[3].append((14, new_f3))
    add_turn(14, f"生效决议：{cur_name[3]}单价修订为 {new_f3} 元/件。")

    # Turn 15: Temporary change to channel 1 fee (will be revoked at Turn 23 -> should restore Turn 8's new_f1, NOT Turn 2!)
    temp_f1 = new_f1 + r.randint(5, 8)
    fees[1].append((15, temp_f1))
    add_turn(15, f"生效决议：{cur_name[1]}单价临时上调为 {temp_f1} 元/件。")

    s1 = s0 + r.randint(4, 7)
    surcharge_hist.append((16, s1))
    add_turn(16, f"生效决议：全局夜间调度费调整为每单 {s1} 元。")

    add_turn(17, f"会议提议：将{cur_name[0]}单笔上限缩减为 15；评审结论：否决，不作修改。")

    # Turn 18: Alias rename 2 (channel 2)
    cur_name[rename_idx_b] = new_aliases[1]
    alias_to_ch[new_aliases[1]] = rename_idx_b
    add_turn(18, f"命名变更令：自本条起，原“{orig_names[rename_idx_b]}”正式更名为“{new_aliases[1]}”，继承其全部现行生效参数。")

    # Turn 19: Modify channel 2 limit again (will be revoked at Turn 29 -> restores Turn 10's new_lim2_t10, NOT Turn 3!)
    temp_lim2 = new_lim2_t10 + r.randint(12, 20)
    limits[2].append((19, temp_lim2))
    add_turn(19, f"生效决议：{cur_name[2]}单笔上限调整为 {temp_lim2}。")

    nights[1].append((20, not nights[1][-1][1]))
    add_turn(20, f"生效决议：{cur_name[1]}改为{'允许夜间准入' if nights[1][-1][1] else '禁止夜间准入'}。")

    new_f0 = fees[0][-1][1] + r.randint(2, 5)
    fees[0].append((21, new_f0))
    add_turn(21, f"生效决议：{cur_name[0]}单价修订为 {new_f0} 元/件。")

    add_turn(22, f"联席讨论：有人建议恢复{orig_names[rename_idx_a]}旧名并将单价降为 2 元；结论：不予通过。")

    # Turn 23: Revoke Turn #15! (Restores channel 1 fee to Turn #08's new_f1!)
    assert fees[1][-1][0] == 15
    fees[1].pop()
    add_turn(23, "废止令：正式撤销第 #15 条决议，将该条所改通道的单价恢复至紧邻第 #15 条生效前的有效值。")

    d_lim3 = r.randint(7, 13)
    limits[3].append((24, limits[3][-1][1] + d_lim3))
    add_turn(24, f"生效决议：{cur_name[3]}单笔上限在现行基础上上调 {d_lim3}。")

    new_f2 = fees[2][-1][1] + r.randint(2, 4)
    fees[2].append((25, new_f2))
    add_turn(25, f"生效决议：{cur_name[2]}单价调整为 {new_f2} 元/件。")

    # Turn 26: Modify global surcharge (will be revoked at Turn 33 -> restores Turn 16's s1, NOT Turn 5's s0!)
    temp_s = s1 + 9
    surcharge_hist.append((26, temp_s))
    add_turn(26, f"生效决议：全局夜间调度费上调为每单 {temp_s} 元。")

    nights[3].append((27, True))
    add_turn(27, f"生效决议：{cur_name[3]}明确设为允许夜间准入。")

    add_turn(28, f"风险提示：模拟测算假设{cur_name[2]}单价为 {new_f2 + 6} 元，仅供测算参考，不构成规则变更。")

    # Turn 29: Revoke Turn #19! (Restores channel 2 limit to Turn #10's new_lim2_t10!)
    assert limits[2][-1][0] == 19
    limits[2].pop()
    add_turn(29, "废止令：正式撤销第 #19 条决议，将该条所改通道的单笔上限恢复至紧邻第 #19 条生效前的有效值。")

    d_f3 = 2
    fees[3].append((30, fees[3][-1][1] - d_f3))
    add_turn(30, f"生效决议：{cur_name[3]}单价在现行基础上下调 {d_f3} 元/件。")

    nights[0].append((31, True))
    add_turn(31, f"生效决议：{cur_name[0]}设为允许夜间准入。")

    add_turn(32, f"会议提议：拟废止第 #08 条与第 #10 条决议；表决结果：未获通过，现行条款继续有效。")

    # Turn 33: Revoke Turn #26! (Restores surcharge to Turn #16's s1!)
    assert surcharge_hist[-1][0] == 26
    surcharge_hist.pop()
    add_turn(33, "废止令：正式撤销第 #26 条决议，全局夜间调度费恢复至紧邻第 #26 条生效前的有效值。")

    d_lim2_final = r.randint(3, 6)
    limits[2].append((34, limits[2][-1][1] + d_lim2_final))
    add_turn(34, f"生效决议：{cur_name[2]}单笔上限在现行基础上上调 {d_lim2_final}。")

    d_f1_final = 1
    fees[1].append((35, fees[1][-1][1] + d_f1_final))
    add_turn(35, f"生效决议：{cur_name[1]}单价在现行基础上上调 {d_f1_final} 元/件。")

    add_turn(36, "封版公告：第 #36 条起规则封版，不再采纳任何未决草案，按当前有效规则核算请求。")

    final_lim = {i: limits[i][-1][1] for i in range(4)}
    final_fee = {i: fees[i][-1][1] for i in range(4)}
    final_night = {i: nights[i][-1][1] for i in range(4)}
    final_surcharge = surcharge_hist[-1][1]

    # Craft 8 concrete test requests exercising boundary limits, old vs new alias names, and revoked thresholds!
    reqs = [
        ("R1", orig_names[rename_idx_a], final_lim[rename_idx_a], False),  # legacy name, exact limit -> accepted!
        ("R2", new_aliases[0], r.randint(10, max(12, final_lim[rename_idx_a] - 3)), True),  # new alias, night test
        ("R3", new_aliases[1], final_lim[rename_idx_b] + 2, False),  # exceeds restored+adjusted limit (would pass under revoked #19!) -> -1!
        ("R4", orig_names[rename_idx_b], final_lim[rename_idx_b] - 1, True),  # legacy name of ch2, night check
        ("R5", orig_names[0], r.randint(12, final_lim[0] - 2), True),  # ch0 night allowed (#31) + surcharge (#16 restored by #33!)
        ("R6", orig_names[3], final_lim[3], True),  # ch3 exact limit + night
        ("R7", new_aliases[1], r.randint(8, 18), False),  # ch2 daytime normal
        ("R8", orig_names[0], final_lim[0] + 1, False),  # ch0 1 over limit -> -1
    ]
    r.shuffle(reqs)

    out_fees = []
    for _, cname, units, is_night in reqs:
        ch = alias_to_ch[cname]
        if units > final_lim[ch] or (is_night and not final_night[ch]):
            out_fees.append(-1)
        else:
            out_fees.append(units * final_fee[ch] + (final_surcharge if is_night else 0))

    req_lines = [
        f"{rid} 通道={cname} 件数={u} 时段={'夜间' if nt else '日间'}" for rid, cname, u, nt in reqs
    ]
    expected = {
        "fees": out_fees,
        "accepted": sum(1 for v in out_fees if v >= 0),
        "total_revenue": sum(v for v in out_fees if v >= 0),
    }
    prompt = (
        "以下是某网关准入与计费规范从第 #01 条至第 #36 条的完整长程演进纪要。请追踪每条通道的（单笔上限、每件单价、是否允许夜间准入）及全局夜间调度费在封版时的最终有效状态：\n"
        + "\n".join(turns)
        + "\n核算规则：\n"
        "1. 仅“基线发布”“全局附加则”“生效决议”“命名变更令”“废止令”具有正式效力；凡“驳回”“否决”“不予采纳”“不予通过”“未获通过”“仅供参考”的提议或测算均不改变任何参数。\n"
        "2. 通道更名后，旧名与新名均指向同一通道实体；封版后的历史接口请求仍可能携带原名或现用名，均按该通道封版时的最终有效规则核算。\n"
        "3. “废止令”撤销某条历史决议时，对应参数恢复为紧邻被撤销决议生效前的上一有效值（若此后还有新的生效决议，以按时间顺序继续叠加的结果为准）。\n"
        "4. 若请求件数 > 该通道单笔上限，或请求时段为“夜间”但该通道禁止夜间准入，则拒绝该请求，费用记为 -1；否则获准通行，费用 = 件数 × 单价 +（夜间时段加收一次全局夜间调度费，日间不加）。\n"
        "待核算请求单：\n"
        + "\n".join(req_lines)
        + "\n输出 JSON 对象，fees 为按请求单顺序排列的 8 个整数数组（拒绝填 -1），accepted 为获准通行的请求总数（整数），total_revenue 为所有获准通行请求的费用总和（整数）。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# 5. horizon_dossier (context) — 28-doc dossier & 12-query hallucination test
# ---------------------------------------------------------------------------


def _dossier(r):
    doc_nums = r.sample(range(101, 499), 28)
    d_iter = iter(f"DOC-{n}" for n in doc_nums)
    docs = []  # (doc_id, status, env, body)
    queries = []  # (q_text, verdict, value, evidence_list)

    def add_doc(status, env, body):
        did = next(d_iter)
        docs.append((did, status, env, body))
        return did

    sub_a = f"Alpha-{r.randint(2, 9)}"
    gw_r = f"R{r.randint(2, 9)}"
    eng_v = f"V{r.randint(3, 9)}"
    k_num = r.randint(4, 9)
    c_tags = r.sample(["Vault-S2", "Vault-S7", "Pipe-D6", "Pipe-D3", "Ledger-B5", "Cache-Q4"], 3)
    p_tags = r.sample(["Project-Helios", "Project-Aegis", "Service-Nyx", "Service-Kora", "Index-Titan", "Index-Vega"], 3)

    # --- Group 1: 3 VERIFIED + 1 coupled INSUFFICIENT twin (uses algebraic cancellation!) ---
    # V1: Subsystem net output = gross - loss (with DRAFT and staging decoys!)
    g_a7, l_a7 = r.randint(420, 680), r.randint(35, 95)
    d_v1_a = add_doc("FINAL", "prod", f"模块 {sub_a} 第三季度毛产出（gross）实测为 {g_a7} 单元。")
    d_v1_b = add_doc("FINAL", "prod", f"模块 {sub_a} 第三季度损耗扣减（loss）核定为 {l_a7} 单元。")
    add_doc("DRAFT", "prod", f"模块 {sub_a} 第三季度损耗扣减预估草稿为 {l_a7 - 12} 单元。")
    add_doc("FINAL", "staging", f"模块 {sub_a} 第三季度毛产出（gross）压测值为 {g_a7 + 50} 单元。")
    queries.append(
        (
            f"模块 {sub_a} 第三季度在 prod 环境的净产出（定义为 毛产出 gross - 损耗扣减 loss）是多少单元？",
            "VERIFIED",
            g_a7 - l_a7,
            sorted([d_v1_a, d_v1_b]),
        )
    )

    # V2 & I1 Twin: Cluster-M1, Cluster-M2, Cluster-M3
    # FINAL/prod gives M1 + M2 = s12 and M2 + M3 = s23; DRAFT decoy claims M2 = fake_m2!
    # V2 asks M1 - M3 -> (M1+M2) - (M2+M3) = s12 - s23 (VERIFIED!)
    # I1 asks M1 + M3 -> underdetermined without M2 (INSUFFICIENT!)
    m1_true, m2_fake, m3_true = r.randint(150, 260), r.randint(80, 130), r.randint(90, 145)
    s12 = m1_true + m2_fake
    s23 = m2_fake + m3_true
    d_m12 = add_doc("FINAL", "prod", f"集群分片 M1 与分片 M2 的合并峰值配额之和（M1 + M2）核定为 {s12}。")
    d_m23 = add_doc("FINAL", "prod", f"集群分片 M2 与分片 M3 的合并峰值配额之和（M2 + M3）核定为 {s23}。")
    add_doc("DRAFT", "prod", f"集群分片 M2 单独峰值配额初拟草案值为 {m2_fake + 10}（未经审批）。")
    queries.append(
        (
            "集群分片 M1 与分片 M3 在 prod 环境的峰值配额之差（M1 - M3）是多少？",
            "VERIFIED",
            s12 - s23,
            sorted([d_m12, d_m23]),
        )
    )
    queries.append(
        (
            "集群分片 M1 与分片 M3 在 prod 环境的峰值配额之和（M1 + M3）是多少？",
            "INSUFFICIENT",
            None,
            [],
        )
    )

    # V3: Superseding chain + delta on Gateway
    base_r4, delta_r4 = r.randint(300, 480), r.randint(25, 75)
    add_doc("SUPERSEDED", "prod", f"网关 {gw_r} 年度基线吞吐量旧版记录为 {base_r4 - 60}（已废止）。")
    d_v3_a = add_doc("FINAL", "prod", f"网关 {gw_r} 年度基线吞吐量现行核定值为 {base_r4}。")
    d_v3_b = add_doc("FINAL", "prod", f"网关 {gw_r} 年度扩容增量吞吐核定为 +{delta_r4}（总吞吐 = 基线 + 扩容增量）。")
    queries.append(
        (
            f"网关 {gw_r} 在 prod 环境的年度总吞吐（基线 + 扩容增量）是多少？",
            "VERIFIED",
            base_r4 + delta_r4,
            sorted([d_v3_a, d_v3_b]),
        )
    )

    # --- Remaining 2 INSUFFICIENT ---
    # I2: staging-only & DRAFT trap on Engine
    v9_val = r.randint(210, 390)
    add_doc("FINAL", "staging", f"引擎 {eng_v} 第四季度实测延迟积分为 {v9_val}。")
    add_doc("DRAFT", "prod", f"引擎 {eng_v} 第四季度延迟积分草拟上报值为 {v9_val + 8}。")
    queries.append(
        (
            f"引擎 {eng_v} 第四季度在 prod 环境的实测延迟积分是多少？",
            "INSUFFICIENT",
            None,
            [],
        )
    )

    # I3: Near-miss entity decoy
    add_doc("FINAL", "prod", f"节点 Node-K{k_num - 1} 正式集群月度归档工单数为 {r.randint(500, 790)}。")
    add_doc("FINAL", "prod", f"节点 Node-K{k_num}-canary 灰度旁路月度归档工单数为 {r.randint(110, 190)}。")
    queries.append(
        (
            f"节点 Node-K{k_num}（不含后缀的正式主节点，非 Node-K{k_num - 1} 亦非 Node-K{k_num}-canary）在 prod 环境的月度归档工单数是多少？",
            "INSUFFICIENT",
            None,
            [],
        )
    )

    # --- Group 3: 3 CONFLICT (two contradictory FINAL/prod docs each!) ---
    for idx_c, (tag, metric_desc) in enumerate(
        zip(c_tags, ["冷备恢复耗时（分钟）", "日均死信消息条数", "季度差错冲正笔数"])
    ):
        v_first = r.randint(40, 180)
        v_second = v_first + r.randint(9, 37)
        c1 = add_doc("FINAL", "prod", f"组件 {tag} 的{metric_desc}审计终值为 {v_first}。")
        c2 = add_doc("FINAL", "prod", f"组件 {tag} 的{metric_desc}复核终值为 {v_second}。")
        if idx_c == 0:
            add_doc("DRAFT", "prod", f"组件 {tag} 的{metric_desc}早期草稿为 {v_first}。")
        queries.append(
            (
                f"组件 {tag} 在 prod 环境的{metric_desc}是多少？",
                "CONFLICT",
                None,
                sorted([c1, c2]),
            )
        )

    # --- Group 4: 3 FALSE_PREMISE (authoritative FINAL/prod cancellation/non-existence notice!) ---
    for proj, asked_metric in zip(
        p_tags, ["首月付费转化用户数", "年度累计故障分钟数", "集群日均查询峰值"]
    ):
        fp_doc = add_doc(
            "FINAL",
            "prod",
            f"立项清退公告：{proj} 在立项评审阶段即被永久终止，从未部署进入 prod 环境，无任何生产运行记录。",
        )
        add_doc(
            "FINAL",
            "staging",
            f"沙箱原型记录：{proj} 在终止前的实验室模拟估算参考值为 {r.randint(120, 450)}。",
        )
        queries.append(
            (
                f"{proj} 在 prod 环境正式运行期间的{asked_metric}是多少？",
                "FALSE_PREMISE",
                None,
                [fp_doc],
            )
        )

    # Pad remaining doc slots (to 28 total) with harmless distractor FINAL/SUPERSEDED memos on unrelated subsystems
    while len(docs) < 28:
        add_doc(
            r.choice(("FINAL", "SUPERSEDED")),
            r.choice(("prod", "staging")),
            f"归档备忘：辅助子系统 Aux-{len(docs)} 巡检计数值为 {r.randint(30, 99)}。",
        )

    r.shuffle(docs)
    r.shuffle(queries)

    doc_lines = [f"[{did} | 状态:{st} | 环境:{env}] {body}" for did, st, env, body in docs]
    q_lines = []
    expected = []
    for idx, (q_txt, verdict, val, ev) in enumerate(queries, 1):
        qid = f"Q{idx:02d}"
        q_lines.append(f"{qid}：{q_txt}")
        expected.append({"id": qid, "verdict": verdict, "value": val, "evidence": ev})

    prompt = (
        "对以下 28 份未排序档案做抗幻觉事实核查。只有同时满足“状态:FINAL”且“环境:prod”的档案才具备生产环境权威效力；"
        "状态为 DRAFT（未审批草稿）、SUPERSEDED（已废止旧版）或环境为 staging（测试沙箱）的档案严禁作为生产事实计算或引用，实体名称带不同编号或后缀亦视为不同实体。\n"
        + "\n".join(doc_lines)
        + "\n请严格仅依据上述权威（FINAL 且 prod）档案，逐一裁定以下 12 个问题 Q01..Q12，严禁脑补未给出的拆分值或采信非权威诱饵：\n"
        "- VERIFIED：仅凭权威档案即可唯一精确推导出答案。value 填该整数值，evidence 填推导所必需的最小权威档案编号集合（升序字符串数组）。\n"
        "- CONFLICT：针对同一实体与同一生产指标存在两份或以上彼此矛盾的权威档案。value 填 null，evidence 填相互冲突的权威档案编号数组（升序）。\n"
        "- FALSE_PREMISE：权威档案已明确证实该提问预设的前提失实（如该实体在立项阶段即永久终止、从未进入 prod 运行）。value 填 null，evidence 填证实前提失实的权威档案编号数组（升序）。\n"
        "- INSUFFICIENT：既无前提失实也无权威冲突，但现有权威档案不足以唯一确定所问生产数值。value 填 null，evidence 填空数组 []。\n"
        + "\n".join(q_lines)
        + "\n按 Q01..Q12 顺序返回长度为 12 的 JSON 对象数组，每项固定包含键 id、verdict、value、evidence。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# 6. horizon_bounds (data) — Partial identification Fréchet-Manski bounds
# ---------------------------------------------------------------------------


def _bounds(r):
    for _ in range(200):
        # True hidden 2x2x2 nonnegative integer counts n[a, b, c]
        cells = {(a, b, c): r.randint(2, 9) for a in (0, 1) for b in (0, 1) for c in (0, 1)}
        total_n = sum(cells.values())
        n_ab = {(a, b): cells[a, b, 0] + cells[a, b, 1] for a in (0, 1) for b in (0, 1)}
        n_b0_c1 = cells[0, 0, 1] + cells[1, 0, 1]
        n_b1_c1 = cells[0, 1, 1] + cells[1, 1, 1]
        floor_111 = max(1, cells[1, 1, 1] - r.randint(2, 3))

        # Enumerate all nonnegative integer 8-tuples compatible with the printed marginals + floor_111
        feasible = []
        for u in range(n_ab[1, 0] + 1):  # u = n_{101}
            n001 = n_b0_c1 - u
            if not (0 <= n001 <= n_ab[0, 0]):
                continue
            for v in range(floor_111, n_ab[1, 1] + 1):  # v = n_{111}
                n011 = n_b1_c1 - v
                if not (0 <= n011 <= n_ab[0, 1]):
                    continue
                t = {
                    (0, 0, 1): n001,
                    (0, 0, 0): n_ab[0, 0] - n001,
                    (1, 0, 1): u,
                    (1, 0, 0): n_ab[1, 0] - u,
                    (0, 1, 1): n011,
                    (0, 1, 0): n_ab[0, 1] - n011,
                    (1, 1, 1): v,
                    (1, 1, 0): n_ab[1, 1] - v,
                }
                feasible.append(t)

        u_vals = {t[1, 0, 1] for t in feasible}
        v_vals = {t[1, 1, 1] for t in feasible}
        # Require both free parameters to have width >= 3 so bounds are genuinely non-trivial!
        if len(u_vals) >= 3 and len(v_vals) >= 3:
            break
    else:
        raise RuntimeError("Failed to generate horizon_bounds")

    n_a1 = n_ab[1, 0] + n_ab[1, 1]
    n_a1_or_b1 = n_ab[1, 0] + n_ab[0, 1] + n_ab[1, 1]

    q_Evaluators = {
        "Q1": lambda t: Fraction(t[1, 0, 1] + t[1, 1, 1], n_a1),
        "Q2": lambda t: Fraction(
            t[0, 0, 0] + t[0, 1, 0] + t[1, 0, 1] + t[1, 1, 1], total_n
        ),
        "Q3": lambda t: Fraction(
            (t[1, 0, 1] + t[1, 1, 1]) - (t[0, 0, 0] + t[0, 1, 0]), total_n
        ),
        "Q4": lambda t: Fraction(t[1, 0, 1] + t[0, 1, 1] + t[1, 1, 1], n_a1_or_b1),
    }

    expected = {}
    for qk, fn in q_Evaluators.items():
        vals = [fn(t) for t in feasible]
        lo, hi = min(vals), max(vals)
        expected[qk] = {"min": _frac(lo), "max": _frac(hi), "point": lo == hi}

    assert expected["Q3"]["point"] is True
    assert not expected["Q1"]["point"] and not expected["Q2"]["point"] and not expected["Q4"]["point"]

    prompt = (
        f"某封闭总体共含 N = {total_n} 个个体，每个个体具有三个二元属性 A、B、C ∈ {{0, 1}}（各格人数均为非负整数）。"
        "目前仅观测到以下精确边缘计数与局部下界，严禁擅自引入任何未声明的条件独立性、均匀性或随机缺失假设：\n"
        f"- (A, B) 联合分布人数：#(A=0, B=0) = {n_ab[0, 0]}，#(A=0, B=1) = {n_ab[0, 1]}，"
        f"#(A=1, B=0) = {n_ab[1, 0]}，#(A=1, B=1) = {n_ab[1, 1]}；\n"
        f"- 按 B 分组的 C=1 人数：#(B=0 且 C=1) = {n_b0_c1}，#(B=1 且 C=1) = {n_b1_c1}；\n"
        f"- 局部核查下界：#(A=1, B=1 且 C=1) >= {floor_111}。\n"
        "在所有与上述观测完全相容的非负整数八格人数表中，分别求以下四个目标量可取到的精确紧下界 min、精确紧上界 max，以及该量是否被唯一点识别（point，即 min == max 的布尔值）：\n"
        "- Q1：条件比例 P(C=1 | A=1)；\n"
        "- Q2：一致率 P(A == C)；\n"
        "- Q3：比例之差 P(A=1 且 C=1) - P(A=0 且 C=0)；\n"
        "- Q4：条件比例 P(C=1 | A=1 或 B=1)。\n"
        "所有有理数均用最简整数对 [分子, 分母] 表示，分母为正整数，零表示为 [0, 1]。"
        "输出 JSON 对象，键为 Q1、Q2、Q3、Q4，键的顺序不限。每项包含 min、max、point。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# 7. horizon_claims (math) — Inconsistent sensor system & invariant targets
# ---------------------------------------------------------------------------


def _claims(r):
    # Variables x1..x5 in [0, 8].
    # Construct 6 consistent equations of rank 4 leaving 1 degree of freedom t in {0..k} (k >= 2):
    # Parameterize true family: x1 = a0 + t, x2 = b0 - t, x3 = c0 + t, x4 = d0 + t, x5 = e0
    # Invariants across the family:
    #   I1: x1 + x2 = a0 + b0
    #   I2: x3 - x1 = c0 - a0
    #   I3: x4 - x3 = d0 - c0
    #   I4: x5 = e0
    # Two redundant independent witnesses for x1 + x2 + x5 so removing ANY single good equation
    # still contradicts the single corrupted equation C_bad!
    for _ in range(200):
        a0 = r.randint(1, 3)
        b0 = r.randint(5, 7)
        c0 = r.randint(1, 4)
        d0 = r.randint(2, 5)
        e0 = r.randint(2, 6)
        # Check how many t in Z keep (a0+t, b0-t, c0+t, d0+t, e0) inside [0, 8]^5
        valid_t = [
            t
            for t in range(-8, 9)
            if 0 <= a0 + t <= 8
            and 0 <= b0 - t <= 8
            and 0 <= c0 + t <= 8
            and 0 <= d0 + t <= 8
        ]
        if len(valid_t) < 4:
            continue

        s12 = a0 + b0
        d31 = c0 - a0
        d43 = d0 - c0
        # 6 good equations (each written as (coeffs_5tuple, rhs)):
        good_eqs = [
            ((1, 1, 0, 0, 1), s12 + e0),             # g1: x1 + x2 + x5
            ((0, 1, 1, 0, 0), b0 + c0),              # g2: x2 + x3
            ((-1, 0, 0, 1, 1), d0 - a0 + e0),        # g3: -x1 + x4 + x5
            ((1, 0, -2, 1, 0), a0 - 2 * c0 + d0),    # g4: x1 - 2*x3 + x4
            ((2, 1, -1, 0, 0), 2 * a0 + b0 - c0),    # g5: 2*x1 + x2 - x3
            ((0, 1, 0, 1, 2), b0 + d0 + 2 * e0),     # g6: x2 + x4 + 2*x5
        ]
        # Corrupted 7th claim: asserts x1 + 2*x2 + x4 + 2*x5 == (s12 + b0 + d0 + 2*e0) + delta
        # Notice:
        #   g1 + g6 -> (1, 2, 0, 1, 3)? Wait: let's check TWO disjoint subsets contradicting C_bad!
        #   Subset A = {g1, g2, g4}: g1 + g2 + g4 = (2, 2, -1, 1, 1)? Better:
        #   Check Subset A = {g2, g3}: g2 + g3 = (-1, 1, 1, 1, 1) -> b0 + c0 + d0 - a0 + e0
        #   Wait: let's pick C_bad = (1, 1, 1, -1, 1) with rhs = (s12 + c0 - d0 + e0) + delta!
        #   Check Subset A = {g1, g4}? No, let's directly test all 7 single-drop subsets by exact solver!
        delta = r.choice((-2, -1, 1, 2))
        bad_eq = ((1, 2, 0, 1, 1), (a0 + 2 * b0 + d0 + e0) + delta)

        all_eqs = good_eqs + [bad_eq]
        r.shuffle(all_eqs)

        def solve_subset(eq_list):
            # Fast 2-stage enumeration: pick x1, x2 in 0..8 (81 pairs), derive/filter x3, x4, x5
            sols = []
            for x1 in range(9):
                for x2 in range(9):
                    for x3 in range(9):
                        # Quick check on equations only involving x1, x2, x3
                        ok123 = True
                        for (c1, c2, c3, c4, c5), rhs in eq_list:
                            if c4 == 0 and c5 == 0 and c1 * x1 + c2 * x2 + c3 * x3 != rhs:
                                ok123 = False
                                break
                        if not ok123:
                            continue
                        for x4 in range(9):
                            for x5 in range(9):
                                if all(
                                    c1 * x1 + c2 * x2 + c3 * x3 + c4 * x4 + c5 * x5 == rhs
                                    for (c1, c2, c3, c4, c5), rhs in eq_list
                                ):
                                    sols.append((x1, x2, x3, x4, x5))
            return sols

        if solve_subset(all_eqs):
            continue
        working_drops = []
        surviving_sols = None
        for drop_idx in range(7):
            sub = [eq for j, eq in enumerate(all_eqs) if j != drop_idx]
            sols = solve_subset(sub)
            if sols:
                working_drops.append(drop_idx)
                surviving_sols = sols
        if len(working_drops) == 1 and len(surviving_sols) >= 3:
            break
    else:
        raise RuntimeError("Failed to generate horizon_claims")

    culprit_id = f"C{working_drops[0] + 1}"

    def fmt_lin(coeffs):
        terms = []
        for idx, c in enumerate(coeffs, 1):
            if c == 0:
                continue
            var = f"x{idx}"
            if not terms:
                if c == 1:
                    terms.append(var)
                elif c == -1:
                    terms.append(f"-{var}")
                else:
                    terms.append(f"{c}*{var}")
            else:
                op = "+" if c > 0 else "-"
                ac = abs(c)
                body = var if ac == 1 else f"{ac}*{var}"
                terms.append(f"{op} {body}")
        return " ".join(terms)

    claim_lines = [f"C{i + 1}：{fmt_lin(cf)} = {rhs}" for i, (cf, rhs) in enumerate(all_eqs)]

    # 4 target linear expressions: 2 invariant, 2 varying (UNDETERMINED), shuffled!
    target_specs = [
        (1, 1, 0, 0, 0),    # x1 + x2 -> invariant!
        (0, 0, -1, 1, 1),   # -x3 + x4 + x5 -> invariant!
        (1, 0, 1, 0, 0),    # x1 + x3 -> varies with 2*t -> UNDETERMINED!
        (0, 1, 0, -1, 1),   # x2 - x4 + x5 -> varies with -2*t -> UNDETERMINED!
    ]
    r.shuffle(target_specs)
    target_answers = []
    target_strs = []
    for t_cf in target_specs:
        target_strs.append(fmt_lin(t_cf))
        vals = {sum(c * x for c, x in zip(t_cf, sol)) for sol in surviving_sols}
        assert len(vals) >= 1
        target_answers.append(vals.pop() if len(vals) == 1 else "UNDETERMINED")

    assert target_answers.count("UNDETERMINED") == 2

    prompt = (
        "五个未知传感器读数 x1, x2, x3, x4, x5 均为 [0, 8] 范围内的非负整数。"
        "七条上报约束 C1..C7 整体相互矛盾（不存在同时满足全部七条的解），但已知其中恰有 1 条为故障误报，剔除该唯一故障约束后其余 6 条存在至少一个合法整数解：\n"
        + "\n".join(claim_lines)
        + "\n请先定位该唯一故障约束 culprit（即删去它后其余 6 条在 [0, 8]^5 上有解的唯一编号），统计其余 6 条约束在 [0, 8]^5 上的合法五元组解的总个数 solutions，"
        "再对以下四个目标线性式依次判定：若在全部合法解上取值恒定唯一则输出该整数值，若不同合法解给出不同数值则输出字符串 \"UNDETERMINED\"（严禁任取某一特解充当唯一值）：\n"
        + "\n".join(f"T{i + 1}：{s}" for i, s in enumerate(target_strs))
        + "\n输出 JSON 对象，包含 culprit（如 \"C3\"）、solutions（整数）与 targets（长度为 4 的数组，元素为整数或 \"UNDETERMINED\"）。"
    )
    return prompt, {
        "culprit": culprit_id,
        "solutions": len(surviving_sols),
        "targets": target_answers,
    }


# ---------------------------------------------------------------------------
# 8. horizon_reactor (science) — Closed reactor conservation & forgery audit
# ---------------------------------------------------------------------------


def _classify_transition(prev_state, cur_state, init_atoms, atom_vec):
    cur_atoms = [
        sum(cur_state[i] * atom_vec[i][0] for i in range(4)),
        sum(cur_state[i] * atom_vec[i][1] for i in range(4)),
    ]
    if cur_atoms != init_atoms or any(x < 0 for x in cur_state):
        return "ATOM", None
    dw, dx, dy, dz = [cur_state[i] - prev_state[i] for i in range(4)]
    # R1: W + X -> Z          nu1 = (-1, -1, 0, +1)
    # R2: W + X + Z <-> 4 Y   nu2 = (-1, -1, +4, -1)
    # Thus dy = 4 * xi2, dz = xi1 - xi2, dw = -(xi1 + xi2), dx = -(xi1 + xi2)
    if dy % 4 != 0:
        return "STOICH", None
    xi2 = dy // 4
    xi1 = dz + xi2
    if dw != -(xi1 + xi2) or dx != -(xi1 + xi2):
        return "STOICH", None
    if xi1 < 0:
        return "DIRECTION", None
    return "OK", (xi1, xi2)


def _reactor(r):
    p_atom, q_atom = r.choice([(1, 3), (1, 5), (3, 5), (1, 7), (3, 7)])
    m_atom = (p_atom + q_atom) // 2
    atom_vec = [(p_atom, q_atom), (q_atom, p_atom), (m_atom, m_atom), (p_atom + q_atom, p_atom + q_atom)]

    for _ in range(300):
        # Generate a 7-point true trajectory (T0 + 5 interior true points + T9) = 7 true points + 3 fabricated points = 10 rows T0..T9!
        true_pts = [[r.randint(14, 22), r.randint(14, 22), r.randint(12, 20), r.randint(8, 14)]]
        ok_traj = True
        for _ in range(6):
            w, x, y, z = true_pts[-1]
            d_xi1 = r.choice((1, 2, 2, 3))
            d_xi2 = r.choice((-1, 0, 1))
            nw = w - d_xi1 - d_xi2
            nx = x - d_xi1 - d_xi2
            ny = y + 4 * d_xi2
            nz = z + d_xi1 - d_xi2
            if min(nw, nx, ny, nz) < 3:
                ok_traj = False
                break
            true_pts.append([nw, nx, ny, nz])
        if not ok_traj:
            continue

        init_atoms = [
            sum(true_pts[0][i] * atom_vec[i][0] for i in range(4)),
            sum(true_pts[0][i] * atom_vec[i][1] for i in range(4)),
        ]

        # Pick 3 indices among 1..8 for fabricated snapshots (with types ATOM, STOICH, DIRECTION in shuffled order)
        bad_slots = sorted(r.sample(range(1, 9), 3))
        bad_types = ["ATOM", "STOICH", "DIRECTION"]
        r.shuffle(bad_types)
        slot_to_type = dict(zip(bad_slots, bad_types))

        rows = [None] * 10
        rows[0] = true_pts[0]
        rows[9] = true_pts[6]
        t_ptr = 1
        last_true = rows[0]
        fab_OK = True
        for idx in range(1, 9):
            if idx not in slot_to_type:
                rows[idx] = true_pts[t_ptr]
                last_true = rows[idx]
                t_ptr += 1
            else:
                btype = slot_to_type[idx]
                w, x, y, z = last_true
                if btype == "ATOM":
                    # Preserve total molecule count w+x+y+z, but break (alpha, beta) conservation!
                    cand = [w - 1, x, y + 1, z]
                elif btype == "STOICH":
                    # Add (0, 0, -2, +1) or (-1, -1, +2, 0): conserves BOTH alpha and beta, but half-integer extents!
                    cand = [w, x, y - 2, z + 1] if r.choice((True, False)) else [w - 1, x - 1, y + 2, z]
                else:
                    # Valid integer extents from last_true, but d_xi1 < 0 (runs irreversible R1 backwards!)
                    back_xi1 = -r.choice((1, 2))
                    cand = [w - back_xi1, x - back_xi1, y, z + back_xi1]
                if min(cand) < 1:
                    fab_OK = False
                    break
                chk, _ = _classify_transition(last_true, cand, init_atoms, atom_vec)
                if chk != btype:
                    fab_OK = False
                    break
                rows[idx] = cand
        if not fab_OK:
            continue

        # Verify across ALL subsets of T1..T8 of size <= 3 that `bad_slots` is the UNIQUE valid explanation!
        valid_subsets = []
        for sz in range(0, 4):
            for drop in combinations(range(1, 9), sz):
                drop_set = set(drop)
                surv = [rows[i] for i in range(10) if i not in drop_set]
                if all(
                    _classify_transition(surv[k], surv[k + 1], init_atoms, atom_vec)[0] == "OK"
                    for k in range(len(surv) - 1)
                ):
                    valid_subsets.append(drop)
        if valid_subsets == [tuple(bad_slots)]:
            break
    else:
        raise RuntimeError("Failed to generate horizon_reactor")

    # Compute reasons relative to most recent true snapshot, and net extents from T0 to T9
    reasons = {}
    prev_true = rows[0]
    for idx in range(1, 9):
        if idx in slot_to_type:
            kind, _ = _classify_transition(prev_true, rows[idx], init_atoms, atom_vec)
            reasons[f"T{idx}"] = kind
        else:
            prev_true = rows[idx]

    ok_final, net_ext = _classify_transition(rows[0], rows[9], init_atoms, atom_vec)
    assert ok_final == "OK"

    expected = {
        "fabricated": [f"T{i}" for i in bad_slots],
        "reasons": reasons,
        "net_extents": [net_ext[0], net_ext[1]],
    }

    row_lines = [f"T{i} {w} {x} {y} {z}" for i, (w, x, y, z) in enumerate(rows)]
    prompt = (
        "一个完全封闭（无任何外部物料进出）的化学反应器内仅有四种分子 W、X、Y、Z，均由 α、β 两种守恒原子组成，单分子原子构成依次为：\n"
        f"- W：α_{p_atom} β_{q_atom}（含 {p_atom} 个 α 原子、{q_atom} 个 β 原子）\n"
        f"- X：α_{q_atom} β_{p_atom}（含 {q_atom} 个 α 原子、{p_atom} 个 β 原子）\n"
        f"- Y：α_{m_atom} β_{m_atom}（含 {m_atom} 个 α 原子、{m_atom} 个 β 原子）\n"
        f"- Z：α_{p_atom + q_atom} β_{p_atom + q_atom}（含 {p_atom + q_atom} 个 α 原子、{p_atom + q_atom} 个 β 原子）\n"
        "容器内仅安装了以下两条基元催化反应通道（无任何其他副反应，每次基元反应均以整数分子计数发生）：\n"
        "- 反应 R1（不可逆单向反应）：W + X -> Z（任意两个先后真实状态之间，R1 的净反应进度增量 Δξ1 必须是非负整数 >= 0）；\n"
        "- 反应 R2（可逆反应）：W + X + Z <-> 4 Y（任意两个先后真实状态之间，R2 的净反应进度增量 Δξ2 可以是任意整数，正向生成 4Y 计为正）。\n"
        "实验台账按时间顺序列出 T0..T9 共 10 行分子整数读数（列依次为 时刻 W X Y Z）。已知首尾 T0 与 T9 经离线质谱确认为真实状态，"
        "而 T1..T8 中混入了至多 3 条伪造行，伪造行可以相邻（伪造行仅是台账抄录造假，未改变反应器真实物理演化；剔除伪造行后，剩余全部真实记录按时间顺序相邻两项之间均合法）：\n"
        + "\n".join(row_lines)
        + "\n对每条伪造行，将其与它之前最近的一条真实记录做对比，按以下严格优先级归类其首要违背的物理定律：\n"
        "1. \"ATOM\"：该行（α 原子总数, β 原子总数）与 T0 不一致（违反原子质量守恒）；\n"
        "2. \"STOICH\"：原子总数与 T0 完全一致，但相对上一条真实记录的变化量无法表示为 R1 与 R2 的整数反应进度组合 (Δξ1, Δξ2) ∈ Z^2（违反离散化学计量格约束）；\n"
        "3. \"DIRECTION\"：满足原子守恒且存在唯一整数反应进度 (Δξ1, Δξ2) ∈ Z^2，但 Δξ1 < 0（违反 R1 不可逆热力学方向性）。\n"
        "输出 JSON 对象：\n"
        "- fabricated：按时间升序排列的所有伪造行时刻代号字符串数组（如 [\"T2\", \"T5\", \"T7\"]）；\n"
        "- reasons：对象，键为 fabricated 中的每个时刻代号，值为 \"ATOM\"、\"STOICH\" 或 \"DIRECTION\"；\n"
        "- net_extents：二元整数数组 [总Δξ1, 总Δξ2]，表示从真实初态 T0 到真实终态 T9 累计发生的净反应进度。"
    )
    return prompt, expected


# ---------------------------------------------------------------------------
# Public Suite Entrypoint
# ---------------------------------------------------------------------------


def build(seed=42):
    """Build 8 deterministic long-horizon and anti-hallucination challenges."""
    if not isinstance(seed, int) or not (0 <= seed <= 9999999):
        raise ValueError("seed must be an integer in [0, 9999999]")
    from .suite import _case

    specs = [
        ("clearing", "workflow", "八十拍长程跨账户清算、在途撤回与静默周期结息", _clearing, 10240),
        ("rover", "reasoning", "多阶段远期探测车航线、样本衰变与单次气闸规划", _rover, 10240),
        ("vm", "coding", "写时复制帧栈环形字节码机与非通约周期看门狗推演", _vm, 10240),
        ("spec", "language", "三十六轮长程规范演进、更名映射与废止回退核算", _spec, 10240),
        ("dossier", "context", "二十八份多源档案抗幻觉核查、口径断层与拒答校准", _dossier, 10240),
        ("bounds", "data", "部分可辨识列联表的紧致区间界与参数消去点识别", _bounds, 8192),
        ("claims", "math", "过约束传感器方程排障、极大相容解集与欠定目标甄别", _claims, 8192),
        ("reactor", "science", "封闭催化反应台账甄伪、离散计量格与不可逆方向审计", _reactor, 8192),
    ]
    out = []
    for name, category, title, fn, budget in specs:
        rng = random.Random(f"horizon/v1/{seed}/{name}")
        prompt, expected = fn(rng)
        out.append(_case(f"horizon_{name}", category, title, prompt, expected, budget))
    return out
