"""Independent verification tests for cc.horizon, reading only public user prompts.

Each test parses case["messages"][0]["content"] and computes answers via an independent method:
- horizon_clearing: Discrete-event priority queue (heapq) over (tick, phase) events
- horizon_rover: Time-expanded step-layered dynamic programming over steps 0..18
- horizon_vm: Pure functional immutable state-transition trace reducer
- horizon_spec: Regex natural-language governance turn parser & historical snapshot lookup
- horizon_dossier: Authoritative fact KB + dual-point algebraic identifiability & minimal-witness check
- horizon_bounds: Closed-form analytical Fréchet-Hoeffding bounds (loop-free algebra)
- horizon_claims: Exact rational RREF (Row-Reduced Echelon Form) + nullspace parameterization
- horizon_reactor: Rational stoichiometry solver + DAG dynamic programming from T0 to T9
"""

from fractions import Fraction
from heapq import heappop, heappush
from itertools import product
import json
import re
import unittest

from cc import challenge, horizon, suite


def _ratio(x):
    f = Fraction(x)
    return [f.numerator, f.denominator]


def _parse_linear_expr(expr_str):
    """Parse printed linear expression like '-x1 + 2*x3 - x5' into a 5-tuple of ints."""
    coeffs = [0, 0, 0, 0, 0]
    cleaned = expr_str.replace(" ", "")
    for m in re.finditer(r"([+-]?)(\d+\*)?x([1-5])", cleaned):
        sign_s, mult_s, idx_s = m.groups()
        sign = -1 if sign_s == "-" else 1
        mag = int(mult_s[:-1]) if mult_s else 1
        coeffs[int(idx_s) - 1] += sign * mag
    return tuple(coeffs)


class HorizonSuiteTests(unittest.TestCase):
    SEEDS = (0, 1, 2, 3, 42, 913, 9999999)

    @classmethod
    def setUpClass(cls):
        cls.banks = {s: horizon.build(s) for s in cls.SEEDS}

    def cases_of(self, short_name):
        cid = f"horizon_{short_name}"
        for s, bank in self.banks.items():
            case = next(c for c in bank if c["id"] == cid)
            yield s, case["messages"][0]["content"], case["expected"], case

    def test_reproducibility_schema_and_bounds(self):
        self.assertEqual(self.banks[42], horizon.build(42))
        self.assertEqual(self.banks[0], horizon.build(0))
        self.assertEqual(self.banks[9999999], horizon.build(9999999))
        for bad_seed in (-1, 10000000, "42"):
            with self.assertRaises((ValueError, TypeError)):
                horizon.build(bad_seed)

        ref_ids = [c["id"] for c in self.banks[0]]
        ref_cats = [c["category"] for c in self.banks[0]]
        self.assertEqual(len(ref_ids), 8)
        self.assertEqual(len(set(ref_ids)), 8)
        self.assertTrue(all(cid.startswith("horizon_") for cid in ref_ids))
        self.assertTrue(set(ref_cats) <= set(challenge.CATEGORIES))

        for s, bank in self.banks.items():
            self.assertEqual([c["id"] for c in bank], ref_ids)
            self.assertEqual([c["category"] for c in bank], ref_cats)
            self.assertEqual(json.loads(json.dumps(bank)), bank)
            for c in bank:
                txt = c["messages"][0]["content"]
                self.assertEqual(len(c["messages"]), 1)
                self.assertEqual(c["input_chars"], len(txt))
                self.assertIn(c["max_tokens"], (8192, 10240, 12288))
                self.assertTrue(suite.grade(c, suite.answer(c))["pass"], msg=f"seed={s} {c['id']}")

        for idx, cid in enumerate(ref_ids):
            distinct = {self.banks[s][idx]["messages"][0]["content"] for s in (0, 1, 2, 3)}
            self.assertGreaterEqual(len(distinct), 3, msg=f"{cid} lacked variation")

    def test_anti_misgrading_and_hallucination_penalties(self):
        bank = self.banks[42]
        for c in bank:
            ans = suite.answer(c)
            self.assertFalse(suite.grade(c, "")["pass"])
            self.assertFalse(suite.grade(c, f"```json\n{ans}\n```")["pass"])
            if isinstance(c["expected"], dict):
                k0 = next(iter(c["expected"]))
                dup = "{" + f'"{k0}": {json.dumps(c["expected"][k0])}, ' + ans[1:]
                self.assertFalse(suite.grade(c, dup)["pass"])

        # Verify lazy all-INSUFFICIENT abstention and hallucinated VERIFIED value both fail dossier grading
        dossier_case = next(c for c in bank if c["id"] == "horizon_dossier")
        lazy_abstain = [
            {"id": f"Q{i:02d}", "verdict": "INSUFFICIENT", "value": None, "evidence": []}
            for i in range(1, 13)
        ]
        self.assertFalse(suite.grade(dossier_case, json.dumps(lazy_abstain))["pass"])

        hallucinated = [dict(row) for row in dossier_case["expected"]]
        ins_row = next(r for r in hallucinated if r["verdict"] == "INSUFFICIENT")
        ins_row["verdict"] = "VERIFIED"
        ins_row["value"] = 123
        ins_row["evidence"] = ["DOC-101"]
        self.assertFalse(suite.grade(dossier_case, json.dumps(hallucinated))["pass"])

        # Verify point-hallucination on horizon_bounds fails grading
        bounds_case = next(c for c in bank if c["id"] == "horizon_bounds")
        bad_bounds = {k: dict(v) for k, v in bounds_case["expected"].items()}
        bad_bounds["Q1"] = {"min": bad_bounds["Q1"]["min"], "max": bad_bounds["Q1"]["min"], "point": True}
        self.assertFalse(suite.grade(bounds_case, json.dumps(bad_bounds))["pass"])

    def test_clearing_by_discrete_event_priority_queue(self):
        accts = ("A", "B", "C", "D")
        for _, text, expected, case in self.cases_of("clearing"):
            bal = {k: int(v) for k, v in re.findall(r"([ABCD])=(\d+)", text.split("。")[0])}
            fee = int(re.search(r"各扣减固定管理费 (\d+)", text).group(1))
            log_sec = text.split("指令日志（格式：时刻 指令号 类型 参数...）：\n", 1)[1].split(
                "\n输出 JSON 对象：", 1
            )[0]

            # Discrete-event heap: (tick, phase, tie_seq, event_type, payload)
            pq = []
            seq = 0
            for ep in (20, 40, 60, 80):
                seq += 1
                heappush(pq, (ep, 3, seq, "EPOCH", None))
            for line in log_sec.strip().splitlines():
                parts = line.split()
                t = int(parts[0])
                seq += 1
                heappush(pq, (t, 2, seq, "CMD", parts[1:]))

            reserve = {a: 0 for a in accts}
            active_xfers = {}  # eid -> (src, dst, amt)
            rejected = []
            overdraft = 0
            snaps = {}

            while pq and pq[0][0] <= 80:
                t, _, _, etype, payload = heappop(pq)
                if etype == "ARRIVE":
                    eid = payload
                    if eid in active_xfers:
                        _, dst, amt = active_xfers.pop(eid)
                        bal[dst] += amt
                elif etype == "CMD":
                    eid, op = payload[0], payload[1]
                    if op == "XFER":
                        src, dst, amt = payload[2], payload[3], int(payload[4])
                        if bal[src] - reserve[src] >= amt:
                            bal[src] -= amt
                            active_xfers[eid] = (src, dst, amt)
                            seq += 1
                            heappush(pq, (t + 6, 1, seq, "ARRIVE", eid))
                        else:
                            rejected.append(eid)
                    elif op == "RECALL":
                        tid = payload[2]
                        if tid in active_xfers:
                            src, _, amt = active_xfers.pop(tid)
                            bal[src] += amt - 2
                        else:
                            rejected.append(eid)
                    elif op == "TOPUP":
                        bal[payload[2]] += int(payload[3])
                elif etype == "EPOCH":
                    for a in accts:
                        bal[a] -= fee
                    for a in accts:
                        out_sum = sum(amt for src, _, amt in active_xfers.values() if src == a)
                        reserve[a] = out_sum // 2
                        if bal[a] < 0:
                            overdraft += (-bal[a] + 1) // 2
                    snaps[str(t)] = [bal[a] for a in accts]

            recomputed = {
                "checkpoints": snaps,
                "in_flight_80": sum(amt for _, _, amt in active_xfers.values()),
                "overdraft_fees": overdraft,
                "rejected": rejected,
            }
            self.assertEqual(expected, recomputed)
            self.assertIn("键的顺序不限", text)
            reordered = dict(recomputed, checkpoints=dict(reversed(snaps.items())))
            self.assertTrue(suite.grade(case, json.dumps(reordered))["pass"])

    def test_rover_by_step_layered_time_expanded_dp(self):
        s_map = {"A": 0, "B": 1, "C": 2}
        for _, text, expected, _ in self.cases_of("rover"):
            cap = int(re.search(r"电池满电容量为 (\d+)", text).group(1))
            ttl = int(re.search(r"剩余保鲜步数设为 (\d+)", text).group(1))
            edge_rows = re.findall(r"^([A-Z]+) -> ([A-Z]+) 能耗 (\d+) (单次|常开)$", text, re.M)
            self.assertEqual(len(edge_rows), 19)

            singles = sorted((u, v) for u, v, _, kind in edge_rows if kind == "单次")
            s_idx = {e: i for i, e in enumerate(singles)}
            adj = {}
            for u, v, c_str, kind in edge_rows:
                adj.setdefault(u, []).append((v, int(c_str), s_idx.get((u, v), -1)))
            self.assertNotIn("EXIT", adj)
            self.assertIn("EXIT 后无法继续行驶", text)

            # Layered DP: layer maps (node, bat, samples_3tuple, used_mask) -> (min_energy, min_path)
            layer = {("BASE", cap, (-1, -1, -1), 0): (0, ["BASE"])}
            best_goal = None

            for step in range(1, 19):
                nxt_layer = {}
                for (u, bat, st, umask), (en, path) in layer.items():
                    for v, cost, sb in adj.get(u, ()):
                        if bat < cost or (sb >= 0 and ((umask >> sb) & 1)):
                            continue
                        nbat = bat - cost
                        nst = []
                        ok = True
                        for val in st:
                            if 0 <= val < 99:
                                if val - 1 < 0:
                                    ok = False
                                    break
                                nst.append(val - 1)
                            else:
                                nst.append(val)
                        if not ok:
                            continue
                        if v == "STAB":
                            nbat = cap
                            nst = [99 if x >= 0 else -1 for x in nst]
                        elif v in s_map and nst[s_map[v]] == -1:
                            nst[s_map[v]] = ttl
                        nst_t = tuple(nst)
                        numask = umask | (1 << sb if sb >= 0 else 0)
                        npath = path + [v]
                        nen = en + cost
                        key = (v, nbat, nst_t, numask)
                        cand = (nen, npath)
                        if key not in nxt_layer or cand < nxt_layer[key]:
                            nxt_layer[key] = cand
                        if v == "EXIT" and nst_t == (99, 99, 99):
                            goal_cand = (nen, step, npath)
                            if best_goal is None or goal_cand < best_goal:
                                best_goal = goal_cand
                layer = nxt_layer

            self.assertIsNotNone(best_goal)
            self.assertEqual(
                expected,
                {"energy": best_goal[0], "steps": best_goal[1], "path": best_goal[2]},
            )

    def test_vm_by_functional_immutable_trace(self):
        for _, text, expected, _ in self.cases_of("vm"):
            init_mem = tuple(
                map(int, re.search(r"M\[0\.\.5\] = \[([-\d, ]+)\]", text).group(1).split(","))
            )
            init_r = int(re.search(r"循环计数器 R = (\d+)", text).group(1))
            lines = re.findall(r"^(\d+): ([A-Z_]+)(?: (-?\d+))?$", text, re.M)
            prog = {int(i): (op, int(a) if a else None) for i, op, a in lines}

            def step_once(state):
                pc, step, p, acc, r_cnt, mem, frames, halted = state
                op, arg = prog[pc]
                nstep = step + 1
                npc = pc + 1
                np, nacc, nr, nmem, nframes = p, acc, r_cnt, mem, frames
                nhalt = False
                if op == "MOVE":
                    np = (p + arg) % 6
                elif op == "LOAD_ADD":
                    nacc = acc + mem[p] + arg
                elif op == "STORE_MIX":
                    nmem = mem[:p] + (acc - mem[p] + arg,) + mem[p + 1 :]
                elif op == "MARK":
                    nframes = frames + (mem,)
                elif op == "REVERT_EVEN":
                    top, nframes = frames[-1], frames[:-1]
                    nmem = tuple(top[i] if i % 2 == 0 else mem[i] for i in range(6))
                elif op == "MERGE_MAX":
                    top, nframes = frames[-1], frames[:-1]
                    nmem = tuple(max(mem[i], top[i]) for i in range(6))
                elif op == "DEC_JNZ":
                    nr = r_cnt - 1
                    npc = arg if nr > 0 else pc + 1
                elif op == "HALT":
                    nhalt = True

                if nstep % 9 == 0:
                    np = (np + 1) % 6
                    add_v = ((nacc % 5) + 5) % 5
                    nmem = nmem[:np] + (nmem[np] + add_v,) + nmem[np + 1 :]
                return (npc, nstep, np, nacc, nr, nmem, nframes, nhalt)

            cur = (0, 0, 0, 0, init_r, init_mem, (), False)
            acc_history = {}
            while not cur[7]:
                cur = step_once(cur)
                acc_history[cur[1]] = cur[3]

            recomputed = {
                "steps": cur[1],
                "trace_acc": [acc_history[15], acc_history[30], acc_history[45]],
                "final_p": cur[2],
                "final_acc": cur[3],
                "memory": list(cur[5]),
            }
            self.assertEqual(expected, recomputed)

    def test_spec_by_regex_turn_parser_and_snapshot_history(self):
        for _, text, expected, _ in self.cases_of("spec"):
            turn_lines = re.findall(r"^#(\d{2}) (.+)$", text, re.M)
            self.assertEqual(len(turn_lines), 36)

            name_to_id = {}
            channels = {}  # cid -> {"lim": int, "fee": int, "night": bool}
            surcharge = 0
            # Snapshot state BEFORE each turn tno so revoking #tno restores pre_turn[tno] for affected target!
            # Since subsequent relative edits on the same attribute after #tno exist on #34/#35 AFTER revocations #23/#29/#33,
            # verify no relative edits happened between #tno and its revocation, and replay cleanly!
            turn_effects = {}  # tno -> (target_kind, cid_or_none, attr_name, old_value)

            next_cid = 0
            for t_str, body in turn_lines:
                tno = int(t_str)
                if body.startswith(("会议提议：", "草案备忘：", "联席讨论：", "风险提示：", "封版公告：")):
                    continue
                if body.startswith("基线发布："):
                    m = re.fullmatch(
                        r"基线发布：(.+?)单笔上限设为 (\d+)，单价设为 (\d+) 元/件，(允许|禁止)夜间准入。",
                        body,
                    )
                    self.assertIsNotNone(m, body)
                    cname, lim, fee, nt = m.groups()
                    cid = next_cid
                    next_cid += 1
                    name_to_id[cname] = cid
                    channels[cid] = {"lim": int(lim), "fee": int(fee), "night": nt == "允许"}
                elif body.startswith("全局附加则："):
                    surcharge = int(re.search(r"夜间调度费 (\d+) 元", body).group(1))
                elif body.startswith("命名变更令："):
                    old_n, new_n = re.search(r"原“(.+?)”正式更名为“(.+?)”", body).groups()
                    name_to_id[new_n] = name_to_id[old_n]
                elif body.startswith("废止令："):
                    rev_t = int(re.search(r"撤销第 #(\d+) 条决议", body).group(1))
                    kind, cid, attr, old_val = turn_effects[rev_t]
                    if kind == "GLOBAL":
                        surcharge = old_val
                    else:
                        channels[cid][attr] = old_val
                elif body.startswith("生效决议："):
                    m_glob = re.search(r"全局夜间调度费(?:调整|上调)为每单 (\d+) 元", body)
                    if m_glob:
                        turn_effects[tno] = ("GLOBAL", None, "surcharge", surcharge)
                        surcharge = int(m_glob.group(1))
                        continue
                    # Match channel name prefix
                    cname = next(n for n in name_to_id if body.startswith(f"生效决议：{n}"))
                    cid = name_to_id[cname]
                    rest = body[len(f"生效决议：{cname}") :]
                    if "单笔上限" in rest:
                        old_v = channels[cid]["lim"]
                        val = int(re.search(r"(\d+)", rest).group(1))
                        if "现行基础上上调" in rest:
                            channels[cid]["lim"] = old_v + val
                        elif "现行基础上下调" in rest:
                            channels[cid]["lim"] = old_v - val
                        else:
                            channels[cid]["lim"] = val
                        turn_effects[tno] = ("CH", cid, "lim", old_v)
                    elif "单价" in rest:
                        old_v = channels[cid]["fee"]
                        val = int(re.search(r"(\d+)", rest).group(1))
                        if "现行基础上上调" in rest:
                            channels[cid]["fee"] = old_v + val
                        elif "现行基础上下调" in rest:
                            channels[cid]["fee"] = old_v - val
                        else:
                            channels[cid]["fee"] = val
                        turn_effects[tno] = ("CH", cid, "fee", old_v)
                    elif "夜间准入" in rest:
                        old_v = channels[cid]["night"]
                        channels[cid]["night"] = "允许夜间准入" in rest
                        turn_effects[tno] = ("CH", cid, "night", old_v)
                    else:
                        self.fail(f"Unhandled resolution: {body}")

            reqs = re.findall(r"^R\d 通道=(.+?) 件数=(\d+) 时段=(夜间|日间)$", text, re.M)
            self.assertEqual(len(reqs), 8)
            fees = []
            for cname, u_str, period in reqs:
                u = int(u_str)
                is_nt = period == "夜间"
                st = channels[name_to_id[cname]]
                if u > st["lim"] or (is_nt and not st["night"]):
                    fees.append(-1)
                else:
                    fees.append(u * st["fee"] + (surcharge if is_nt else 0))

            self.assertEqual(
                expected,
                {
                    "fees": fees,
                    "accepted": sum(1 for x in fees if x >= 0),
                    "total_revenue": sum(x for x in fees if x >= 0),
                },
            )

    def test_dossier_by_authoritative_kb_and_linear_identifiability(self):
        for _, text, expected, _ in self.cases_of("dossier"):
            raw_docs = re.findall(
                r"^\[(DOC-\d+) \| 状态:(FINAL|DRAFT|SUPERSEDED) \| 环境:(prod|staging)\] (.+)$",
                text,
                re.M,
            )
            self.assertEqual(len(raw_docs), 28)
            # Filter strictly to authoritative FINAL + prod docs!
            auth = [(did, body) for did, st, env, body in raw_docs if st == "FINAL" and env == "prod"]

            terminated = {}  # proj -> [did]
            gross_kb = {}
            loss_kb = {}
            gw_base = {}
            gw_delta = {}
            comp_vals = {}  # (tag, metric) -> list of (did, val)
            node_orders = {}
            m12_doc = m23_doc = None

            for did, body in auth:
                m = re.match(r"立项清退公告：(\S+) 在立项评审阶段即被永久终止", body)
                if m:
                    terminated.setdefault(m.group(1), []).append(did)
                    continue
                m = re.match(r"模块 (\S+) 第三季度毛产出（gross）实测为 (\d+) 单元。", body)
                if m:
                    gross_kb[m.group(1)] = (did, int(m.group(2)))
                    continue
                m = re.match(r"模块 (\S+) 第三季度损耗扣减（loss）核定为 (\d+) 单元。", body)
                if m:
                    loss_kb[m.group(1)] = (did, int(m.group(2)))
                    continue
                m = re.match(r"集群分片 M1 与分片 M2 的合并峰值配额之和（M1 \+ M2）核定为 (\d+)。", body)
                if m:
                    m12_doc = (did, int(m.group(1)))
                    continue
                m = re.match(r"集群分片 M2 与分片 M3 的合并峰值配额之和（M2 \+ M3）核定为 (\d+)。", body)
                if m:
                    m23_doc = (did, int(m.group(1)))
                    continue
                m = re.match(r"网关 (\S+) 年度基线吞吐量现行核定值为 (\d+)。", body)
                if m:
                    gw_base[m.group(1)] = (did, int(m.group(2)))
                    continue
                m = re.match(r"网关 (\S+) 年度扩容增量吞吐核定为 \+(\d+)", body)
                if m:
                    gw_delta[m.group(1)] = (did, int(m.group(2)))
                    continue
                m = re.match(r"组件 (\S+) 的(.+?)(?:审计终值|复核终值)为 (\d+)。", body)
                if m:
                    comp_vals.setdefault((m.group(1), m.group(2)), []).append((did, int(m.group(3))))
                    continue
                m = re.match(r"节点 (\S+) (?:正式集群|灰度旁路)月度归档工单数为 (\d+)。", body)
                if m:
                    node_orders[m.group(1)] = (did, int(m.group(2)))

            qs = re.findall(r"^(Q\d{2})：(.+)$", text, re.M)
            self.assertEqual(len(qs), 12)
            recomputed = []
            for qid, qbody in qs:
                # Check FALSE_PREMISE first
                hit_fp = [p for p in terminated if qbody.startswith(p + " ")]
                if hit_fp:
                    recomputed.append(
                        {
                            "id": qid,
                            "verdict": "FALSE_PREMISE",
                            "value": None,
                            "evidence": sorted(terminated[hit_fp[0]]),
                        }
                    )
                    continue
                m = re.match(r"组件 (\S+) 在 prod 环境的(.+?)是多少？", qbody)
                if m:
                    recs = comp_vals.get((m.group(1), m.group(2)), [])
                    distinct_vals = {v for _, v in recs}
                    if len(distinct_vals) > 1:
                        recomputed.append(
                            {
                                "id": qid,
                                "verdict": "CONFLICT",
                                "value": None,
                                "evidence": sorted(d for d, _ in recs),
                            }
                        )
                    continue
                m = re.match(r"模块 (\S+) 第三季度在 prod 环境的净产出", qbody)
                if m and m.group(1) in gross_kb and m.group(1) in loss_kb:
                    d1, g = gross_kb[m.group(1)]
                    d2, l = loss_kb[m.group(1)]
                    recomputed.append(
                        {"id": qid, "verdict": "VERIFIED", "value": g - l, "evidence": sorted([d1, d2])}
                    )
                    continue
                m = re.match(r"网关 (\S+) 在 prod 环境的年度总吞吐", qbody)
                if m and m.group(1) in gw_base and m.group(1) in gw_delta:
                    d1, b = gw_base[m.group(1)]
                    d2, dl = gw_delta[m.group(1)]
                    recomputed.append(
                        {"id": qid, "verdict": "VERIFIED", "value": b + dl, "evidence": sorted([d1, d2])}
                    )
                    continue
                if "集群分片 M1 与分片 M3" in qbody and m12_doc and m23_doc:
                    # Test linear identifiability across two free M2 assignments (M2=0 vs M2=50)
                    s12, s23 = m12_doc[1], m23_doc[1]
                    evals = set()
                    for free_m2 in (0, 50):
                        m1 = s12 - free_m2
                        m3 = s23 - free_m2
                        evals.add((m1 - m3) if "M1 - M3" in qbody else (m1 + m3))
                    if len(evals) == 1:
                        recomputed.append(
                            {
                                "id": qid,
                                "verdict": "VERIFIED",
                                "value": evals.pop(),
                                "evidence": sorted([m12_doc[0], m23_doc[0]]),
                            }
                        )
                    else:
                        recomputed.append(
                            {"id": qid, "verdict": "INSUFFICIENT", "value": None, "evidence": []}
                        )
                    continue
                m = re.match(r"节点 (Node-K\d+)（", qbody)
                if m and m.group(1) in node_orders:
                    d1, val = node_orders[m.group(1)]
                    recomputed.append({"id": qid, "verdict": "VERIFIED", "value": val, "evidence": [d1]})
                    continue
                recomputed.append({"id": qid, "verdict": "INSUFFICIENT", "value": None, "evidence": []})

            self.assertEqual(expected, recomputed)

    def test_bounds_by_closed_form_frechet_algebra(self):
        for _, text, expected, case in self.cases_of("bounds"):
            N = int(re.search(r"N = (\d+)", text).group(1))
            n00, n01, n10, n11 = map(
                int,
                re.search(
                    r"#\(A=0, B=0\) = (\d+)，#\(A=0, B=1\) = (\d+)，#\(A=1, B=0\) = (\d+)，#\(A=1, B=1\) = (\d+)",
                    text,
                ).groups(),
            )
            b0c1, b1c1 = map(
                int,
                re.search(r"#\(B=0 且 C=1\) = (\d+)，#\(B=1 且 C=1\) = (\d+)", text).groups(),
            )
            f111 = int(re.search(r"#\(A=1, B=1 且 C=1\) >= (\d+)", text).group(1))

            # Closed-form Fréchet bounds on u = n_{101} and v = n_{111} (zero loops!)
            u_lo, u_hi = max(0, b0c1 - n00), min(n10, b0c1)
            v_lo, v_hi = max(f111, b1c1 - n01), min(n11, b1c1)
            self.assertLess(u_lo, u_hi)
            self.assertLess(v_lo, v_hi)

            def pack(lo, hi):
                return {"min": _ratio(lo), "max": _ratio(hi), "point": lo == hi}

            q1 = pack(Fraction(u_lo + v_lo, n10 + n11), Fraction(u_hi + v_hi, n10 + n11))
            base_q2 = n00 + n01 - b0c1 - b1c1
            q2 = pack(
                Fraction(base_q2 + 2 * (u_lo + v_lo), N),
                Fraction(base_q2 + 2 * (u_hi + v_hi), N),
            )
            # Q3 cancels u and v identically: P(C=1) - P(A=0)
            q3_exact = Fraction(b0c1 + b1c1 - n00 - n01, N)
            q3 = pack(q3_exact, q3_exact)
            denom_q4 = n10 + n01 + n11
            q4 = pack(Fraction(u_lo + b1c1, denom_q4), Fraction(u_hi + b1c1, denom_q4))

            self.assertEqual(expected, {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4})
            self.assertIn("键的顺序不限", text)
            reordered = {"Q4": q4, "Q3": q3, "Q2": q2, "Q1": q1}
            self.assertTrue(suite.grade(case, json.dumps(reordered))["pass"])

    def test_claims_by_rational_rref_nullspace(self):
        for _, text, expected, _ in self.cases_of("claims"):
            claims = [
                (cid, _parse_linear_expr(lhs), int(rhs))
                for cid, lhs, rhs in re.findall(r"^(C[1-7])：(.+?) = (-?\d+)$", text, re.M)
            ]
            self.assertEqual(len(claims), 7)
            targets = [
                _parse_linear_expr(expr) for _, expr in re.findall(r"^(T[1-4])：(.+)$", text, re.M)
            ]
            self.assertEqual(len(targets), 4)

            def solve_via_rref(sub_claims):
                mat = [[Fraction(c) for c in cf] + [Fraction(rhs)] for _, cf, rhs in sub_claims]
                rows, cols = len(mat), 5
                piv_cols = []
                r_idx = 0
                for col in range(cols):
                    piv = next((r for r in range(r_idx, rows) if mat[r][col] != 0), None)
                    if piv is None:
                        continue
                    mat[r_idx], mat[piv] = mat[piv], mat[r_idx]
                    sc = mat[r_idx][col]
                    mat[r_idx] = [v / sc for v in mat[r_idx]]
                    for r in range(rows):
                        if r != r_idx and mat[r][col] != 0:
                            fac = mat[r][col]
                            mat[r] = [mat[r][c] - fac * mat[r_idx][c] for c in range(cols + 1)]
                    piv_cols.append(col)
                    r_idx += 1

                # Check zero rows for inconsistency 0 == non-zero
                for r in range(r_idx, rows):
                    if mat[r][cols] != 0:
                        return []

                free_cols = [c for c in range(cols) if c not in piv_cols]
                sols = []
                for free_vals in product(range(9), repeat=len(free_cols)):
                    vec = [None] * cols
                    for fc, fv in zip(free_cols, free_vals):
                        vec[fc] = Fraction(fv)
                    ok = True
                    for pr, pc in enumerate(piv_cols):
                        val = mat[pr][cols] - sum(mat[pr][fc] * vec[fc] for fc in free_cols)
                        if val.denominator != 1 or not (0 <= val.numerator <= 8):
                            ok = False
                            break
                        vec[pc] = val
                    if ok:
                        sols.append(tuple(v.numerator for v in vec))
                return sols

            self.assertEqual(solve_via_rref(claims), [])
            valid_drops = []
            for i in range(7):
                sols = solve_via_rref(claims[:i] + claims[i + 1 :])
                if sols:
                    valid_drops.append((claims[i][0], sols))
            self.assertEqual(len(valid_drops), 1)
            culprit, sols = valid_drops[0]

            t_out = []
            for t_cf in targets:
                vals = {sum(c * x for c, x in zip(t_cf, s)) for s in sols}
                t_out.append(vals.pop() if len(vals) == 1 else "UNDETERMINED")

            self.assertEqual(
                expected,
                {"culprit": culprit, "solutions": len(sols), "targets": t_out},
            )

    def test_reactor_by_rational_cramer_and_dag_longest_chain(self):
        for _, text, expected, _ in self.cases_of("reactor"):
            atoms = [
                tuple(map(int, m))
                for m in re.findall(r"含 (\d+) 个 α 原子、(\d+) 个 β 原子", text)
            ]
            self.assertEqual(len(atoms), 4)
            rows = [
                tuple(map(int, m))
                for m in re.findall(r"^T\d (\d+) (\d+) (\d+) (\d+)$", text, re.M)
            ]
            self.assertEqual(len(rows), 10)

            def atom_pair(state):
                return (
                    sum(state[i] * atoms[i][0] for i in range(4)),
                    sum(state[i] * atoms[i][1] for i in range(4)),
                )

            a0 = atom_pair(rows[0])

            def check_edge(u_state, v_state):
                if atom_pair(v_state) != a0:
                    return "ATOM", None
                dw, dx, dy, dz = (v_state[i] - u_state[i] for i in range(4))
                # Solve over Q using columns Y and Z:
                #   4 * xi2 = dy  => xi2 = dy / 4
                #   xi1 - xi2 = dz => xi1 = dz + dy / 4
                xi2 = Fraction(dy, 4)
                xi1 = Fraction(dz, 1) + xi2
                if Fraction(dw) != -(xi1 + xi2) or Fraction(dx) != -(xi1 + xi2):
                    return "STOICH", None
                if xi1.denominator != 1 or xi2.denominator != 1:
                    return "STOICH", None
                if xi1 < 0:
                    return "DIRECTION", None
                return "OK", (xi1.numerator, xi2.numerator)

            # Find all valid true chains from 0 to 9 dropping <= 3 interior nodes via DAG search
            valid_chains = []

            def dfs(cur, chain):
                if cur == 9:
                    if 10 - len(chain) <= 3:
                        valid_chains.append(chain)
                    return
                if 10 - (len(chain) + (9 - cur)) > 3:
                    return
                for nxt in range(cur + 1, 10):
                    if (nxt - cur - 1) + (cur + 1 - len(chain)) <= 3:
                        if check_edge(rows[cur], rows[nxt])[0] == "OK":
                            dfs(nxt, chain + (nxt,))

            dfs(0, (0,))
            self.assertEqual(len(valid_chains), 1)
            true_set = set(valid_chains[0])
            if any(i not in true_set and i + 1 not in true_set for i in range(1, 8)):
                self.assertIn("伪造行可以相邻", text)

            fab = [f"T{i}" for i in range(1, 9) if i not in true_set]
            reasons = {}
            last_true = 0
            for i in range(1, 9):
                if i in true_set:
                    last_true = i
                else:
                    reasons[f"T{i}"] = check_edge(rows[last_true], rows[i])[0]

            _, net = check_edge(rows[0], rows[9])
            self.assertEqual(
                expected,
                {"fabricated": fab, "reasons": reasons, "net_extents": [net[0], net[1]]},
            )


if __name__ == "__main__":
    unittest.main()
