"""Fictional operational records. Every answer is computed locally, with no external tools."""

from heapq import heappop, heappush
from itertools import product
import random


def _text(rows):
    return "\n".join(" ".join(map(str, row)) for row in rows)


def _deployment(r):
    # A positive-cost planner over sets of facts. Invalidated facts can be restored.
    tools = [
        ("建包", "d", "p", "", 3),
        ("离线核验", "p", "v", "", 3),
        ("预热", "p", "w", "", 2),
        ("联测", "pw", "tv", "", 4),
        ("冻结", "v", "f", "w", 2),
        ("增量快照", "fv", "b", "", 1),
        ("在线快照", "t", "b", "", 3),
        ("联审", "tv", "a", "", 3),
        ("常规验收", "bv", "a", "", 2),
        ("快速冻结", "ta", "f", "b", 4),
        ("蓝绿切换", "bwfa", "l", "", 2),
        ("滚动切换", "tbfa", "l", "", 4),
        ("回读", "lv", "r", "", 2),
        ("恢复写入", "fr", "s", "f", 1),
        ("联合验收", "lbwt", "rs", "f", 3),
        ("外包核验", "p", "tvb", "w", 7),
    ]
    r.shuffle(tools)
    rows = [
        (name, act, req, add, drop or "-", cost + r.randrange(4))
        for name, (act, req, add, drop, cost) in zip("ABCDEFGHIJKLMNOP", tools)
    ]
    frontier = [(0, 0, "", "d")]
    seen = set()
    while frontier:
        cost, steps, plan, state = heappop(frontier)
        if state in seen:
            continue
        seen.add(state)
        if set("lrs") <= set(state):
            break
        for name, _, req, add, drop, price in rows:
            if set(req) <= set(state):
                target = "".join(sorted((set(state) - set(drop)) | set(add)))
                heappush(frontier, (cost + price, steps + 1, plan + name, target))
    return (
        "上线演练。初始只有事实 d，每个小写字母表示一项独立事实。每次只能调用一个工具，可重复调用。"
        "调用前必须已具备前提列中的全部事实。调用时先移除删除列中的事实，再加入新增列中的事实，其余保持，"
        "删除不存在的事实没有影响。- 表示空集。名称仅作备注。\n"
        "代号 名称 前提 新增 删除 费用\n"
        + _text(rows)
        + "\n目标是同时具备 l、r、s，其他事实不限。依次最小化总费用、调用次数、代号串的字典序（A 到 P）。"
        "返回对象，plan 是按调用顺序拼接的大写代号串，cost 是整数总费用。",
        {"plan": plan, "cost": cost},
    )


def _holds(r):
    stock = r.randint(14, 18)
    # Reuse a request id after expiry, and retry a rejected reservation.
    w = r.randint(6, 9)
    seq = [
        (0, "A", "hold", "u", 6, 4),
        (0, "B", "hold", "v", 5, 6),
        (1, "C", "hold", "w", w, 5),
        (2, "D", "take", "v", 2, 0),
        (3, "E", "hold", "x", 4, 5),
        (4, "A", "hold", "u", 6, 4),
        (4, "F", "take", "u", 1, 0),
        (4, "C", "hold", "w", w, 5),
        (5, "G", "hold", "u", 5, 4),
        (5, "H", "take", "v", 4, 0),
        (6, "I", "hold", "y", r.randint(4, 7), 4),
        (6, "J", "drop", "v", 0, 0),
        (7, "K", "take", "x", 2, 0),
        (7, "L", "take", "u", 3, 0),
        (8, "D", "take", "v", 2, 0),
        (8, "M", "hold", "x", 4, 4),
        (9, "N", "drop", "y", 0, 0),
        (9, "O", "hold", "z", r.randint(4, 8), 3),
        (9, "P", "take", "z", 2, 0),
        (10, "Q", "take", "x", 4, 0),
        (10, "R", "hold", "z", 1, 3),
        (10, "S", "hold", "w", 3, 2),
    ]
    sold, live, cache, codes = 0, {}, {}, ""
    for tick, key, op, lot, qty, duration in seq:
        live = {k: v for k, v in live.items() if v[1] > tick}
        if key not in cache:
            ok = False
            if op == "hold":
                if lot not in live and qty + sold + sum(x for x, _ in live.values()) <= stock:
                    live[lot] = (qty, tick + duration)
                    ok = True
            elif op == "take":
                if lot in live and live[lot][0] >= qty:
                    left, end = live.pop(lot)
                    if left > qty:
                        live[lot] = (left - qty, end)
                    sold += qty
                    ok = True
            elif lot in live:
                del live[lot]
                ok = True
            cache[key] = "Y" if ok else "N"
        codes += cache[key]
    held = {k: v[0] for k, v in live.items()}
    return (
        f"仓库初始共有 {stock} 件，未售出也无预留。按表中顺序逐行执行，先释放到期时间小于或等于当前时刻的预留，"
        "再查请求号。重复请求号直接重放首次结果（失败也缓存），不再执行。预留名不是请求号。\n"
        "hold 仅在预留名目前未占用且可用量足够时预留指定数量，到期时间为当前时刻加时长。"
        "take 仅在该预留现有量足够时从中售出指定数量，剩余部分到期时间不变，余量为零立刻删除预留。"
        "drop 仅在该预留存在时释放其全部余量并删除。失败不修改库存。\n"
        "时刻 请求号 动作 预留名 数量 时长\n"
        + _text(seq)
        + "\n返回对象，codes 为每行应答按顺序拼成的字符串（成功 Y、失败 N），sold 为累计售出件数，"
        "held 为最后一行处理后仍存在的预留名到剩余数量的对象，free 为此时未售也未预留件数。",
        dict(codes=codes, sold=sold, held=held, free=stock - sold - sum(held.values())),
    )


def _lines(r):
    breaks = {"L": (r.randint(5, 9), 12), "R": (r.randint(10, 14), 17)}
    jobs = [
        (j, r.randrange(0, 7), r.choice("XY"), r.randint(1, 3), r.randint(2, 7), r.randint(2, 7))
        for j in "ABCDEFGH"
    ]
    jobs[0] = ("A", 0, *jobs[0][2:])
    waiting = jobs.copy()
    state = {"L": (0, "X"), "R": (0, "Y")}
    trace = []
    while waiting:
        choices = []
        for job in waiting:
            name, release, family, priority, left, right = job
            for machine, (free, current) in state.items():
                span = int(current != family) * 2 + (left if machine == "L" else right)
                start = max(free, release)
                a, b = breaks[machine]
                if start < b and start + span > a:
                    start = b
                choices.append((start, priority, start + span, name, machine, job))
        start, _, finish, name, machine, job = min(choices)
        trace.append([name, machine, start, finish])
        state[machine] = (finish, job[2])
        waiting.remove(job)
    return (
        "两台机器 L、R 在时刻 0 空闲，初始型号分别为 X、Y。按下述贪心规则排满工单。"
        f"L 的维护区间为 [{breaks['L'][0]}, 12)，R 为 [{breaks['R'][0]}, 17)，区间均左闭右开。"
        "维护不改变型号。与本机上一次型号不同时，需额外 2 分钟换型。"
        "换型与加工连成一个不可中断的区间，不能与维护重叠。\n"
        "每轮对所有未派工单和机器的配对求最早可行起点（含换型，不早于到达和本机队尾）。"
        "按起点、优先级数字、完成时刻、工单字母、机器字母依次从小到大选一个配对，"
        "只把该工单追加到对应机器队尾，更新本机型号和队尾，再重新计算。\n"
        "工单 到达 型号 优先级 L加工分钟 R加工分钟\n"
        + _text(jobs)
        + "\n按派单先后返回数组，每项为 [工单字母,机器字母,起点,完成时刻]，字母均用字符串，时间用整数。",
        trace,
    )


def _shipping(r):
    caps = [r.randint(8, 12), r.randint(9, 13)]
    jobs = [
        (name, r.randint(2, 5), r.randint(6, 14), r.randint(1, 5), r.randint(1, 5)) for name in "ABCDEFG"
    ]
    best = None
    for codes in product("012", repeat=len(jobs)):
        if codes[1] != codes[3] or (codes[4] != "0" and codes[4] == codes[6]):
            continue
        loads = [sum(row[1] for row, c in zip(jobs, codes) if c == vehicle) for vehicle in "12"]
        if any(a > b for a, b in zip(loads, caps)):
            continue
        cost = sum(row[2 + int(c)] for row, c in zip(jobs, codes)) + sum(
            fee for fee, load in zip((3, 5), loads) if load
        )
        key = (cost, codes.count("0"), "".join(codes), loads)
        if best is None or key < best:
            best = key
    cost, _, plan, loads = best
    return (
        f"七单整单发运。车辆 1、2 分别能载 {caps[0]}、{caps[1]} 千克，出车分别另收 3、5 元，"
        "空车不收费。每单可选 0（延期付罚金）、1 或 2（支付对应运费）。"
        "B 和 D 必须选同一数字，E 和 G 不得同车但可一起延期。\n"
        "订单 重量 罚金 车1运费 车2运费\n"
        + _text(jobs)
        + "\n总成本是罚金、运费和出车费之和。先最小化总成本，再最小化延期订单数，最后取 A 到 G "
        "的选择串字典序最小者（0 < 1 < 2）。返回对象，plan 为七位选择字符串，cost 为整数总成本，"
        "loads 为按车号排列的两车实际载重整数数组。",
        dict(plan=plan, cost=cost, loads=loads),
    )


def _tariffs(r):
    # Publication date, business date and rescission date are independent axes.
    docs, withdrawn, orders = [], [], []
    ids = iter(r.sample(range(1000, 9999), 900))

    def record(site, product_id, start, end, published):
        ref = f"D{next(ids)}"
        docs.append((ref, site, product_id, start, end, published, r.randint(11, 79)))
        return ref

    for prod in "ABCDEF":
        record("*", prod, 1, 31, 1)
        for _ in range(4):
            record("*", prod, r.randint(2, 15), r.randint(18, 31), r.randint(3, 20))
        for i in range(1, 9):
            for _ in range(4):
                ref = record(f"S{i}", prod, r.randint(3, 16), r.randint(17, 30), r.randint(6, 23))
                if r.randrange(3) == 0:
                    withdrawn.append((ref, r.randint(15, 26)))
    for i in range(6):
        orders.append(
            (f"O{i + 1}", f"S{r.randint(1, 8)}", r.choice("ABCDEF"), r.randint(12, 25), r.randint(2, 9))
        )
    r.shuffle(docs)
    r.shuffle(withdrawn)
    revoked = {code for code, day in withdrawn if day <= 20}
    expected = []
    for oid, site, prod, day, qty in orders:
        valid = [
            doc
            for doc in docs
            if doc[1] in ("*", site)
            and doc[2] == prod
            and doc[3] <= day < doc[4]
            and doc[5] <= 20
            and doc[0] not in revoked
        ]
        win = max(valid, key=lambda doc: (doc[1] == site, doc[5], doc[3], doc[0]))
        expected.append([oid, win[0], win[6] * qty])
    return (
        "按第 20 日结束时已知的价目表给六笔订单报价。即使履约在第 20 日之后也只看该快照。"
        "忽略第 20 日后发布、或截至第 20 日已被撤销的文档。履约日必须满足起日 ≤ 履约日 < 止日。"
        "站点必须完全匹配或为 *，商品必须相同。\n"
        "表一 文档 站点 商品 起日 止日 发布日 整数单价\n"
        + _text(docs)
        + "\n表二 撤销文档 撤销日\n"
        + _text(withdrawn)
        + "\n表三 订单 站点 商品 履约日 数量\n"
        + _text(orders)
        + "\n多个文档匹配时，依次优先选择本站专属、发布日更晚、起日更晚、文档编号更大的文档。"
        "按表三顺序返回六项数组，每项为 [订单号字符串,胜出文档号字符串,该单总价整数]。",
        expected,
    )


def _recall(r):
    raw = [f"R{i}" for i in r.sample(range(100, 1000), 42)]
    mid = [f"M{i}" for i in r.sample(range(100, 1000), 60)]
    parents = {m: r.sample(raw, 3) for m in mid}
    paths = {f"P{i}": r.sample(mid, 2) for i in r.sample(range(100, 1000), 65)}
    reports = [
        (lot, day, authority, r.choice("GGGB"))
        for lot in raw
        for authority, day in zip("LHH", [17, r.randint(9, 14), r.randint(15, 24)])
    ]
    r.shuffle(reports)
    bad = {
        lot
        for lot in raw
        if max((auth == "H", d, state) for name, d, auth, state in reports if name == lot and d <= 18)[2]
        == "B"
    }
    hits = {
        pack: sorted([m, lot] for m in mids for lot in parents[m] if lot in bad)
        for pack, mids in paths.items()
    }
    sample = r.sample(list(paths), 7)
    # Aim to include both an unaffected shipment and a multiple-witness tie.
    for idx, pred in ((0, lambda p: not hits[p]), (1, lambda p: len(hits[p]) >= 2)):
        candidates = [p for p in paths if p not in sample and pred(p)]
        if candidates:
            sample[idx] = r.choice(candidates)
    r.shuffle(sample)
    return (
        "第 18 日结束时，审核成品 P 的批次。成品使用两个中间批 M，每个中间批使用三个原料批 R。"
        "任一关联原料批判为 B，成品就必须隔离。\n"
        "附录一 中间批 原料批1 原料批2 原料批3\n"
        + _text((m, *ls) for m, ls in parents.items())
        + "\n附录二 原料批 检验日 检验站 结论\n"
        + _text(reports)
        + "\n只考虑第 18 日及以前的检验。H 站结论总是压过 L 站，同站取最新日期，不做多数投票。"
        "G 合格，B 不合格。\n附录三 成品 中间批1 中间批2\n"
        + _text((p, *ms) for p, ms in paths.items())
        + "\n待查成品 "
        + " ".join(sample)
        + "\n只返回需隔离的待查成品，按成品编号升序，组成数组。每项为 [成品号,中间批号,不合格原料批号]。"
        "有多条证据时先取中间批号最小者，再取原料批号最小者。所有编号均为带前缀字符串。",
        [[pack, *hits[pack][0]] for pack in sorted(sample) if hits[pack]],
    )


def _reconcile(r):
    orders = [
        (f"O{n}", f"C{c}", r.randint(10, 99), r.randint(3, 18), r.randint(0, 10))
        for n, c in zip(r.sample(range(1000, 9000), 56), r.sample(range(1000, 9000), 56))
    ]
    events, mapping = [], []
    refs = iter(r.sample(range(10000, 99999), 450))
    for _, client, _, _, _ in orders:
        for _ in range(r.randint(2, 4)):
            key = f"J{next(refs)}"
            mapping.append((key, client))
            for version, seen in enumerate([r.randint(1, 10), r.randint(11, 19), r.randint(20, 30)], 1):
                events.append(
                    (
                        key,
                        version,
                        seen,
                        r.choice(("pay", "pay", "pay", "return", "void")),
                        r.randint(8, 350),
                    )
                )
    for table in (orders, events, mapping):
        r.shuffle(table)
    wanted = r.sample(orders, 4)
    expected = []
    for oid, client, price, count, discount in wanted:
        keys = {key for key, c in mapping if c == client}
        active = [max(e for e in events if e[0] == k and e[2] <= 22) for k in keys]
        paid = sum({"pay": 1, "return": -1, "void": 0}[act] * amt for _, _, _, act, amt in active)
        expected.append([oid, paid, price * count - discount - paid])
    return (
        "重建第 22 日结束时的账目。所有金额单位为分。每个订单拥有一个专属归集码 C，"
        "每个归集码关联多笔流水 J。以下三份文件均未排序。\n"
        "账单 订单 归集码 单价 数量 整单减免\n"
        + _text(orders)
        + "\n流水 流水号 版本 到达日 动作 金额\n"
        + _text(events)
        + "\n索引 流水号 归集码\n"
        + _text(mapping)
        + "\n各流水独立忽略到达日晚于 22 的记录，只保留剩余行中版本最大的完整快照，不叠加旧版本。"
        "pay 计为正，return 计为负，void 整笔计零。应收余额 = 单价 × 数量 − 整单减免 − 净到账，允许负数。\n"
        "按指定订单顺序返回数组，每项为 [订单号字符串,净到账整数,应收余额整数]。\n"
        "指定订单 " + " ".join(x[0] for x in wanted),
        expected,
    )


def _transit(r):
    # Transfer windows overlap, so minimizing departure time alone fails.
    edges, updates, tariffs = [], [], {}
    ids = iter(r.sample(range(10000, 99999), 900))
    for level in range(4):
        for source, dest in product(range(6), repeat=2):
            for _ in range(3):
                start = 80 * level + r.randint(2, 55)
                end = start + r.randint(22, 65)
                key = f"T{next(ids)}"
                edges.append(
                    (
                        key,
                        f"{'ABCD'[level]}{source}",
                        f"{'BCDE'[level]}{dest}",
                        start,
                        end,
                        r.randint(8, 48),
                    )
                )
                if r.random() < 0.4:
                    updates.append((key, r.choice((-1, 0, 5, 10, 18)), r.randint(1, 10)))
    r.shuffle(edges)
    r.shuffle(updates)
    for prefix in "BCD":
        for num in range(6):
            tariffs[f"{prefix}{num}"] = (r.randint(6, 18), r.randint(2, 9))
    src, dst = f"A{r.randrange(6)}", f"E{r.randrange(6)}"
    edits = {key: delay for key, delay, date in updates if date <= 7}
    best = None
    # Each partial path records the last arrival, not just the cheapest fare per station.
    layer = {src: [(0, 0, [])]}
    for prefix in "ABCD":
        next_layer = {}
        for key, u, v, start, end, price in edges:
            delay = edits.get(key, 0)
            if not u.startswith(prefix) or delay == -1:
                continue
            wait, fee = tariffs.get(u, (0, 0))
            for cost, arrival, path in layer.get(u, []):
                if arrival + wait <= start + delay:
                    next_layer.setdefault(v, []).append((cost + fee + price, end + delay, path + [key]))
        layer = next_layer
    if layer.get(dst):
        best = min(layer[dst])
    return (
        f"为货物选择一条最便宜的四段联运路线。货物第 0 分钟就在 {src}，目标是 {dst}，"
        "按 A→B→C→D→E 的层级顺序，每层只乘一班车，必须同站衔接，允许等待。\n"
        "时刻表 车次 起站 终站 发车分钟 到达分钟 票价\n"
        + _text(edges)
        + "\n通告 车次 延误分钟 发布日\n"
        + _text(updates)
        + "\n换乘表 站点 最少换乘分钟 换乘费\n"
        + _text((s, *v) for s, v in tariffs.items())
        + "\n只采用发布日 ≤ 7 的通告。延误 -1 表示取消该车次，其他延误同时加到发车和到达时刻。"
        "后车实际发车不得早于前车实际到达加换乘分钟。只在 B、C、D 各收一次对应换乘费。"
        f"从 {src} 到 {dst}，依次最小化票价加换乘费的总成本、实际抵达分钟、四个车次号按顺序组成的数组字典序。"
        "返回对象，cost 为整数总成本，arrival 为实际抵达分钟，legs 为四个带前缀车次号字符串的有序数组。"
        "若不可达，返回空对象。",
        dict(cost=best[0], arrival=best[1], legs=best[2]) if best else {},
    )


def build(seed):
    from .suite import _case

    definitions = [
        ("deploy", "workflow", "工具编排 · 失效依赖与最低成本", _deployment, 8192),
        ("holds", "workflow", "仓库预留 · 到期与应答重放", _holds, 6144),
        ("schedule", "workflow", "双线派工 · 换型与维护窗口", _lines, 8192),
        ("freight", "workflow", "整单配送 · 联单与互斥约束", _shipping, 8192),
        ("price", "context", "价目快照 · 撤销与多级优先序", _tariffs, 8192),
        ("recall", "context", "批次追溯 · 冲突检验与最小证据", _recall, 8192),
        ("ledger", "context", "跨表对账 · 版本生效与冲销", _reconcile, 10240),
        ("transit", "context", "四段联运 · 延误与中转成本", _transit, 12288),
    ]
    cases = []
    for name, category, title, generator, budget in definitions:
        prompt, expected = generator(random.Random(f"operations-v1/{seed}/{name}"))
        cases.append(_case("ops_" + name, category, title, prompt, expected, budget))
    return cases
