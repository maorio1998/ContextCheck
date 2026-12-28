"""Deterministic single-request probes. No model judges, network or executed output.

Results are binary per case. Whitespace around the complete answer is ignored.
For JSON, object order is immaterial, array order and scalar types are significant.
The synthetic data and reference answers depend only on version, seed and case.
"""

import json
import random
from itertools import permutations

VERSION = "1.0.0"
CATEGORIES = {
    "short": "短指令",
    "reasoning": "逻辑推理",
    "structured": "结构化输出",
    "context": "长文检索",
    "workflow": "多步任务",
    "math": "数学计算",
}


def _rng(seed, name):
    return random.Random(f"{VERSION}/{seed}/{name}")


def _case(name, category, title, prompt, expected, budget=1024):
    if isinstance(expected, str):
        kind = "text"
    elif type(expected) is int:
        kind = "integer"
        prompt += "\n只输出一个十进制整数，不加前导零、单位或解释。"
    else:
        kind = "json"
        prompt += "\n只输出标准 JSON，不加代码围栏、额外字段、重复键或解释。整数不用小数或指数形式。"
    return {
        "id": name,
        "category": category,
        "title": title,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": budget,
        "expected": expected,
        "kind": kind,
        "input_chars": len(prompt),
    }


def _monitor(seed):
    r = _rng(seed, "status")
    tags = [f"RX-{n}" for n in r.sample(range(1000, 10000), 5)]
    statuses = ["待审", "生效", "过期", "撤销", "待审"]
    r.shuffle(statuses)
    items = "，".join(f"{tag}（{s}）" for tag, s in zip(tags, statuses))
    yield _case(
        "status",
        "short",
        "按状态提取编号",
        f"只返回状态为“生效”的唯一编号，保留大小写和连字符。\n{items}",
        tags[statuses.index("生效")],
    )

    r = _rng(seed, "invoice")
    qty, price, back, fee = r.randint(15, 48), r.randint(37, 99), r.randint(2, 8), r.randint(4, 29)
    yield _case(
        "invoice",
        "math",
        "退款后实收",
        f"一笔订单卖出 {qty} 件，每件 {price} 元，另收一次运费 {fee} 元。"
        f"后来退了 {back} 件，按原单价退款，运费不退。这笔订单最终实收几元？",
        (qty - back) * price + fee,
    )

    r = _rng(seed, "ticket")
    city = r.choice(["杭州", "南京", "西安", "成都", "苏州", "大连"])
    count, urgent = r.randint(2, 23), r.choice([True, False])
    yield _case(
        "ticket",
        "structured",
        "工单字段与类型",
        f"工单通知：{city}站有 {count} 个包裹待取，{'需要' if urgent else '无需'}加急。"
        "返回一个 JSON 对象，city 是城市名（不带“站”），count 是整数数量，urgent 是是否加急的布尔值。",
        {"city": city, "count": count, "urgent": urgent},
    )

    r = _rng(seed, "order")
    a, b, c, d = r.sample("ABCD", 4)
    clues = [f"{b} 紧挨着排在 {c} 之前", f"{a} 在 {b} 之前", f"{d} 在 {c} 之后"]
    r.shuffle(clues)
    yield _case(
        "order",
        "reasoning",
        "四项先后约束",
        "A、B、C、D 各执行一次，互不并行。"
        + "。".join(clues)
        + "。按执行顺序只输出四个大写字母，不加分隔符。",
        a + b + c + d,
    )


def _lookup(seed):
    r = _rng(seed, "lookup")
    # Each station and day appears repeatedly. Only the composite key is unique.
    rows = [(station, day) for station in r.sample(range(100, 1000), 12) for day in range(1, 9)]
    r.shuffle(rows)
    receipts = r.sample(range(100000, 1000000), len(rows))
    pos = r.randrange(10, 77)
    station, day = rows[pos]
    table = "".join(f"S{s} 06-{d:02} receipt=R{n}\n" for (s, d), n in zip(rows, receipts))
    return _case(
        "lookup",
        "context",
        "站点与日期联合检索",
        f"登记表每行是站点、日期、收据编号。\n{table}"
        f"只输出 S{station} 在 06-{day:02} 这一天的收据编号，保留 R 前缀。",
        f"R{receipts[pos]}",
    )


def _chain(seed, name, rows, family):
    """One cycle. Each node has exactly one predecessor, successor and unique seal."""
    r = _rng(seed, family)
    # Draw unique values in order, so increasing rows preserves the queried path.
    seen, values = set(), []
    while len(values) < rows * 2:
        n = r.randrange(100000, 1000000)
        if n not in seen:
            values.append(n)
            seen.add(n)
    keys, seals = values[::2], values[1::2]
    order = list(range(3, rows))
    r.shuffle(order)
    for i, fraction in enumerate((0.07, 0.52, 0.93)):
        order.insert(int(rows * fraction), i)
    table = "".join(f"K{keys[i]} -> K{keys[(i + 1) % rows]} seal=R{seals[i]}\n" for i in order)
    prompt = (
        "每行格式为“当前节点 -> 下一节点 seal=本行封签”。\n"
        + table
        + f"从 K{keys[0]} 开始，每步找到当前节点所在行，记下本行封签，再跳到下一节点。"
        "共执行三步，按访问顺序返回三个封签组成的 JSON 字符串数组，保留 R 前缀。"
    )
    return _case(
        name, "context", f"三跳封签检索 · {rows:,} 行", prompt, [f"R{n}" for n in seals[:3]], 2048
    )


def _quick(seed):
    r = _rng(seed, "dedup")
    values = r.sample("ABCDEFGHJKMNPQRSTUVWXYZ", 6)
    data = values + r.sample(values, 4)
    r.shuffle(data)
    words = [s.lower() if r.random() < 0.5 else s for s in data]
    yield _case(
        "dedup",
        "short",
        "去重并保留原顺序",
        "将这些字母转为大写，再按首次出现顺序去重。只输出拼接结果，不加分隔符。\n" + " ".join(words),
        "".join(dict.fromkeys(data)),
    )

    r = _rng(seed, "rounding")
    price, count, pct = r.randint(105, 998), r.randint(8, 37), r.choice([65, 75, 82, 85, 95])
    yield _case(
        "rounding",
        "math",
        "按订单取整",
        f"商品单价 {price} 分，买 {count} 件。整笔总价乘 {pct}% 后四舍五入到整数分"
        "（正好半分则向上取整），单件不取整。最终应付多少分？",
        (price * count * pct + 50) // 100,
        1536,
    )

    r = _rng(seed, "rank")
    stock = dict(zip("ABCDEFG", r.sample(range(1, 90), 7)))
    blocked = max(stock, key=stock.get)
    top = sorted((s for s in stock if s != blocked), key=stock.get, reverse=True)[:2]
    yield _case(
        "rank",
        "structured",
        "过滤后返回嵌套数组",
        "仓库库存如下，"
        + "、".join(f"{k} 有 {v} 件" for k, v in stock.items())
        + f"。仓库 {blocked} 停用。按库存从高到低列出其余仓库中库存最多的两家。"
        "输出 JSON 数组，每项是包含 site（仓库字母）和 qty（整数库存）的对象。",
        [{"site": k, "qty": stock[k]} for k in top],
        1536,
    )

    r = _rng(seed, "truth")
    a, b, c, d = r.sample("ABCD", 4)
    clues = [f"在 {a} 号柜", f"不在 {b} 号柜", f"在 {c} 号柜", f"不在 {d} 号柜"]
    # Two positives and two negatives leave a tie, so add one distinguishing clue.
    clues.append(f"不在 {c} 号柜")
    r.shuffle(clues)
    yield _case(
        "truth",
        "reasoning",
        "真假陈述求唯一解",
        "奖品在 A、B、C、D 四个柜子中的一个。下面五句话恰好四句为真，一句为假。\n"
        + "\n".join(clues)
        + "\n只输出奖品所在柜子的大写字母。",
        a,
        2048,
    )

    yield _lookup(seed)
    yield _chain(seed, "chain", 96, "chain")

    r = _rng(seed, "ledger")
    start = r.randint(300, 900)
    ids = r.sample(range(100, 1000), 6)
    entries = [(i, r.randint(11, 90) * r.choice([-1, 1])) for i in ids]
    entries += [entries[1], entries[3], (ids[2], entries[2][1] + 5)]
    r.shuffle(entries)
    unique = {}
    for key, value in entries:
        unique.setdefault(key, value)
    yield _case(
        "ledger",
        "workflow",
        "按流水号幂等记账",
        f"初始余额 {start} 元。下列流水按出现顺序记账，每行是流水号、余额增减额（整数元）。"
        "同一流水号只记首次，即使之后金额不同。\n"
        + "\n".join(f"{i} {v:+}" for i, v in entries)
        + "\n输出 JSON 对象，balance 为最终余额，ignored 为忽略行数。两个值均为整数。",
        {"balance": start + sum(unique.values()), "ignored": len(entries) - len(unique)},
        2048,
    )

    r = _rng(seed, "queue")
    names = r.sample("ABCDE", 5)
    tasks = [(n, arrival, r.randint(2, 8)) for n, arrival in zip(names, [0, 1, 1, 3, 8])]
    waiting, t, result = list(tasks), 0, []
    while waiting:
        t = max(t, min(task[1] for task in waiting))
        ready = [job for job in waiting if job[1] <= t]
        job = min(ready, key=lambda item: (item[2], item[0]))
        waiting.remove(job)
        t += job[2]
        result.append({"id": job[0], "end": t})
    yield _case(
        "queue",
        "workflow",
        "单机作业调度",
        "单机从时刻 0 开始，一次只跑一个作业，不抢占。每次空闲时，从已到达的作业中选耗时最短的，"
        "耗时相同优先字母序靠前的。恰好在该时刻到达也可选，无就绪作业就等。换作业不耗时。"
        "每行是作业、到达时刻、耗时。\n"
        + "\n".join(f"{a} {b} {c}" for a, b, c in tasks)
        + "\n按执行顺序输出 JSON 数组，每项含 id（作业字母）和 end（整数完成时刻）。",
        result,
        2048,
    )


def build(profile="quick", seed=42):
    """Return independent prompts. The optional stress ladder reuses one path."""
    from . import challenge, complete

    if profile in complete.NAMES:
        return complete.build(profile, seed)
    if profile in challenge.NAMES:
        return challenge.build(profile, seed)
    if profile == "stress":
        return [_chain(seed, f"stress_{n}", n, "stress") for n in (128, 1024, 4096, 11200)]
    if profile not in ("monitor", "quick", "full"):
        raise ValueError("未知评测档位")
    cases = list(_monitor(seed))
    if profile != "monitor":
        cases.extend(_quick(seed))
    if profile == "full":
        cases.extend(_full(seed))
    return cases


def answer(case):
    """Canonical response for offline verification only."""
    if case["kind"] == "json":
        return json.dumps(case["expected"], ensure_ascii=False, separators=(",", ":"))
    return str(case["expected"])


def _unique_keys(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("重复键")
    return dict(pairs)


def _reject_constant(value):
    raise ValueError(value)


def _difference(got, want, path="根节点"):
    if type(got) is not type(want):
        return f"{path} 的值类型不符"
    if isinstance(want, dict):
        if got.keys() != want.keys():
            return f"{path} 有缺失或多余的字段"
        for key in want:
            issue = _difference(got[key], want[key], key)
            if issue:
                return issue
    elif isinstance(want, list):
        if len(got) != len(want):
            return f"{path} 的数组长度不符"
        for i, item in enumerate(want):
            issue = _difference(got[i], item, f"第 {i + 1} 项")
            if issue:
                return issue
    elif got != want:
        return f"{path} 的内容或次序不符"
    return ""


def grade(case, text):
    """Score response content only. The runner handles transport and truncation."""
    if not isinstance(text, str) or not text.strip():
        problem = "未收到可评分的正文"
    elif case["kind"] == "json":
        try:
            parsed = json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
            problem = _difference(parsed, case["expected"])
        except (ValueError, RecursionError):
            problem = "正文不是单个合法 JSON，或含重复键、非标准数值"
    elif text.strip() == answer(case):
        problem = ""
    else:
        problem = "整数或输出格式不符" if case["kind"] == "integer" else "字符内容或顺序不符"
    return {
        "pass": not problem,
        "score": float(not problem),
        "detail": problem or "内容与格式均符合要求",
    }


def _seating(seed):
    """Add true clues until brute force confirms a single solution."""
    r = _rng(seed, "seating")
    labels = "ABCDEF"
    secret = r.sample(labels, len(labels))
    candidates = list(permutations(labels))
    clues = []
    for i, a in enumerate(secret):
        for j in range(i + 1, len(secret)):
            b = secret[j]
            clues.append((f"{a} 在 {b} 左侧", a, b, None))
            clues.append((f"{a} 与 {b} 中间有 {j - i - 1} 人", a, b, j - i))
    r.shuffle(clues)
    used = []
    for clue, a, b, delta in clues:
        valid = [
            p
            for p in candidates
            if (p.index(a) < p.index(b) if delta is None else abs(p.index(a) - p.index(b)) == delta)
        ]
        if len(valid) < len(candidates):
            candidates = valid
            used.append(clue)
        if len(candidates) == 1:
            break
    return _case(
        "seating",
        "reasoning",
        "六人座位约束",
        "A、B、C、D、E、F 六人坐成一排，每人占一个位置。以下左右均以观察者为准。\n"
        + "\n".join(used)
        + "\n从左到右只输出六个大写字母，不加分隔符。",
        "".join(secret),
        3072,
    )


def _revision(seed):
    r = _rng(seed, "revision")
    labels = r.sample(range(1000, 10000), 150)
    rows = [
        (label, version, value)
        for label in labels
        for version, value in enumerate(r.sample(range(100, 1000), 6), 1)
    ]
    r.shuffle(rows)
    wanted = r.sample(labels, 3)
    table = "".join(f"site=S{label} rev={version} qty={value}\n" for label, version, value in rows)
    newest = {f"S{k}": v for k, rev, v in rows if k in wanted and rev == 6}
    return _case(
        "revision",
        "context",
        "跨版本去除旧记录 · 900 行",
        "下面是站点编号、整数版本号和整数库存。记录没有按版本排序。\n"
        + table
        + "只查询以下站点："
        + "、".join(f"S{k}" for k in wanted)
        + "。每站取版本号最大的记录。返回 JSON 对象，键是完整站点编号，值是该记录的整数库存。",
        newest,
        3072,
    )


def _full(seed):
    yield _seating(seed)
    r = _rng(seed, "route")
    nodes = "ABCDEFGH"
    edges, costs = [], {"A": 0}
    for j, end in enumerate(nodes[1:], 1):
        for start in nodes[max(0, j - 3) : j]:
            weight = r.randint(1, 12)
            edges.append(f"{start} -> {end} 耗时 {weight}")
            costs[end] = min(costs.get(end, 999), costs[start] + weight)
    r.shuffle(edges)
    yield _case(
        "route",
        "reasoning",
        "有向图最短耗时",
        "每行一条单向路线，单位为分钟。只可沿箭头行进，耗时相加。\n"
        + "\n".join(edges)
        + "\n从 A 到 H 至少需要几分钟？",
        costs["H"],
        3072,
    )

    r = _rng(seed, "selection")
    cards = sorted(r.sample(range(1, 24), 9))
    floor = sum(cards[3:6])
    count = sum(
        1
        for k, z in enumerate(cards)
        for j, y in enumerate(cards[:k])
        for x in cards[:j]
        if x + y + z >= floor and (x + y + z) % 2 == 0
    )
    yield _case(
        "selection",
        "math",
        "受限组合计数",
        f"九张卡片各一张，数字依次为 {cards}。选三张不同卡片，不计顺序。"
        f"三数之和必须是偶数且不小于 {floor}。共有多少种选法？",
        count,
        4096,
    )

    r = _rng(seed, "allocation")
    metal, time, value_a, value_b = (
        r.randint(30, 48),
        r.randint(44, 63),
        r.randint(5, 9),
        r.randint(6, 11),
    )
    best, a, b = max(
        (x * value_a + y * value_b, x, y)
        for x in range(metal // 3 + 1)
        for y in range(metal // 2 + 1)
        if 3 * x + 2 * y <= metal and 2 * x + 5 * y <= time
    )
    yield _case(
        "allocation",
        "math",
        "双资源整数最优解",
        f"车间有 {metal} 单位材料、{time} 单位工时。每件 A 用 3 材料、2 工时，利润 {value_a} 元。"
        f"每件 B 用 2 材料、5 工时，利润 {value_b} 元。两种件数都必须是非负整数，资源允许剩余。"
        "最大化总利润，同利润时优先 A 较多的方案。输出 JSON 对象，整数键值为 a（A 件数）、"
        "b（B 件数）、profit（总利润元数）。",
        {"a": a, "b": b, "profit": best},
        4096,
    )

    r = _rng(seed, "patch")
    names = r.sample("ABCDEFG", 7)
    rows = [(key, r.randint(10, 99)) for key in names]
    rows += [(r.choice(names), r.randint(10, 99)) for _ in range(5)]
    rows += [(names[0], None), (names[3], None), (names[0], r.randint(10, 99))]
    final = {key: val for key, val in dict(rows).items() if val is not None}
    yield _case(
        "patch",
        "structured",
        "JSON 变更合并",
        "从空对象开始，依次应用以下 [键, 值] 指令。整数覆盖或新建该键，null 表示删除该键。"
        "键删除后可以再创建。返回最终 JSON 对象。\n" + json.dumps(rows),
        final,
        2048,
    )

    r = _rng(seed, "inventory")
    stocks = {s: r.randint(9, 16) for s in "ABC"}
    initial = json.dumps(stocks)
    changes, rejected = [], 0
    for _ in range(48):
        site = r.choice("ABC")
        change = r.choice([-8, -6, -4, -2, 3, 5])
        changes.append(f"{site} {change:+}")
        if stocks[site] + change >= 0:
            stocks[site] += change
        else:
            rejected += 1
    yield _case(
        "inventory",
        "workflow",
        "库存逐笔核销 · 48 步",
        f"初始库存为 {initial}。按行更新指定仓库，每行是仓库字母和库存增减量。"
        "若执行后该仓库存会小于零，则拒绝整行，库存保持原值并计一次拒绝。\n"
        + "\n".join(changes)
        + "\n输出一个 JSON 对象，stock 为三个仓库字母映射到最终整数库存的对象，"
        "rejected 为拒绝行数（整数）。",
        {"stock": stocks, "rejected": rejected},
        4096,
    )

    yield _revision(seed)
    yield _chain(seed, "chain_long", 1280, "chain_long")
