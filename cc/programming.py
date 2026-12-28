"""Eight closed-world programming tasks. Grade only the proposed observations or program string.

None of the model's text is executed, including in the synthesis task. The reference
solutions use the exact semantics specified in each question.
"""

import json
import random
from functools import lru_cache
from itertools import combinations


def _dump(obj):
    return json.dumps(obj, separators=(",", ":"))


def _question(name, title, text, expected, budget):
    from .suite import _case

    return _case("prog_" + name, "coding", title, text, expected, budget)


def _closure(r):
    initial = r.randrange(2, 9)
    steps = r.sample(range(1, 9), 4)
    offset = r.randrange(1, 6)
    # Store (bound default, cell snapshot) for each generator returned by a factory call.
    cell, shared, a = initial, [], []
    late = steps[-1]
    for arg in (steps[0], steps[2], steps[0], steps[3]):
        cell += arg
        shared.append(cell)
        a.append([arg, cell])
    # Generators run until the first yield, then resume in an interleaved order.
    out = []
    for i in [0, 1, 2, 3]:
        arg, snapshot = a[i]
        shared[-1] += arg
        out.append([snapshot, cell, shared[-1]])
    for i in [2, 0, 3, 1]:
        arg, snapshot = a[i]
        if i != 3:
            cell += late
            out.append([snapshot, cell, shared[-1]])
        cell -= arg
        shared.append(cell + offset)
    expected = dict(out=out, shared=shared, cell=cell)
    prompt = f"""按 Python 3.9 的单线程语义推演以下代码。每次 g.close() 都同步执行。
def run():
    shared, funcs = [], []
    cell = {initial}
    for step in {steps}:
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
                    shared.append(cell + {offset})
            return task()
        funcs.append(factory)
    gs = [funcs[i]() for i in [0, 2, 0, 3]]
    out = [next(g) for g in gs]
    for i in [2, 0, 3, 1]:
        g = gs[i]
        if i != 3:
            out.append(next(g))
        g.close()
    return dict(out=out, shared=shared, cell=cell)

返回 run() 最终返回的对象，保留每个数组的完整顺序。"""
    return _question("closure", "闭包、惰性迭代与 finally", prompt, expected, 5120)


def _windows(r):
    width, lag = r.choice([5, 6, 8]), r.randint(2, 4)
    # Purposely include out-of-order events, a boundary, and a retry of a rejected event.
    raw = [
        (1, 0),
        (2, width),
        (3, width - 1),
        (1, width + 1),
        (4, width + lag),
        (5, width - 1),
        (6, width),
        (5, width + 2),
        (7, 2 * width + lag - 1),
        (8, width + 2),
        (9, 2 * width + lag),
        (6, 4 * width + lag),
        (10, 2 * width),
        (11, 3 * width + lag),
        (12, 3 * width - 1),
        (13, 4 * width + lag - 1),
        (14, 3 * width),
        (7, 2 * width),
        (15, 5 * width),
        (16, 4 * width - 1),
    ]
    labels = r.sample(range(10, 99), 16)
    rows = [[labels[tag - 1], ts, r.choice([-5, -3, -2, 1, 3, 5, 7, 9])] for tag, ts in raw]
    groups, seen, late, dup = {}, set(), [], []
    watermark = -1
    for idx, (tag, ts, n) in enumerate(rows, 1):
        start = ts // width * width
        if tag in seen:
            dup.append(idx)
            continue
        if start + width <= watermark:
            late.append(idx)
            continue
        seen.add(tag)
        groups[start] = groups.get(start, 0) + n
        watermark = max(watermark, ts - lag)
    expected = dict(windows=[[k, v] for k, v in sorted(groups.items())], late=late, dup=dup)
    prompt = f"""一个流式聚合器按数组顺序逐条处理 [事件ID, 事件时间, 增量]。时间和增量均为整数。
窗口为 [k*{width}, (k+1)*{width})，k 是非负整数。水位 W 初始为 -1，已接受 ID 集合初始为空。
严格依次执行以下规则，命中丢弃分支后立刻进入下一行。
1. ID 已接受过则丢弃为重复，不更新水位。
2. 所属窗口的右端点 ≤ 当前 W 则丢弃为迟到，且不记录 ID。
3. 接受事件，永久记录 ID，累加到所属窗口，再将 W 更新为 max(W, 事件时间 - {lag})。
输入为
{_dump(rows)}
返回对象，windows 为按起点升序排列的 [窗口起点, 最终增量和] 数组（有接受记录的窗口全部保留，包括总和为零或尚未关闭的），late 和 dup 分别为迟到和重复的行号数组。行号从 1 开始，均按处理顺序排列。"""
    return _question("watermark", "事件时间窗口与重复投递", prompt, expected, 6144)


def _snapshot(r):
    keys = r.sample(list("abcd"), 4)
    state = {k: r.randint(3, 14) for k in "abcd"}
    start = dict(state)
    # B = begin, R = read, W = add another key's visible value to key, C = commit.
    events = "B1 B2 W101 W210 R21 C2 B3 W320 R11 C1 B4 W412 R30 B5 W532 C3 R42 W501 C4 B6 W621 R51 R60 C5 W603 C6"
    text, reads, abort, tx, versions = [], [], [], {}, dict.fromkeys(state, 0)
    for event in events.split():
        op, t = event[:2]
        args = [keys[int(k)] for k in event[2:]]
        text.append(" ".join([op + t] + args))
        if op == "B":
            tx[t] = (dict(state), dict(versions), set())
            continue
        local, ver, written = tx[t]
        if op == "R":
            reads.append(local[args[0]])
        elif op == "W":
            a, b = args
            local[a] += local[b]
            written.add(a)
        elif op == "C":
            if any(versions[k] != ver[k] for k in written):
                abort.append(int(t))
            else:
                for k in written:
                    state[k] = local[k]
                    versions[k] += 1
    expected = dict(reads=reads, aborted=abort, final=state)
    prompt = f"""对下列微型数据库实现快照隔离。初始已提交的键值为 {_dump(start)}。没有自动重试。
Bn 开始事务 n，复制当时全部已提交键值，在自己的副本上读写。
Rn x 只把当前副本的 x 追加到 reads；即使事务后来失败也保留读取记录。
Wn x y 在当前副本上执行 x = x + y，只标记 x 为写入键，不额外记录 reads。
Cn 提交时，若该事务开始之后其他已提交事务写过本事务的任一写入键，则整个事务回滚。否则仅将写入键原子地覆盖到已提交状态。只读冲突不导致回滚。
日志按分号从左至右执行
{"; ".join(text)}
返回对象，reads 为读取的整数数组，aborted 为按回滚发生顺序排列的事务整数编号数组，final 为最终所有已提交键值的对象。"""
    return _question("snapshot", "快照隔离下的读写冲突", prompt, expected, 6144)


def _sql(r):
    # Structured ties and NULLs; labels and group membership vary with the seed.
    rows = []
    labels = r.sample(range(10, 100), 18)
    for i, k in enumerate("XYZ"):
        delta = r.randint(1, 4)
        for j, amount in enumerate([None, delta, delta + 3, delta + 3, delta + 7, None]):
            rows.append([labels[i * 6 + j], k, amount, r.choice([1, 2, 4, 5])])
    r.shuffle(rows)
    expected = []
    for k in "XYZ":
        subset = [row for row in rows if row[1] == k]
        ordered = sorted(subset, key=lambda a: (a[2] is None, -(a[2] or 0), a[0]))
        for idx, (key, _, val, weight) in enumerate(ordered):
            # DENSE_RANK is computed without the numeric ID tie-break.
            rank = 1 + len({s[2] for s in ordered[:idx] if s[2] != val})
            span = ordered[max(0, idx - 1) : idx + 2]
            total = sum((x[2] or 0) * x[3] for x in span)
            prev = ordered[idx - 1][2] if idx else -1
            if rank == 2 or (val is None and prev is not None):
                expected.append([key, rank, prev, total])
    prompt = f"""按 SQL 窗口语义求最后的 SELECT。表 events(id INTEGER PRIMARY KEY, grp TEXT, val INTEGER, wt INTEGER) 的行按该列顺序为
{_dump(rows)}
其中 null 表示 SQL NULL。每个窗口排序均将 NULL 放末尾。LAG 的默认值只用于上一行不存在的情况。DENSE_RANK 从 1 起，同值并列，排名不跳号。
WITH w AS (
 SELECT id, grp, val,
   DENSE_RANK() OVER (PARTITION BY grp ORDER BY val DESC NULLS LAST) AS dr,
   LAG(val,1,-1) OVER (PARTITION BY grp ORDER BY val DESC NULLS LAST,id) AS prev,
   SUM(COALESCE(val,0)*wt) OVER
     (PARTITION BY grp ORDER BY val DESC NULLS LAST,id
      ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS local_sum
 FROM events
)
SELECT id, dr, prev, local_sum FROM w
WHERE dr=2 OR (val IS NULL AND prev IS NOT NULL)
ORDER BY grp ASC, val DESC NULLS LAST, id ASC;
按结果行顺序返回二维数组，每行均为 SELECT 列顺序的四个整数。"""
    return _question("sql", "SQL 并列排名、空值与滑动窗口", prompt, expected, 6144)


def _liveness(r):
    blocks = list("ABCDEFGH")
    variables = list("abcdefg")
    edges = ["BC", "D", "DE", "BF", "F", "EG", "H", ""]
    # Shuffle variable names and add an independently chosen use/kill in each block.
    r.shuffle(variables)

    def letters(indices):
        return set(variables[int(ch)] for ch in indices)

    uses = [letters(x) for x in ["1", "20", "31", "04", "5", "61", "2", "3"]]
    defs = [letters(x) for x in ["02", "34", "0", "26", "1", "35", "3", ""]]
    for i in r.sample(range(1, 7), 3):
        defs[i].add(r.choice(variables))

    def show(s):
        return "".join(sorted(s))

    lines = []
    incoming = [set() for _ in blocks]
    outgoing = [set() for _ in blocks]
    for i, name in enumerate(blocks):
        lines.append(f"{name} | {edges[i] or '-'} | {show(uses[i])} | {show(defs[i]) or '-'}")
    while True:
        outgoing = [set().union(*(incoming[blocks.index(s)] for s in group)) for group in edges]
        new = [u | (o - d) for u, o, d in zip(uses, outgoing, defs)]
        if incoming == new:
            break
        incoming = new
    expected = {k: [show(incoming[i]), show(outgoing[i])] for i, k in enumerate(blocks)}
    prompt = (
        """编译器对含循环的控制流图做活跃变量分析。表格列为 基本块 | 后继集合 | USE | DEF。大写字母代表块，小写字母代表变量，- 表示空集。允许 USE 与 DEF 相交。
"""
        + "\n".join(lines)
        + """
所有 IN 与 OUT 初始为空。反复更新到不再变化的最小不动点，规则为
OUT[B] = 对 B 的所有后继 S 求 IN[S] 的并集，零个后继时为空集
IN[B] = USE[B] ∪ (OUT[B] − DEF[B])
返回对象，键为每个块的大写名称，值为 [IN字符串, OUT字符串]。集合字符串按小写字母升序拼接，不加分隔符，空集用空字符串。"""
    )
    return _question("liveness", "循环控制流图的活性不动点", prompt, expected, 8192)


def _races(r):
    start_x, start_y = r.sample(range(2, 10), 2)
    da, db, dc = r.sample(range(2, 7), 3)

    @lru_cache(maxsize=None)
    def outcomes(pc, x, y, reg):
        if pc == (3, 3, 3):
            return {(x, y): 1}
        counts = {}
        for t, n in enumerate(pc):
            if n == 3:
                continue
            positions = list(pc)
            positions[t] += 1
            local = list(reg)
            a, b, c = reg
            xx, yy = x, y
            if n == 0:
                local[t] = y if t == 1 else x
            elif t == 0:
                if n == 1:
                    yy = a + da
                else:
                    xx = a + 1
            elif t == 1:
                if n == 1:
                    xx = b + db
                else:
                    yy = b + 1
            elif n == 1:
                xx = c - 2
            else:
                yy = c + dc
            for key, npaths in outcomes(tuple(positions), xx, yy, tuple(local)).items():
                counts[key] = counts.get(key, 0) + npaths
        return counts

    distribution = outcomes((0, 0, 0), start_x, start_y, (0, 0, 0))
    maximum = max(distribution.values())
    expected = dict(
        distinct=len(distribution),
        less=sum(v for (x, y), v in distribution.items() if x < y),
        modes=[list(k) for k, v in sorted(distribution.items()) if v == maximum],
        count=maximum,
    )
    prompt = f"""三个线程共享整数 x={start_x}, y={start_y}。a,b,c 是各自私有寄存器。每条赋值是一个不可分割的原子步骤，读到最近一次写入。顺序一致，无其他操作。每个线程执行完自己的三步，保证单线程内顺序，所有跨线程交错均允许。
线程 A：a = x；y = a + {da}；x = a + 1
线程 B：b = y；x = b + {db}；y = b + 1
线程 C：c = x；x = c - 2；y = c + {dc}
按由 3 个 A、3 个 B、3 个 C 组成的每个不同调度字符串各计一次。对 1680 种调度的最终 (x,y) 联合分布做统计。
返回对象，distinct 为不同终态二元组总数，less 为最终 x<y 的调度数，count 为单个终态对应的最大调度数，modes 为所有达到 count 的 [x,y] 二维数组，按 x 升序再按 y 升序。"""
    return _question("races", "并发读写的终态联合分布", prompt, expected, 12288)


def _bound(row, goal, version):
    low = 0
    high = len(row) - int(version == "D")
    while low < high:
        mid = (low + high) // 2
        if row[mid] == goal and version == "C":
            return mid
        if row[mid] < goal or (version == "B" and row[mid] == goal):
            low = mid + 1
        else:
            high = mid
    if version == "E" and (low == len(row) or row[low] != goal):
        return -1
    if version == "F" and low < len(row) and row[low] == goal:
        return low + 1
    return low


def _mutations(r):
    goal = r.randint(4, 12)
    # (smaller, equal, larger) counts. Include presence, absence, and one-past-end cases.
    patterns = [
        (2, 0, 2),
        (0, 0, 3),
        (2, 0, 0),
        (4, 0, 0),
        (0, 1, 0),
        (1, 1, 2),
        (1, 2, 2),
        (0, 2, 0),
        (2, 2, 0),
        (0, 3, 1),
        (0, 4, 0),
        (1, 4, 0),
        (2, 3, 2),
        (2, 2, 5),
    ]
    r.shuffle(patterns)
    rows = [
        sorted(
            [r.randrange(goal) for _ in range(a)]
            + [goal] * b
            + [r.randrange(goal + 1, goal + 5) for _ in range(c)]
        )
        for a, b, c in patterns
    ]
    results = [[_bound(row, goal, v) for v in "ABCDEF"] for row in rows]
    for size in range(1, len(rows) + 1):
        choices = []
        for subset in combinations(range(len(rows)), size):
            if len(set(zip(*(results[i] for i in subset)))) == 6:
                choices.append(subset)
        if choices:
            break
    first = choices[0]
    expected = dict(ids=[i + 1 for i in first], ways=len(choices), outputs=[results[i] for i in first])
    prompt = f"""为一个二分查找函数做变异测试。每次调用输入一个非空、非降序整数数组 v，固定目标 q={goal}。数组下标从 0 开始。以下是基准版本 A 的 Python 代码。
def find(v, q):
    lo, hi = 0, len(v)
    while lo < hi:
        m = (lo + hi) // 2
        if v[m] < q:
            lo = m + 1
        else:
            hi = m
    return lo

版本 B 到 F 分别只对 A 做以下单独改动，互不叠加。
B 把 v[m] < q 换成 v[m] <= q。
C 每次计算 m 后，若 v[m] == q 则立即返回 m，其他情况照旧。
D 初始 hi 改为 len(v) - 1。
E 循环结束时，若 lo == len(v) 或 v[lo] != q 则返回 -1，按短路求值，否则返回 lo。
F 循环结束时，若 lo < len(v) 且 v[lo] == q 则返回 lo + 1，否则返回 lo。
只能从如下候选测试中选取，测试编号从 1 开始。即便数组相同也按编号区分测试。
{_dump(rows)}
要求六个版本任意两者都有至少一个被选测试令其返回值不同。使测试数量最小。
返回对象，ids 为按编号升序排列后字典序最小的最优编号数组，ways 为最优编号子集总数（不计排列），outputs 为按 ids 顺序排列的二维数组，每行是该测试中 A 到 F 的六个返回值。"""
    return _question("mutations", "最小区分测试集与边界变异", prompt, expected, 8192)


@lru_cache(maxsize=1)
def _programs():
    # A stack of output vectors is sufficient state for this finite example set.
    inputs = ((-2, 1), (1, 3), (2, -2), (3, 1), (1, -1), (0, 2))
    left, right = zip(*inputs)
    states = {(): ""}
    seen = set()
    for length in range(1, 8):
        next_states = {}
        for stack, prefix in states.items():
            if len(stack) + 1 <= 8 - length:
                for op, value in [("A", left), ("B", right), ("D", stack[-1] if stack else None)]:
                    if value is not None:
                        next_states.setdefault(stack + (value,), prefix + op)
            if len(stack) >= 2:
                x, y = stack[-2:]
                for op, values in [
                    ("M", tuple(a * b for a, b in zip(x, y))),
                    ("P", tuple(a + b for a, b in zip(x, y))),
                    ("S", tuple(a - b for a, b in zip(x, y))),
                ]:
                    next_states.setdefault(stack[:-2] + (values,), prefix + op)
        states = next_states
        if length < 7:
            seen.update(st[0] for st in states if len(st) == 1)
    # The enumeration is in ASCII order, so setdefault retained the first shortest program.
    candidates = [
        (st[0], word)
        for st, word in states.items()
        if len(st) == 1
        and st[0] not in seen
        and all(op in word for op in "ABMS")
        and len(set(st[0])) >= 4
    ]
    return inputs, tuple(candidates)


def _synthesis(r):
    inputs, candidates = _programs()
    targets, program = r.choice(candidates)
    rows = [[x, y, t] for (x, y), t in zip(inputs, targets)]
    r.shuffle(rows)
    prompt = f"""从输入输出示例反推一个最短的直线程序。每组输入 (a,b) 独立运行同一程序，整数无限精度，初始栈为空。指令表如下。
A 压入 a；B 压入 b；D 复制栈顶并将副本压栈。
M、P、S 均先弹栈顶 y，再弹次栈顶 x，再分别压入 x*y、x+y、x-y。
下溢即无效，程序结束时必须恰好剩下一个元素，它就是输出。指令可重复，无其他指令。以下为 [a,b,期望输出] 数组。
{_dump(rows)}
要求所有样例同时通过，无样例外约束。存在不超过 7 条指令的解。先使指令数最少，在所有最短程序中按 A<B<D<M<P<S 的顺序选字典序最小者。只返回由大写字母拼接的指令字符串，不加空格、引号或解释。"""
    return _question("synthesis", "从样例合成最短栈程序", prompt, program, 12288)


def build(seed=42):
    """Build reproducible independent tasks. Keep seed streams separate across tasks."""
    return [
        f(random.Random(f"programming/v1/{seed}/{f.__name__}"))
        for f in (_closure, _windows, _snapshot, _sql, _liveness, _mutations, _races, _synthesis)
    ]
