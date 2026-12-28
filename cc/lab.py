"""Self-contained transfer problems. Generated inputs, exact oracles, no outbound calls."""

import json
import random
from fractions import Fraction as F
from itertools import product, combinations
from collections import Counter
from .suite import _case


def rng(seed, name):
    return random.Random(f"lab-v2/{name}/{seed}")


def frac(x):
    return [x.numerator, x.denominator]


def data_cases(seed):
    r = rng(seed, "stats")
    p, q = r.randint(74, 91), r.randint(20, 47)
    k1, k2 = r.randint(1, 6), r.randint(1, 7)
    m, n = r.randint(5, 9), r.randint(4, 8)
    w = r.randint(2, 7)
    table = [[p, 100, (p - k1) * m, 100 * m], [q * n, n * 100, q - k2, 100]]

    def diff(i):
        return F(table[i][0], table[i][1]) - F(table[i][2], table[i][3])

    a, b, c, d = map(sum, zip(*table))
    raw = F(a, b) - F(c, d)
    adjusted = (w * diff(0) + (10 - w) * diff(1)) / 10
    yield _case(
        "lab_strata",
        "data",
        "分层效应与总体反转",
        f"实验的两个分层，列依次是 A 成功数、A 总数、B 成功数、B 总数。{table}。"
        f"先求合并原始计数后 A 成功率减 B 成功率，再让两个方案都按第一层占 {w}/10、第二层占其余的固定结构标准化，重算差值。"
        "返回 raw 和 adjusted 两个带符号最简分数（各为 [分子,正分母]，用比例而非百分数），以及两者是否异号的布尔值 reversal。",
        dict(raw=frac(raw), adjusted=frac(adjusted), reversal=raw * adjusted < 0),
        4096,
    )

    xs = r.sample(range(1, 17), 9)
    diffs = [x if i < 6 else -x for i, x in enumerate(sorted(xs, reverse=True))]
    r.shuffle(diffs)
    observed = sum(diffs)
    distribution = Counter(sum(y) for y in product(*[(x, -x) for x in xs]))
    count = sum(v for t, v in distribution.items() if abs(t) >= abs(observed))
    yield _case(
        "lab_pairs",
        "data",
        "配对随机化检验 · 精确尾概率",
        f"九对观测差值依次为 {diffs}。零假设下每对的正负号可独立等概率翻转，绝对值不变。统计量是带符号差值之和。"
        "双侧检验把绝对值恰好相等也算极端。完整枚举而非抽样，不作平滑。"
        "输出 observed（原统计量）、ties（绝对值正好相等的符号方案数）、extreme（至少同样极端的方案数）、p（最简 [分子,分母]）。",
        dict(
            observed=observed,
            ties=distribution[observed] + distribution[-observed],
            extreme=count,
            p=frac(F(count, 512)),
        ),
        8192,
    )

    cohorts = ["a", "b", "c"]
    days = r.sample(range(1, 5), 2)
    delays = dict(zip(cohorts, days + [99]))
    rawdata = {k: [r.randint(4, 20) for _ in range(6)] for k in cohorts}
    sizes = {k: r.randint(2, 9) for k in cohorts}
    eligible = []
    for k, start in zip(cohorts, days):
        controls = [j for j in cohorts if delays[j] > start + 1]

        def change(j):
            return rawdata[j][start + 1] - rawdata[j][start - 1]

        control = F(sum(sizes[j] * change(j) for j in controls), sum(sizes[j] for j in controls))
        eligible.append(F(change(k)) - control)
    effect = (sizes["a"] * eligible[0] + sizes["b"] * eligible[1]) / (sizes["a"] + sizes["b"])
    yield _case(
        "lab_panel",
        "data",
        "错峰上线 · 动态对照组",
        f"六周均值（周编号 0~5）为 {rawdata}，组规模 {sizes}。a、b 分别在第 {days[0]}、{days[1]} 周开始上线，c 从未上线。"
        "对上线周 t，比较 t+1 周与 t-1 周的均值之差。效应为本组变化减去截至 t+1 周末仍未上线的所有组的规模加权平均变化。"
        "再用 a、b 规模对两效应加权。输出 a、b、pooled 三个最简分数，均为 [分子,正分母]。",
        dict(a=frac(eligible[0]), b=frac(eligible[1]), pooled=frac(effect)),
        6144,
    )

    # Hypotheses have fixed rates, so observations share a hidden source.
    rates = r.sample([1, 2, 3, 4, 6, 7, 8, 9], 3)
    priors = r.sample(range(1, 8), 3)
    hits = r.choice([2, 3, 4])
    weights = [w * p**hits * (10 - p) ** (6 - hits) for w, p in zip(priors, rates)]
    next_two = F(sum(w * 2 * p * (10 - p) for w, p in zip(weights, rates)), 100 * sum(weights))
    mean = F(sum(w * p for w, p in zip(weights, rates)), 10 * sum(weights))
    yield _case(
        "lab_latent",
        "data",
        "隐变量与后验预测",
        f"按权重 {priors} 从 A、B、C 三台机器选定一台。各自每次亮灯概率是 {rates} 中对应的数字除以 10。在确定机器后各次独立。"
        f"前六次恰好亮 {hits} 次。仍用同一台，求未来两次恰好亮一次的条件概率。另求误当未来两次独立、每次亮灯率取后验均值时的结果。"
        "输出 correct 和 naive 两个最简分数，均为 [分子,正分母]。",
        {"correct": frac(next_two), "naive": frac(2 * mean * (1 - mean))},
        6144,
    )


def rotate(face, direction):
    u, d, n, s, e, w = face
    return {
        "N": (s, n, u, d, e, w),
        "S": (n, s, d, u, e, w),
        "E": (w, e, n, s, u, d),
        "W": (e, w, n, s, d, u),
    }[direction]


def regions(cells):
    blobs = []
    cells = set(cells)
    while cells:
        todo = [cells.pop()]
        group = set(todo)
        while todo:
            x, y = todo.pop()
            for p in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if p in cells:
                    cells.remove(p)
                    group.add(p)
                    todo.append(p)
        blobs.append(group)
    return blobs


def spatial_cases(seed):
    r = rng(seed, "geometry")
    initial = r.sample("ABCDEF", 6)
    path = [r.choice("NSEW") for _ in range(18)]
    face = initial
    log = []
    for i, direction in enumerate(path, 1):
        face = rotate(face, direction)
        if i in (5, 12, 18):
            log.append(face[0])
    yield _case(
        "lab_cube",
        "spatial",
        "立方体滚动与定向",
        f"实心立方体六面按上、下、北、南、东、西的初始顺序标有 {initial}。依次沿固定世界坐标 {''.join(path)} 滚动，每字母一次 90 度。"
        "N、S、E、W 表示北南东西，例如向北滚后原顶面朝北。"
        "返回 tops（第 5、12、18 步后顶面字母依次拼成的字符串）与 final（最终六面按题初顺序拼成的字符串）。",
        dict(tops="".join(log), final="".join(face)),
        6144,
    )
    # Perimeter includes boundaries of enclosed empty regions.
    domain = set(product(range(10), repeat=2))
    cells = {p for p in sorted(domain) if r.random() < 0.55}
    cells |= {(i, j) for i in range(2, 5) for j in range(2, 5)}
    cells.remove((3, 3))
    pic = "\n".join("".join("#" if (x, y) in cells else "." for x in range(10)) for y in range(10))
    groups = regions(cells)
    holes = [g for g in regions(domain - cells) if not any(0 in p or 9 in p for p in g)]
    edge = sum(
        p not in cells for x, y in cells for p in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
    )
    yield _case(
        "lab_islands",
        "spatial",
        "网格连通分量与内边界",
        "10×10 网格中 # 为陆地，点为水。水、陆均只按共边四连通。洞是没有任何格子接触网格边界的水连通分量。\n"
        + pic
        + "\n输出 islands（陆地块数）、largest（最大陆地块格数）、holes（洞数）和 coast（所有陆地格与水或网格外部相邻的单位边总数，含洞）。",
        dict(islands=len(groups), largest=max(map(len, groups)), holes=len(holes), coast=edge),
        8192,
    )

    # Count exact reconstructions under three orthogonal projections.
    points = list(product(range(3), repeat=3))
    occ = set(r.sample(points, 7))
    axes = [(0, 1), (0, 2), (1, 2)]
    projections = [{(p[a], p[b]) for p in occ} for a, b in axes]
    allowed = [p for p in points if all((p[a], p[b]) in f for f, (a, b) in zip(projections, axes))]
    solutions = []
    for size in range(max(map(len, projections)), 8):
        solutions = [
            s
            for s in combinations(allowed, size)
            if all({(p[a], p[b]) for p in s} == f for f, (a, b) in zip(projections, axes))
        ]
        if solutions:
            break
    yield _case(
        "lab_shadow",
        "spatial",
        "三视图重建与唯一性",
        "3×3×3 空间中放若干单位方块，坐标各为 0、1、2，方块无支撑约束。每个投影把方块坐标删去一维并去重。"
        f"完整 xy、xz、yz 投影依次为 {[sorted(f) for f in projections]}。"
        "求能同时精确产生三幅投影的最少方块数 min、此数量下不同坐标集合数 ways、所有最少解共有的方块坐标列表 must（按 x,y,z 字典序排列的三整数数组的数组）。",
        dict(
            min=size, ways=len(solutions), must=sorted(map(list, set.intersection(*map(set, solutions))))
        ),
        8192,
    )
    board = [r.sample(range(1, 10), 4) for _ in range(4)]
    before = json.dumps(board)
    ops = []
    for k in range(7):
        y, x = r.randrange(3), r.randrange(3)
        ops.append([y, x])
        a, b, c, d = board[y][x], board[y][x + 1], board[y + 1][x + 1], board[y + 1][x]
        board[y][x], board[y][x + 1], board[y + 1][x + 1], board[y + 1][x] = d, a, b, c
        board = list(map(list, zip(*board[::-1])))
    yield _case(
        "lab_tiles",
        "spatial",
        "局部旋转与全局坐标变换",
        f"初始矩阵 {before}。依次读入左上角 [行,列] 序列 {ops}，从 0 编号。"
        "每步先把当前矩阵指定的 2×2 子块顺时针旋转 90 度，再把整个矩阵顺时针旋转 90 度。矩阵第一行在上，第一列在左。输出最终的二维整数数组。",
        board,
        8192,
    )


def language_cases(seed):
    r = rng(seed, "linguistics")
    # Truth over all assignments, not closed-world database reasoning.
    a, b, c, d, e, f = r.sample("ABCDEF", 6)
    valid = [dict(zip("ABCDEF", values)) for values in product((False, True), repeat=6)]
    valid = [
        v
        for v in valid
        if (
            (not v[a] or v[b])
            and (v[c] != v[d])
            and (not v[b] or v[c])
            and (v[e] == (v[a] or v[d]))
            and (v[f] != v[e])
            and (v[b] or v[f])
        )
    ]
    queries = r.sample(list(product("ABCDEF", repeat=2)), 12)
    # Guarantee at least one always-false implication without shifting downstream stimuli.
    if (c, d) not in queries:
        queries[queries.index(next((p for p in queries if p[0] == p[1]), queries[0]))] = (c, d)
    out = ""
    for x, y in queries:
        flags = {not v[x] or v[y] for v in valid}
        out += "?" if len(flags) > 1 else "T" if True in flags else "F"
    yield _case(
        "lab_entail",
        "language",
        "蕴含、反例与信息不足",
        f"六个命题 A 到 F 的真值未知。只有 {b} 为真时 {a} 才能为真；{c}、{d} 恰一真；"
        f"{b} 是 {c} 的充分条件；{e} 为真当且仅当 {a}、{d} 至少一真；{f} 与 {e} 真值相反；{b} 和 {f} 至少一真。"
        f"对下列各对 (X,Y) 判断命题“若 X 则 Y”（X 假蕴含式为真）。{queries}。"
        "所有可行世界均真标 T，均假标 F，其余标 ?。按顺序只输出 12 个标记的连续字符串。",
        out,
        6144,
    )

    words = r.sample("ta ni lo fu ka re mo si".split(), 8)
    nouns = dict(zip(["燕", "鹿", "狐", "猫"], words[:4]))
    verbs = dict(zip(["追", "看"], words[4:6]))
    neg, past = words[-2:]
    order = r.sample("SVO", 3)

    def translate(s, v, o, t, n):
        bits = dict(S=nouns[s], V=verbs[v], O=nouns[o])
        return " ".join(([past] if t else []) + [bits[k] for k in order] + ([neg] if n else []))

    examples = [
        ("燕", "追", "狐", 0, 0),
        ("鹿", "追", "狐", 0, 0),
        ("燕", "看", "狐", 0, 0),
        ("燕", "追", "猫", 0, 0),
        ("鹿", "看", "猫", 1, 0),
        ("鹿", "看", "猫", 0, 1),
    ]

    def phrase(s, v, o, t, n):
        return ("过去" if t else "现在") + ("否定" if n else "肯定") + f"：{s}{v}{o}"

    clues = "\n".join(phrase(*q) + " = " + translate(*q) for q in examples)
    pairs = [
        ("狐", "追", "鹿", 1, 1),
        ("猫", "看", "燕", 0, 0),
        ("鹿", "追", "燕", 1, 1),
        ("猫", "追", "狐", 0, 1),
    ]
    yield _case(
        "lab_gloss",
        "language",
        "陌生语序与组合迁移",
        "一种虚构语言，名词不变格，主谓宾在句中顺序恒定，过去时多一个句首词，否定多一个句尾词。词与词义一一对应。\n"
        + clues
        + "\n翻译下列句子，按顺序返回四个字符串组成的数组，词间单个空格，不加标点。\n"
        + "\n".join(phrase(*q) for q in pairs),
        [translate(*q) for q in pairs],
        4096,
    )

    # Cross-language rules, explicit exception hierarchy and inclusive thresholds.
    base = r.randint(6, 13)
    rows = [
        [
            i,
            r.choice(["partner", "guest", "staff"]),
            r.randint(base - 3, base + 4),
            *r.choices([0, 1], k=3),
        ]
        for i in range(101, 114)
    ]

    def rule(role, days, flag, note, permit):
        if flag:
            return "拒"
        if role == "staff" and permit:
            return "准"
        if days > base and not (role == "partner" and note):
            return "拒"
        if role == "guest" and not (permit and note):
            return "审"
        if not permit:
            return "审"
        return "准"

    yield _case(
        "lab_policy",
        "language",
        "英文规则与中文补充条款",
        f"Apply the FIRST matching rule. (1) If days exceeds {base}, reject unless the person is a partner with a note; in that exception continue to (2). "
        "(2) Refer guests for review unless they have both permit and note. (3) Without a permit, refer for review. (4) Otherwise approve. "
        "中文补充优先于以上规则：flag=1 一律拒绝；其余持证员工 staff 一律批准。"
        f"下列每行字段为 ID、role、days、flag、note、permit，1 表示有。{rows}。"
        "只输出一个连续字符串，按行顺序每人一个汉字，拒绝用拒，批准用准，转审用审。",
        "".join(rule(*row[1:]) for row in rows),
        6144,
    )

    # Attribution in nested forwarding. Names permute; the question gives deterministic reference rules.
    people = r.sample(["林", "孟", "钟", "朱", "陈", "李", "黄"], 7)
    sender = r.choice(people)
    reader = r.choice([p for p in people if p != sender])
    subject, recipient = sender, reader
    original = (sender, reader)
    tasks = []
    answers = []
    for day in range(1, 10):
        x, y = r.sample(["我", "你", "上位发件人", "上位收件人", *people], 2)
        if day in (3, 5, 7, 9) and x in people and y in people:
            x = r.choice(["我", "你", "上位发件人", "上位收件人"])
        mapping = {"我": sender, "你": reader, "上位发件人": subject, "上位收件人": recipient}
        code = "N" + str(r.randint(101, 998))
        tasks.append(f"{day}：{x} 转给 {y}，主题 {code}")
        subject, recipient = sender, reader
        sender, reader = mapping.get(x, x), mapping.get(y, y)
        if day in [3, 5, 7, 9]:
            answers.append(sender + reader)
    yield _case(
        "lab_quote",
        "language",
        "多层转述与代词指向",
        f"最外层原信是 {original[0]} 发给 {original[1]}。初始上位信也按原信算。"
        "逐行在当前信里解析：我、你分别指当前信发件人、收件人；上位发件人、上位收件人指再上一封的对应人员。"
        "显式姓名始终指本人。每行左右称谓均在同一个旧视角下解释。该行解析出的两人按发出、收到的角色形成下一封信，原当前信成为上位信。允许自己发给自己。"
        "按第 3、5、7、9 行顺序输出这四行分别形成的新信的发件人加收件人姓名（每项两个汉字）的字符串数组。\n"
        + "\n".join(tasks),
        answers,
        6144,
    )


def science_cases(seed):
    r = rng(seed, "physical")
    # Exact mixture transfer; fixed-volume reservoirs exchange simultaneously.
    volumes = [r.randint(3, 7) for _ in range(3)]
    amounts = [F(v * f, 10) for v, f in zip(volumes, [1, 4, 9])]
    reps = r.randint(3, 5)
    for _ in range(reps):
        share = [x / v for x, v in zip(amounts, volumes)]
        amounts = [a - outgoing + share[i - 1] for i, (a, outgoing) in enumerate(zip(amounts, share))]
    yield _case(
        "lab_mix",
        "science",
        "同步转移与守恒",
        f"三个容积分别为 {volumes} 升的满罐 A、B、C 初始有色液体体积占比分别为 1/10、4/10、9/10。"
        f"每轮从每罐充分混合后的液体中先各取出 1 升，再同时按 A 到 B、B 到 C、C 到 A 转入，混匀。体积可加。做 {reps} 轮。"
        "按 A、B、C 顺序输出最终有色液体体积占比的数组，每个比例为最简 [分子,正分母]。",
        [frac(a / v) for a, v in zip(amounts, volumes)],
        8192,
    )

    # Find all affine calibrations with sparse corruption by voting.
    a, b, c = r.randint(-6, 8), r.randint(-8, 7), r.randint(5, 21)
    coords = r.sample(list(product(range(-4, 6), repeat=2)), 12)
    bad = set(r.sample(range(12), 2))
    rows = [
        [x, y, a * x + b * y + c + (r.choice([3, -4, 7]) if i in bad else 0)]
        for i, (x, y) in enumerate(coords)
    ]
    candidates = [
        (u, v, w)
        for u in range(-6, 9)
        for v in range(-8, 8)
        for w, t in Counter(z - u * x - v * y for x, y, z in rows).items()
        if 5 <= w <= 21 and t == 10
    ]
    valid = sorted(map(list, candidates))
    yield _case(
        "lab_calib",
        "science",
        "有坏点的二维仪表标定",
        f"仪表的真实读数 z = a*x + b*y + c，三个参数都是整数，范围分别为 [-6,8]、[-8,7]、[5,21]。"
        f"以下测量中恰好两条 z 值错误，其余绝对准确。数据为 [x,y,z] 列表 {rows}。"
        "返回一切可能的 [a,b,c] 组成的数组，按字典序升序。",
        valid,
        6144,
    )

    mass = r.sample(range(1, 8), 4)
    vel = [r.randint(2, 6), r.randint(-2, 1), r.randint(-1, 3), r.randint(-7, -3)]
    pos = [0, r.randint(4, 8), r.randint(12, 17), r.randint(20, 28)]
    particles = [(str(i + 1), m, F(x), F(v)) for i, (m, x, v) in enumerate(zip(mass, pos, vel))]
    t = F(0)
    events = []
    while len(particles) > 1:
        times = [(q[2] - p[2]) / (p[3] - q[3]) for p, q in zip(particles, particles[1:]) if p[3] > q[3]]
        if not times:
            break
        step = min(times)
        t += step
        moved = [(name, m, x + v * step, v) for name, m, x, v in particles]
        particles = []
        for name, m, x, v in moved:
            if particles and particles[-1][2] == x:
                n0, m0, _, v0 = particles.pop()
                name, m, v = n0 + name, m + m0, (m * v + m0 * v0) / (m + m0)
            particles.append((name, m, x, v))
        events.append([frac(t), [p[0] for p in particles]])
    yield _case(
        "lab_collide",
        "science",
        "一维粘连碰撞事件序列",
        f"四个质点 1、2、3、4 沿数轴匀速运动，初始位置 {pos}，有符号速度 {vel}，质量 {mass}。"
        "同位置时瞬间合并，质量相加，速度按碰前质量加权，忽略外力。同一时刻发生的碰撞合并记录一次。"
        "输出直到永不再相遇为止的事件数组。每个事件是 [[绝对时间分子,正分母],全部现存团块的标签数组]。"
        "时间从初始起算，分数最简。标签按原编号从小到大拼成字符串，单个质点也用字符串。团块从左到右排列。",
        events,
        8192,
    )

    period, delta = r.choice(
        [(12, 4), (12, 6), (15, 5), (16, 8), (18, 6), (18, 9), (20, 5), (21, 7), (24, 8)]
    )
    k = r.randint(3, 6)
    offset = r.randrange(period)
    paths = [
        (a, b)
        for a in range(1, period)
        for b in range(period)
        if all((a * t + b) % period == (k * t + offset) % period for t in (0, delta, 2 * delta))
    ]
    yield _case(
        "lab_alias",
        "science",
        "离散采样与最小辨识时刻",
        f"圆盘有 {period} 个位置，整秒 t 指针位置为 (a*t+b) 对 {period} 取非负余数。a 是 1 至 {period - 1} 的整数，b 是 0 至 {period - 1} 的整数。"
        f"时刻 0、{delta}、{2 * delta} 的观测为 {[(k * t + offset) % period for t in (0, delta, 2 * delta)]}。"
        f"输出 candidates（所有可能 [a,b] 组成的数组，按字典序升序）和 next（严格晚于 {2 * delta} 的最早整数时刻，使这些候选的预测两两不同。仅有一个候选时填 -1）。",
        dict(
            candidates=list(map(list, paths)),
            next=next(
                (
                    t
                    for t in range(2 * delta + 1, 2 * delta + 1 + period)
                    if len({(a * t + b) % period for a, b in paths}) == len(paths)
                ),
                -1,
            )
            if len(paths) > 1
            else -1,
        ),
        4096,
    )


def build(seed):
    return [*data_cases(seed), *spatial_cases(seed), *language_cases(seed), *science_cases(seed)]
