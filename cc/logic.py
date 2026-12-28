"""Eight closed-form or finitely verifiable challenges. Only the user text goes to the model."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb
from random import Random


def _posterior(r):
    # Event likelihoods are hypergeometric; the fourth draw is from the same depleted urn.
    urns = []
    for weight in r.sample(range(1, 7), 3):
        red = r.randint(3, 7)
        urns.append((weight, red, r.randint(3, 6)))
    evidence = joint = Fraction()
    for w, red, blue in urns:
        for k in (1, 2):
            n = red + blue
            mass = w * Fraction(comb(red, k) * comb(blue, 3 - k), comb(n, 3))
            evidence += mass
            joint += mass * Fraction(red - k, n - 3)
    answer = joint / evidence
    prompt = (
        "有三只袋子，每行给出选袋权重、红球数、蓝球数。选袋概率与权重成正比。\n"
        + "\n".join(f"{w} {a} {b}" for w, a, b in urns)
        + "\n只选一次袋子。在袋中每次等概率抽一个球，不放回。已知前三球中两种颜色都出现过，"
        "不知道其具体数量和顺序。第四个球为红色的条件概率是多少？"
        "输出 JSON 数组 [分子,分母]，用最简分数，分母取正。"
    )
    return prompt, [answer.numerator, answer.denominator]


def _witnesses(r):
    labels = "ABCDEFGH"
    total = r.choice([3, 4, 5])
    candidates = list(combinations(labels, total))
    truth = r.choice(candidates)
    # Make each claim agree with the chosen truth assignment, then test uniqueness.
    for _ in range(100):
        facts = []
        for speaker in labels:
            people = "".join(sorted(r.sample(labels.replace(speaker, ""), 3)))
            n = sum(p in truth for p in people)
            if speaker not in truth:
                n = r.choice([v for v in range(4) if v != n])
            facts.append((speaker, people, n))
        solutions = [
            choice
            for choice in candidates
            if all((s in choice) == (sum(p in choice for p in group) == n) for s, group, n in facts)
        ]
        if len(solutions) == 1:
            break
    else:
        raise RuntimeError("Could not generate a unique set of statements")
    r.shuffle(facts)
    prompt = (
        f"八人 A 到 H 各说一句，其中恰好 {total} 人只说真话，其余只说假话。"
        "每行依次给出发言人、他提到的三个人、他断言这三人中说真话的人数。\n"
        + "\n".join(f"{speaker} {group} {n}" for speaker, group, n in facts)
        + "\n求说真话的所有人。只输出按字母升序拼接的姓名，不加空格或标点。"
    )
    return prompt, "".join(truth)


def _necklace(r):
    counts = r.choice([(4, 3, 3), (4, 4, 3), (4, 4, 4), (5, 4, 3), (5, 4, 4)])
    n = sum(counts)
    # Enumerate necklaces by canonical representatives; tests independently use fixed-point counts.
    rotations, bracelets = set(), set()

    def place(prefix, left):
        if len(prefix) == n:
            if prefix[-1] != prefix[0]:
                turns = [prefix[i:] + prefix[:i] for i in range(n)]
                rotations.add(min(turns))
                bracelets.add(min(min(turns), min(t[::-1] for t in turns)))
            return
        for color, available in enumerate(left):
            if available and (not prefix or prefix[-1] != color):
                left[color] -= 1
                place(prefix + (color,), left)
                left[color] += 1

    place((), list(counts))
    prompt = (
        f"用红、蓝、绿珠分别 {counts[0]}、{counts[1]}、{counts[2]} 颗，全部穿成一个闭环。"
        "同色珠不可区分，相邻珠不同色，也包括首尾。不能互换颜色名称。"
        "分别求两种计数，先只把旋转后相同的环视为一种，再把旋转或翻面后相同的环视为一种。"
        "返回 JSON 数组 [仅旋转的种数,允许翻面的种数]。"
    )
    return prompt, [len(rotations), len(bracelets)]


def _route(r):
    board = [[r.randint(2, 9) for _ in range(5)] for _ in range(5)]
    fee, limit = r.randint(1, 3), r.choice([3, 4, 5])

    @lru_cache(None)
    def solve(y, x, direction, turns, used):
        if x == y == 4:
            return (0, 1, "", 0) if used else None
        options = []
        for step, dy, dx in (("D", 1, 0), ("R", 0, 1)):
            turn = int(bool(direction) and direction != step)
            if y + dy > 4 or x + dx > 4 or turns + turn > limit:
                continue
            for coupon in range(2 - used):
                tail = solve(y + dy, x + dx, step, turns + turn, used + coupon)
                if not tail:
                    continue
                price = board[y + dy][x + dx]
                price = (price + 1) // 2 if coupon else price
                options.append(
                    (
                        tail[0] + price + turn * fee,
                        tail[1],
                        step + tail[2],
                        x + y + 1 if coupon else tail[3],
                    )
                )
        if not options:
            return None
        minimum = min(t[0] for t in options)
        winners = [t for t in options if t[0] == minimum]
        path, when = min((t[2], t[3]) for t in winners)
        return minimum, sum(t[1] for t in winners), path, when

    cost, ways, path, at = solve(0, 0, "", 0, 0)
    prompt = (
        "从 5×5 网格左上角走到右下角，每步向下 D 或向右 R。起点免费，每次付进入格的标价。\n"
        + "\n".join(" ".join(map(str, row)) for row in board)
        + f"\n第一步不计转弯。之后每次方向改变另付 {fee}，最多允许 {limit} 次转弯。"
        "必须恰好在一步用折扣券，把该步进入格的标价减半并向上取整，不减转弯费。"
        "统计达到最低总费用的方案总数，路线或用券步号不同均视为不同方案。"
        "输出 JSON 对象，cost 为最低费用，ways 为最优方案数，path 为最优路线中字典序最小的八个字母拼成的字符串（D<R），"
        "at 为此路线在达到最低费用时最早的用券步号，从 1 起。"
    )
    return prompt, dict(cost=cost, ways=ways, path=path, at=at)


def _worlds(r):
    choices = list(product(range(1, 7), repeat=3))
    for _ in range(1000):
        worlds = r.sample(choices, 12)
        a, b, c = [Counter(w[i] for w in worlds) for i in range(3)]
        after_a = [w for w in worlds if a[w[0]] > 1]
        ruled_out = {w[1] for w in worlds if a[w[0]] == 1}
        after_b = [w for w in after_a if w[1] not in ruled_out and b[w[1]] > 1]
        c_now = Counter(w[2] for w in after_b)
        after_c = [w for w in after_b if c[w[2]] > 1 and c_now[w[2]] == 1]
        a_now = Counter(w[0] for w in after_c)
        final = [w for w in after_c if a_now[w[0]] == 1]
        if len(final) == 1 and 12 > len(after_a) > len(after_b) > len(after_c) > 2:
            break
    else:
        raise RuntimeError("Could not generate a unique public announcement puzzle")
    prompt = (
        "以下 12 个三元组中恰有一个被选中。甲只看到第一列数字，乙只看到第二列，丙只看到第三列。"
        "三人都知道完整列表、可见规则和彼此会正确推理且诚实，这些也是公共知识。\n"
        + "\n".join(" ".join(map(str, w)) for w in worlds)
        + "\n以下对话依次公开，知道均指能唯一确定整个三元组。发言顺序固定，除发言内容外没有其他线索。\n"
        "甲说，我现在不知道。\n"
        "乙说，在甲开口前我就能确定甲当时不知道。我现在仍不知道。\n"
        "丙说，最初我不知道，听完甲乙两句话后我现在知道了。\n"
        "甲说，我现在也知道了。\n"
        "输出 JSON 对象，counts 是四句话后依次剩余的公共候选个数数组，world 是最终三元组的三个数字组成的数组。"
    )
    return prompt, dict(
        counts=[len(group) for group in [after_a, after_b, after_c, final]],
        world=list(final[0]),
    )


def _stopping(r):
    red, black = r.randint(4, 6), r.randint(4, 6)
    gain, loss = r.randint(2, 4), r.randint(3, 5)

    @lru_cache(None)
    def value(a, b, insured):
        if not a + b:
            return Fraction()
        options = [Fraction()]
        for protect in range(insured + 1):
            bank = Fraction()
            if a:
                bank += a * (gain + value(a - 1, b, insured - protect))
            if b:
                bank += b * ((0 if protect else -loss) + value(a, b - 1, insured - protect))
            options.append(bank / (a + b))
        return max(options)

    values = [value(red, black, j) for j in (0, 1)]
    prompt = (
        f"一副随机洗匀的牌有 {red} 张红牌、{black} 张黑牌。初始收益 0。逐张不放回地翻开，"
        f"红牌得 {gain} 分，黑牌扣 {loss} 分。每次翻牌前可永久停止并结算已有收益，也可以一开始就停。"
        "翻完自动结算，允许负分。你知道已见的牌，可以根据剩余红黑牌数量改变选择。"
        "另一个版本有一张免费的一次性保护券，须在翻下一张前决定是否使用。用券时若翻到黑牌本次不扣分，"
        "红牌正常得分，无论颜色券都消耗。也可以一直不用。两个版本中都以最大化期望最终收益为目标。"
        "返回 JSON 对象，plain 是无券最优期望，protected 是有券最优期望。"
        "每个值均用最简整数数组 [分子,分母] 表示，分母为正。"
    )
    return prompt, {k: [v.numerator, v.denominator] for k, v in zip(["plain", "protected"], values)}


def _game(r):
    cards = r.sample([v for v in range(-9, 12) if v], 9)

    @lru_cache(None)
    def score(i, j, own, theirs):
        if i == j:
            return 0, ()
        choices = []
        for side in ("L", "R"):
            for n in range(1, min(j - i, 1 + own) + 1):
                a, b = (i + n, j) if side == "L" else (i, j - n)
                gain = sum(cards[i:a]) + sum(cards[b:j])
                opposite, seq = score(a, b, theirs, own - (n == 2))
                choices.append((opposite - gain, (f"{side}{n}",) + seq))
        neg, sequence = min(choices)
        return -neg, sequence

    delta, moves = score(0, len(cards), 1, 1)
    prompt = (
        f"从左到右公开的牌为 {cards}。甲先手，和乙交替行动，每人初始 0 分。"
        "每次必须从某一端拿一张牌，或消耗自己的双拿机会从同一端连续拿两张，拿到的所有牌面值都加到自己的分数。"
        "每人独立拥有一次双拿机会，牌不足两张时不可双拿。直到拿光，不能跳过。"
        "双方均最大化自己的最终分数减对方最终分数；若多个当前动作达到同一最优分差，则按 L1、L2、R1、R2 的先后优先选取。"
        "L/R 分别代表左端和右端，数字为张数，即使剩下的牌全拿也沿用此优先级。"
        "返回 JSON 对象，margin 为最终甲分减乙分，moves 为双方全部动作按时间顺序组成的字符串数组。"
    )
    return prompt, dict(margin=delta, moves=list(moves))


def _flow(r):
    rows = {k: (r.randint(1, 7), r.randint(1, 7), r.randint(9, 24), r.randint(1, 4)) for k in "ABCDEF"}
    a, b, c, d = r.sample(list(rows), 4)
    proposals = []
    for order in permutations(rows):
        if order.index(a) > order.index(b) or order.index(c) > order.index(d):
            continue
        first = second = penalty = 0
        for key in order:
            x, y, due, weight = rows[key]
            first += x
            second = max(first, second) + y
            penalty += max(0, second - due) * weight
        proposals.append((penalty, second, "".join(order)))
    penalty, finish, order = min(proposals)
    ways = sum(p[:2] == (penalty, finish) for p in proposals)
    prompt = (
        "六个作业都在时刻 0 就绪，均须先上机器一再上机器二。两台机器按同一个作业排列加工，"
        "各自同时最多处理一个作业，不抢占。机器一全程连续工作，机器二按顺序尽早开工，允许作业在两机之间等待。\n"
        "每行依次为作业名、机器一时长、机器二时长、交期、权重。\n"
        + "\n".join(k + " " + " ".join(map(str, vals)) for k, vals in rows.items())
        + f"\n顺序须满足 {a} 在 {b} 前、{c} 在 {d} 前，均不要求相邻。"
        "每项罚分为权重乘以 max(0, 机器二完工时刻减交期)。"
        "优先最小化总罚分，在此前提下最小化机器二最后完工时刻。"
        "返回 JSON 对象，penalty 为最小总罚分，finish 为次级最优的最后完工时刻，"
        "ways 为同时达到两项目标的排列数，order 为其中字典序最小的六字母排列字符串。"
    )
    return prompt, dict(penalty=penalty, finish=finish, ways=ways, order=order)


TASKS = (
    ("posterior", "math", "带缺失观测的条件概率", _posterior, 4096),
    ("witnesses", "reasoning", "八人口供相互约束", _witnesses, 4096),
    ("necklace", "math", "环形着色与翻面等价", _necklace, 6144),
    ("route", "reasoning", "限转弯路径与用券时机", _route, 6144),
    ("worlds", "reasoning", "四轮公共知识消元", _worlds, 8192),
    ("stopping", "math", "有限牌堆最优停止", _stopping, 8192),
    ("game", "reasoning", "双人博弈与最优行动序列", _game, 8192),
    ("flow", "math", "双机调度与分层优化", _flow, 12288),
)


def build(seed=42):
    from .suite import _case

    result = []
    for key, category, title, generate, budget in TASKS:
        prompt, expected = generate(Random(f"logic/1/{seed}/{key}"))
        result.append(_case("logic_" + key, category, title, prompt, expected, budget))
    return result
