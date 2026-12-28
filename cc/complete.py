"""Version 3 combines every distinct published task with Prism and Horizon."""

from functools import lru_cache

from . import challenge, horizon, prism, suite

VERSION = "3.0.0"
NAMES = {"complete": "全题库", "repeat": "三卷复测"}
CATEGORIES = {**suite.CATEGORIES, **challenge.CATEGORIES}
SIZE = 81


@lru_cache(maxsize=6)
def form(seed):
    # full includes monitor/quick and the v2 form already includes challenge.
    # Keep the four longest stress levels last so a context limit cannot
    # interrupt the other tasks. The same source tasks keep their own RNGs.
    items = (
        suite.build("full", seed)
        + challenge.form(seed)
        + prism.build(seed)
        + horizon.build(seed)
        + suite.build("stress", seed)
    )
    if (
        len(items) != SIZE
        or len({q["id"] for q in items}) != SIZE
        or {q["category"] for q in items} != set(CATEGORIES)
    ):
        raise ValueError("全题库的题数、编号或类别发生变化")
    return items


def build(profile, seed):
    if profile not in NAMES:
        raise ValueError("未知试卷")
    if type(seed) is not int or not 0 <= seed < 10_000_000:
        raise ValueError("题目种子应为 0 到 9999999 的整数")
    return challenge.assemble(form, seed, repeat=profile == "repeat")
