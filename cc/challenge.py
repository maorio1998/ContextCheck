"""Versioned profiles for harder tasks. Keep all v1 cases and baselines immutable."""

from functools import lru_cache
from . import lab, logic, programming, operations

VERSION = "2.0.0"
NAMES = {"challenge": "进阶巡检", "expert": "高难综合", "robust": "三卷验证"}
CATEGORIES = {
    "math": "数学优化",
    "reasoning": "逻辑推理",
    "coding": "编程系统",
    "workflow": "任务规划",
    "context": "长文证据",
    "data": "数据分析",
    "science": "科学建模",
    "spatial": "空间推理",
    "language": "语言理解",
}
PICKS = (
    "lab_gloss",
    "logic_witnesses",
    "lab_strata",
    "prog_snapshot",
    "lab_cube",
    "logic_necklace",
    "ops_deploy",
    "lab_collide",
    "prog_sql",
    "ops_recall",
    "logic_worlds",
    "lab_pairs",
)


@lru_cache(maxsize=8)
def form(seed):
    items = [q for mod in (logic, programming, operations, lab) for q in mod.build(seed)]
    by_id = {q["id"]: q for q in items}
    if len(by_id) != 40 or set(x["category"] for x in items) != set(CATEGORIES):
        raise ValueError("高难题库结构发生变化")
    return [by_id[k] for k in PICKS] + [q for q in items if q["id"] not in PICKS]


def build(profile, seed):
    if profile not in NAMES:
        raise ValueError("未知评测档位")
    limit = len(PICKS) if profile == "challenge" else None
    return assemble(form, seed, repeat=profile == "robust", limit=limit)


def assemble(make_form, seed, *, repeat, limit=None):
    """Preserve template order and record the actual seed after duplicate retries."""
    out = []
    seen = set()
    for page in range(3 if repeat else 1):
        key = (seed + page) % 10000000
        for idx, case in enumerate(make_form(key)[:limit]):
            case_key = key
            for attempt in range(60):
                prompt = case["messages"][0]["content"]
                if prompt not in seen:
                    seen.add(prompt)
                    break
                case_key = (case_key + 3) % 10000000
                case = make_form(case_key)[idx]
            else:
                raise ValueError("无法生成不重复的变体")
            q = dict(case, template=case["id"], form=page + 1, case_seed=case_key)
            if repeat:
                q.update(id=f"{case['id']}.{page + 1}", title=f"{chr(65 + page)} · {case['title']}")
            out.append(q)
    return out


def breakdown(items, total, *, repeat=False):
    """Show denominator, misses and matched-variant performance, not just graded accuracy."""
    from collections import Counter, defaultdict

    grouped = defaultdict(list)
    pages = defaultdict(list)
    for item in items:
        grouped[item.get("template", item["case_id"])].append(item)
        pages[item.get("form", 1)].append(item)
    counts = Counter(item["status"] for item in items)
    info = dict(
        wrong=counts["fail"],
        truncated=counts["truncated"],
        empty=counts["empty"],
        errors=counts["error"],
        missing=total - len(items),
    )
    if repeat or len(pages) > 1 or total == 120:
        completed = [g for g in grouped.values() if len(g) == 3 and {q["form"] for q in g} == {1, 2, 3}]
        stable = sum(all(q["status"] == "pass" for q in g) for g in completed)
        mixed = sum(0 < sum(q["status"] == "pass" for q in g) < 3 for g in completed)
        info.update(
            stable=stable,
            mixed=mixed,
            complete_groups=len(completed),
            forms=[
                dict(passed=sum(q["status"] == "pass" for q in pages[i]), attempted=len(pages[i]))
                for i in [1, 2, 3]
            ],
        )
    return info
