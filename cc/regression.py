"""Explainable canary checks on a single, chronologically ordered cohort.

The caller groups by model configuration, test version, profile and seed.
Include the beginning of the cohort so a lasting regression cannot become
normal just by sliding the history window forward.
"""

from math import isfinite
from statistics import median

MIN_RUNS = 3
MAX_RUNS = 5


def _number(x):
    return type(x) in (float, int) and isfinite(x)


def _signature(run):
    return sorted(r.get("case_id") or "" for r in run.get("results") or [])


def _problems(run, signature):
    rows = run.get("results") or []
    states = [r.get("status") for r in rows]
    problems = {s for s in ("error", "truncated", "empty") if s in states}
    if problems:
        return problems
    score = run.get("score")
    if (
        not rows
        or not signature
        or not signature[0]
        or len(set(signature)) != len(signature)
        or _signature(run) != signature
        or any(s not in ("pass", "fail") for s in states)
        or not _number(score)
        or not 0 <= score <= 100
    ):
        return {"missing"}
    return set()


def _latency(run):
    t = run.get("latency_ms")
    return t if _number(t) and t > 0 else None


def _reference(runs):
    if len(runs) < MIN_RUNS:
        return None, None, None
    scores = [r["score"] for r in runs]
    center = median(scores)
    mad = median(abs(s - center) for s in scores)
    times = [t for t in map(_latency, runs) if t is not None]
    return center, max(10, 2 * mad), median(times) if len(times) >= MIN_RUNS else None


def _signals(run, signature, ref):
    score, threshold, latency = ref
    signals = _problems(run, signature)
    if signals or score is None:
        return signals
    if score - run["score"] >= threshold:
        signals.add("score")
    elapsed = _latency(run)
    if latency and elapsed and elapsed >= max(2 * latency, latency + 1000):
        signals.add("latency")
    return signals


def analyze(current: dict, history: list) -> dict:
    """Analyze one completed run. History excludes current, oldest first."""
    signature = _signature(current)
    anchors = []
    previous = set()
    for index, run in enumerate(history):
        previous = _signals(run, signature, _reference(anchors))
        if not previous and len(anchors) < MAX_RUNS:
            anchors.append(run)
        if len(anchors) == MAX_RUNS and index < len(history) - 1:
            previous = _signals(history[-1], signature, _reference(anchors))
            break

    center, threshold, latency = ref = _reference(anchors)
    signals = _signals(current, signature, ref)
    repeated = signals & previous
    comparable = not (signals & {"error", "truncated", "empty", "missing"})
    result = {
        "baseline_n": len(anchors),
        "baseline_score": round(center, 2) if center is not None else None,
        "baseline_latency_ms": latency,
        "delta": round(current["score"] - center, 2) if comparable and center is not None else None,
        "score_threshold": round(threshold, 2) if threshold is not None else None,
        "signals": sorted(signals),
        "repeated": sorted(repeated),
    }

    def finish(level, title, detail):
        return dict(result, level=level, title=title, detail=detail)

    if "missing" in signals:
        return finish("learning", "数据不足", "缺少有效得分或题目记录不完整，本轮不参与比较。")

    if not comparable:
        states = [r["status"] for r in current["results"] if r.get("status")]
        labels = {"error": "请求失败", "truncated": "生成截断", "empty": "正文为空"}
        detail = "，".join(f"{states.count(s)} 题{label}" for s, label in labels.items() if s in signals)
        detail += "。本轮不参与能力比较。"
        if "error" in signals:
            return finish("error", "服务请求异常", detail)
        if repeated:
            symptom = "生成截断" if "truncated" in repeated else "正文为空"
            return finish("alert", f"连续两轮{symptom}", detail)
        return finish("watch", "输出不完整", detail)

    if center is None:
        return finish(
            "learning",
            "建立基线中",
            f"已有 {len(anchors) + 1} 轮有效结果，积累 {MIN_RUNS} 轮后从下一轮开始比较。",
        )

    notes = []
    if "score" in signals:
        notes.append(
            f"得分比基线低 {abs(result['delta']):g} 个百分点，观察阈值为 {result['score_threshold']:g} 个百分点。"
        )
    if "latency" in signals:
        notes.append(f"本轮中位延迟 {_latency(current):.0f} ms，基线为 {latency:.0f} ms。")
    if repeated:
        title = {"score": "得分偏低", "latency": "延迟偏高"}
        issue = "、".join(title[k] for k in ("score", "latency") if k in repeated)
        return finish("alert", f"连续两轮{issue}", "".join(notes) + "请核对逐题结果和服务状态。")
    if signals:
        title = "得分下降" if "score" in signals else "延迟升高"
        return finish("watch", title, "".join(notes) + "下一轮同类异常持续才告警。")
    detail = f"得分未触发 {result['score_threshold']:g} 个百分点的回落阈值。"
    if not latency or not _latency(current):
        detail += "计时样本不足，未比较延迟。"
    return finish("ok", "未发现明显回落", detail)
