"""Read local result exports for the homepage without importing them into the engine."""

import hashlib
import json
import stat
import threading
from pathlib import Path

from . import core, suite


MAX_BYTES = 32 * 1024 * 1024


def _item(case, record, seed, manual):
    case_seed = case.get("case_seed", seed)
    if (
        record.get("category", case["category"]) != case["category"]
        or record.get("case_seed", case_seed) != case_seed
    ):
        raise ValueError("题目与试卷不符")
    status = record.get("status")
    if manual and status in (None, "pass", "fail"):
        # Browser exports contain answer/pass, CLI exports may also contain status.
        # Never trust a manually supplied verdict or expected answer.
        text = record["answer"]
        if not isinstance(text, str):
            raise ValueError("回答格式不正确")
        status = "empty"
        if text.strip():
            status = "pass" if suite.grade(case, text)["pass"] else "fail"
    if status not in ("pass", "fail", "truncated", "empty", "error"):
        raise ValueError("未知答题状态")
    score = {"pass": 1, "fail": 0}.get(status)
    # Stored API text can be clipped after grading, so retain the original verdict.
    if not manual and record["score"] != score:
        raise ValueError("分数与答题状态不符")
    return dict(case_id=case["id"], category=case["category"], status=status, score=score)


def _summary(data):
    manual = "records" in data and data.get("source") == "manual"
    cfg = data if manual else data["config"]
    profile, version, seed = data["profile"], data["version"], cfg["seed"]
    if (
        profile not in core.LABELS
        or version != core.version(profile)
        or type(seed) is not int
        or not 0 <= seed <= 9_999_999
        or cfg.get("provider") == "demo"
        or data.get("state", "done" if manual else None) != "done"
    ):
        return None
    model = core.string(cfg["model"], 160, True)
    name = core.string(cfg.get("name", model), 160, True)
    effort = core.string(cfg.get("effort", ""), 10)
    multiplier = None if manual else core.number(cfg.get("multiplier", 1), 1, 4)
    temperature = cfg.get("temperature")
    if temperature is not None:
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            return None
        temperature = float(temperature)
    ended = data.get("ended")
    if ended is not None and (type(ended) is not int or not 0 < ended < 10**11):
        return None
    if manual:
        records = data["records"]
        if not isinstance(records, dict):
            return None
    else:
        if cfg["provider"] not in core.PROTOCOLS or not isinstance(data["items"], list):
            return None
        records = {r["case_id"]: r for r in data["items"]}
        if len(records) != len(data["items"]):
            return None
    if not records:
        return None
    cases = {q["id"]: q for q in core.cases(profile, seed)}
    if not manual and data["total"] != len(cases):
        return None
    items = [_item(cases[key], r, seed, manual) for key, r in records.items()]
    summary = core.summarize(items, len(cases))
    result = dict(
        profile=profile, version=version, seed=seed, name=name, model=model, effort=effort,
        multiplier=multiplier, temperature=temperature, origin="manual" if manual else "api",
    )
    # Keep selection stable across file renames and re-runs, even for identical display names.
    settings = ("provider", "timeout", "stream", "token_param", "output_limit")
    extra = [cfg.get(k) for k in settings]
    if any(isinstance(v, (dict, list)) for v in extra):
        return None
    key = hashlib.sha256(core.encode([result, extra]).encode("utf8")).hexdigest()
    exported_id = data.get("id")
    if manual or type(exported_id) is not int or not 1 <= exported_id <= 2**53:
        exported_id = None
    return dict(
        result, key=key, exported_id=exported_id, ended=ended, total=len(cases),
        ranking_score=core.ranking_score(summary, len(cases)),
        **{k: summary[k] for k in ("counted", "passed", "score", "categories", "breakdown")},
    )


def _read(path):
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) <= MAX_BYTES:
            return _summary(json.loads(raw, object_pairs_hook=suite._unique_keys))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        pass
    return None


def _files(root):
    """Check only *.json and */run.json, without following symlinks."""
    try:
        paths = [] if root.is_symlink() else sorted(root.iterdir())
    except OSError:
        return
    for path in paths:
        try:
            if path.is_symlink():
                continue
            if path.is_dir():
                path = path / "run.json"
            elif path.suffix != ".json":
                continue
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_BYTES:
                continue
            yield path, info
        except OSError:
            continue


class ExportReader:
    """Keep only current files' summaries, even when multiple clients poll the same engine."""

    def __init__(self, directory):
        self.root = Path(directory)
        self._lock = threading.Lock()
        self._cache = {}

    def load(self) -> list[dict]:
        best, current = {}, {}
        with self._lock:
            for path, info in _files(self.root):
                stamp = (path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                try:
                    row = self._cache[stamp] if stamp in self._cache else _read(path)
                except OSError:
                    continue
                current[stamp] = row  # Cache misses for unrelated JSON files, too.
                if row:
                    key = row["key"]
                    order = (row["ranking_score"] is not None, row["ended"] or info.st_mtime, info.st_mtime_ns)
                    if key not in best or order > best[key][0]:
                        best[key] = order, row
            self._cache = current
        return [dict(row) for _, row in best.values()]
