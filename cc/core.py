"""Single-worker evaluation engine. No network or persistent writes at import time."""

import functools
import json
import os
import re
import sqlite3
import statistics
import threading
import time
import traceback
from pathlib import Path

from . import suite, regression, providers, challenge, complete

LABELS = {
    **complete.NAMES,
    **challenge.NAMES,
    "monitor": "基础巡检",
    "quick": "基础快测",
    "full": "基础综合",
    "stress": "长文压力",
}
SCHEDULED = ("monitor", "quick", "full", "challenge", "expert")
RECENT_RUNS = 250


def version(profile):
    if profile in complete.NAMES:
        return complete.VERSION
    return challenge.VERSION if profile in challenge.NAMES else suite.VERSION


def dimensions(profile):
    if profile in complete.NAMES:
        return complete.CATEGORIES
    return challenge.CATEGORIES if profile in challenge.NAMES else suite.CATEGORIES


PROTOCOLS = ("openai", "responses", "anthropic", "gemini", "demo")
SCHEMA = """
CREATE TABLE IF NOT EXISTS models(
 id INTEGER PRIMARY KEY, cfg TEXT NOT NULL, epoch INTEGER NOT NULL DEFAULT 1,
 monitor_profile TEXT NOT NULL DEFAULT 'monitor', interval_min INTEGER NOT NULL DEFAULT 0, next_at INTEGER, archived INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS runs(
 id INTEGER PRIMARY KEY, model_id INTEGER NOT NULL REFERENCES models(id), epoch INTEGER NOT NULL,
 profile TEXT NOT NULL, version TEXT NOT NULL, snapshot TEXT NOT NULL, source TEXT NOT NULL,
 state TEXT NOT NULL, created INTEGER NOT NULL, started INTEGER, ended INTEGER, total INTEGER NOT NULL,
 progress INTEGER NOT NULL DEFAULT 0, active_case TEXT, stop INTEGER DEFAULT 0,
 summary TEXT NOT NULL DEFAULT '{}', analysis TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS cohort ON runs(model_id,epoch,profile,version,state);
CREATE TABLE IF NOT EXISTS items(
 run_id INTEGER NOT NULL REFERENCES runs(id), idx INTEGER NOT NULL, data TEXT NOT NULL,
 PRIMARY KEY(run_id,idx));
"""


def now():
    return int(time.time())


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@functools.lru_cache(maxsize=12)
def cases(profile, seed):
    if profile not in LABELS:
        raise ValueError("请选择有效评测档位")
    return suite.build(profile, seed)


@functools.lru_cache(maxsize=4)
def catalog(seed=42):
    return {
        key: dict(
            name=name,
            count=len(group),
            counts={
                k: sum(c["category"] == k for c in group) for k in sorted({q["category"] for q in group})
            },
            version=version(key),
            dimensions=dimensions(key),
            scheduled=key in SCHEDULED,
            chars=sum(chars(c) for c in group),
            max_chars=max(chars(c) for c in group),
            budget=sum(c["max_tokens"] for c in group),
        )
        for key, name in LABELS.items()
        for group in [cases(key, seed)]
    }


def chars(case):
    return sum(len(m["content"]) for m in case["messages"])


def number(raw, low, high):
    if type(raw) not in (int, str) or not str(raw).isdigit() or not low <= int(raw) <= high:
        raise ValueError(f"请输入 {low} 到 {high} 之间的整数")
    return int(raw)


def string(raw, maxlen=120, required=False):
    if (
        not isinstance(raw, str)
        or len(raw) > maxlen
        or (required and not raw.strip())
        or any(ord(c) < 32 for c in raw)
    ):
        raise ValueError("请检查必填项、文本长度及换行符")
    return raw.strip()


def config(raw, old, previous_key):
    provider = string(raw.get("provider", "openai"))
    if provider not in PROTOCOLS:
        raise ValueError("请选择支持的接口类型")
    cfg = dict(
        multiplier=number(raw.get("multiplier", 1), 1, 4),
        provider=provider,
        name=string(raw.get("name", ""), 60, True),
        model=string(raw.get("model", ""), 160, True),
        timeout=number(raw.get("timeout", 120), 5, 900),
        seed=number(raw.get("seed", 42), 0, 9999999),
        token_param=raw.get("token_param", "max_tokens"),
        stream=provider == "openai" and raw.get("stream", True) is True,
        temperature=raw.get("temperature"),
        effort=string(raw.get("effort", ""), 10),
        key_env=string(raw.get("key_env", ""), 80),
    )
    if cfg["token_param"] not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("生成上限字段不正确")
    if cfg["effort"] not in ("", "low", "medium", "high", "xhigh") or (
        cfg["effort"] and provider not in ("openai", "responses", "anthropic")
    ):
        raise ValueError("该协议或推理强度无效")
    t = cfg["temperature"]
    if t is not None and (type(t) not in (int, float) or not 0 <= t <= 2):
        raise ValueError("温度需在 0 到 2 之间，或留空")
    if cfg["key_env"] and not re.fullmatch(r"[A-Z][A-Z0-9_]*_API_KEY", cfg["key_env"]):
        raise ValueError("环境变量名称须为大写，例如 MODEL_API_KEY")
    cfg["base_url"] = (
        providers.validate_base_url(string(raw.get("base_url", ""), 512, True))
        if provider != "demo"
        else ""
    )
    key = string(raw.get("api_key", ""), 2048)
    keep = not key and not cfg["key_env"] and old.get("temporary") and not raw.get("clear_key")
    if keep and old["base_url"] != cfg["base_url"]:
        raise ValueError("更换地址时，请重新输入密钥或选择清除临时密钥")
    if key and cfg["key_env"]:
        raise ValueError("临时密钥和环境变量只能选一种")
    if provider == "demo" and (key or cfg["key_env"] or keep):
        raise ValueError("离线演示无需密钥")
    cfg["temporary"] = bool(key or keep)
    return cfg, previous_key if keep else key


def median(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return round(statistics.median(values)) if values else None


def summarize(items, total, profile=None):
    valid = [r for r in items if r["status"] in ("pass", "fail")]

    def score(group):
        return round(100 * sum(r["score"] for r in group) / len(group), 2) if group else None

    def tokens(key):
        values = [r[key] for r in items if r.get(key) is not None]
        return sum(values) if values else None

    groups = {}
    for row in items:
        groups.setdefault(row["category"], [])
        if row["score"] is not None:
            groups[row["category"]].append(row)
    return dict(
        score=score(valid),
        breakdown=challenge.breakdown(items, total, repeat=profile in ("robust", "repeat")),
        reported_models=sorted({row["reported_model"] for row in items if row.get("reported_model")}),
        counted=len(valid),
        passed=sum(i["status"] == "pass" for i in items),
        issues=len(items) - len(valid),
        skipped=total - len(items),
        latency_ms=median(valid, "latency_ms"),
        first_ms=median(valid, "first_ms"),
        prompt_tokens=tokens("prompt_tokens"),
        completion_tokens=tokens("completion_tokens"),
        cached_tokens=tokens("cached_tokens"),
        categories={
            k: dict(score=score(g), n=len(g), passed=sum(i["status"] == "pass" for i in g))
            for k, g in groups.items()
        },
        results=[
            {k: i.get(k) for k in ("case_id", "status", "score", "latency_ms", "error_kind")}
            for i in items
        ],
    )


def ranking_score(summary, total):
    """A budget cutoff is a failed attempt on the leaderboard, not a service failure."""
    truncated = summary.get("breakdown", {}).get("truncated", 0)
    if not total or summary.get("counted", 0) + truncated != total:
        return None
    return round(100 * summary["passed"] / total, 2)


def evaluate(cfg, case, index):
    row = dict(
        case_id=case["id"],
        template=case.get("template", case["id"]),
        form=case.get("form", 1),
        case_seed=case.get("case_seed", cfg.get("seed")),
        category=case["category"],
        title=case["title"],
        input_chars=chars(case),
        max_tokens=case["max_tokens"],
        expected=case["expected"],
        score=None,
        text="",
        error_kind=None,
    )
    start = time.monotonic()
    try:
        if (cfg.get("key_env") or cfg.get("temporary")) and not cfg.get("api_key"):
            raise providers.ProviderError("config", "密钥不可用，请重新配置。")
        if cfg["provider"] == "demo":
            # Deliberately include a wrong answer. Never mix demo measurements with live models.
            result = dict(
                text=suite.answer(case) if index % 4 != 2 else "DEMO-WRONG",
                finish_reason="stop",
                latency_ms=None,
                first_ms=None,
            )
        else:
            result = providers.call(cfg, case["messages"], case["max_tokens"])
        row.update(result)
        text = result["text"]
        reason = result["finish_reason"]
        if reason == "length":
            row.update(status="truncated", detail="达到生成上限，本题不计入能力分。")
        elif reason != "stop":
            row.update(
                status="error", error_kind=reason, detail="未正常结束，可能触发内容过滤或不支持的输出。"
            )
        elif not text.strip():
            row.update(status="empty", detail="接口已结束，但没有返回可见正文。")
        else:
            grade = suite.grade(case, text)
            row.update(
                status="pass" if grade["pass"] else "fail", score=grade["score"], detail=grade["detail"]
            )
        if len(text) > 24000:
            row.update(text=text[:24000], clipped=True)
    except providers.ProviderError as exc:
        row.update(
            status="error",
            error_kind=exc.kind,
            detail=str(exc),
            latency_ms=round((time.monotonic() - start) * 1000),
        )
    except Exception:
        row.update(status="error", error_kind="internal", detail="评测器内部错误，本题不计分。")
    return row


class Engine:
    def __init__(self, directory):
        from .score_exports import ExportReader

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.exports = ExportReader(path)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path / "context.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.keys = {}
        self._ranking_cache = {}
        self.done = threading.Event()
        self.wake = threading.Event()
        self.db.executescript("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;" + SCHEMA)
        with self.db:
            if "monitor_profile" not in {r[1] for r in self.db.execute("PRAGMA table_info(models)")}:
                self.db.execute(
                    "ALTER TABLE models ADD COLUMN monitor_profile TEXT NOT NULL DEFAULT 'monitor'"
                )
            self.db.execute(
                "UPDATE runs SET state='interrupted', ended=?, active_case=NULL "
                "WHERE state IN ('running','queued')",
                (now(),),
            )

    def one(self, statement, params=()):
        row = self.db.execute(statement, params).fetchone()
        if row is None:
            raise ValueError("找不到这条记录")
        return dict(row)

    def model(self, mid):
        row = self.one("SELECT * FROM models WHERE id=? AND archived=0", (mid,))
        cfg = json.loads(row.pop("cfg"))
        missing = bool(
            (cfg["temporary"] and not self.keys.get(mid))
            or (cfg["key_env"] and not os.environ.get(cfg["key_env"]))
        )
        cfg.setdefault("multiplier", 1)
        cfg.setdefault("effort", "")
        return dict(row, **cfg, missing=missing)

    def busy(self, mid):
        return self.db.execute(
            "SELECT id FROM runs WHERE model_id=? AND state IN ('queued','running')", (mid,)
        ).fetchone()

    def save(self, data):
        with self.lock, self.db:
            mid = number(data["id"], 1, 2**53) if data.get("id") else None
            if mid and self.busy(mid):
                raise ValueError("模型仍有任务，请先结束评测")
            old = (
                json.loads(self.one("SELECT cfg FROM models WHERE id=? AND archived=0", (mid,))["cfg"])
                if mid
                else {}
            )
            if mid:
                old.setdefault("multiplier", 1)
                old.setdefault("effort", "")
            cfg, key = config(data, old, self.keys.get(mid))
            if mid:
                changed = any(
                    cfg[k] != old.get(k) for k in cfg if k not in ("name", "temporary", "key_env")
                )
                self.db.execute(
                    "UPDATE models SET cfg=?,epoch=epoch+?, interval_min=CASE WHEN ? THEN 0 ELSE interval_min END,"
                    "next_at=CASE WHEN ? THEN NULL ELSE next_at END WHERE id=?",
                    (encode(cfg), changed, changed, changed, mid),
                )
            else:
                mid = self.db.execute("INSERT INTO models(cfg) VALUES(?)", (encode(cfg),)).lastrowid
            self.keys[mid] = key
            return self.model(mid)

    def update(self, mid, action, interval=0, profile="monitor"):
        with self.lock, self.db:
            model = self.model(mid)
            if action == "schedule":
                interval = number(interval, 0, 10080)
                if profile not in SCHEDULED:
                    raise ValueError("全题库、三卷复测、旧版三卷验证和长文压力仅支持手动运行")
                if interval and (interval < 5 or model["missing"] or model["provider"] == "demo"):
                    raise ValueError("巡检至少间隔 5 分钟，需可用的真实模型与密钥配置")
                self.db.execute(
                    "UPDATE models SET monitor_profile=?,interval_min=?,next_at=? WHERE id=?",
                    (profile, interval, now() + 60 * interval if interval else None, mid),
                )
                if not interval:
                    self.db.execute(
                        "UPDATE runs SET state='cancelled',ended=? WHERE model_id=? AND state='queued' AND source='timer'",
                        (now(), mid),
                    )
            elif self.busy(mid):
                raise ValueError("模型仍有任务，暂时无法修改")
            elif action == "archive":
                self.db.execute(
                    "UPDATE models SET archived=1, interval_min=0, next_at=NULL WHERE id=?", (mid,)
                )
                self.keys.pop(mid, None)
            elif action == "reset":
                self.db.execute("UPDATE models SET epoch=epoch+1 WHERE id=?", (mid,))
            else:
                raise ValueError("未知操作")
            return {"ok": True}

    def _enqueue(self, m, profile, source):
        if source == "timer" and profile not in SCHEDULED:
            raise ValueError("此试卷仅支持手动运行")
        if self.busy(m["id"]):
            raise ValueError("此模型已有任务正在运行或等待")
        if m["missing"]:
            raise ValueError("密钥未配置，请重新输入或检查环境变量")
        total = len(cases(profile, m["seed"]))
        snapshot = {
            k: m[k]
            for k in (
                "provider",
                "name",
                "model",
                "seed",
                "temperature",
                "stream",
                "timeout",
                "token_param",
                "effort",
                "multiplier",
            )
        }
        rid = self.db.execute(
            "INSERT INTO runs(model_id,epoch,profile,version,snapshot,source,state,created,total) "
            "VALUES(?,?,?,?,?,?,'queued',?,?)",
            (m["id"], m["epoch"], profile, version(profile), encode(snapshot), source, now(), total),
        ).lastrowid
        self.wake.set()
        return rid

    def enqueue(self, ids, profile, source="manual"):
        if not isinstance(profile, str):
            raise ValueError("无效档位")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 32:
            raise ValueError("请选择 1 至 32 个模型")
        with self.lock, self.db:
            models = [self.model(number(mid, 1, 2**53)) for mid in ids]
            if len({m["seed"] for m in models}) > 1:
                raise ValueError("对比前请将题目种子设为相同数值")
            return [self._enqueue(m, profile, source) for m in models]

    def schedule(self):
        with self.lock, self.db:
            current = now()
            for row in self.db.execute(
                "SELECT id FROM models WHERE interval_min>0 AND next_at<=? AND archived=0", (current,)
            ).fetchall():
                model = self.model(row[0])
                if model["missing"]:
                    continue
                if not self.busy(row[0]):
                    self._enqueue(model, model["monitor_profile"], "timer")
                self.db.execute(
                    "UPDATE models SET next_at=? WHERE id=?",
                    (current + 60 * model["interval_min"], row[0]),
                )

    def cancel(self, rid):
        with self.lock, self.db:
            self.db.execute(
                "UPDATE runs SET stop=1,ended=CASE WHEN state='queued' THEN ? ELSE ended END,"
                "state=CASE WHEN state='queued' THEN 'cancelled' ELSE state END "
                "WHERE id=? AND state IN ('queued','running')",
                (now(), rid),
            )
            return {"ok": True}

    def _finish(self, run, items, state):
        summary = summarize(items, run["total"], run["profile"])
        analysis = {}
        if state == "done":
            rows = self.db.execute(
                "SELECT id,summary FROM runs WHERE model_id=? AND epoch=? AND profile=? "
                "AND version=? AND state='done' ORDER BY id",
                (run["model_id"], run["epoch"], run["profile"], run["version"]),
            )
            past = [dict(json.loads(r["summary"]), id=r["id"]) for r in rows]
            analysis = regression.analyze(dict(summary, id=run["id"]), past)
            if summary["skipped"]:
                analysis["detail"] += f"已提前停止，剩余 {summary['skipped']} 题未调用。"
        self.db.execute(
            "UPDATE runs SET state=?,summary=?,analysis=?,active_case=NULL,ended=? WHERE id=?",
            (state, encode(summary), encode(analysis), now(), run["id"]),
        )

    def process(self):
        with self.lock, self.db:
            job = self.db.execute(
                "SELECT * FROM runs WHERE state='queued' ORDER BY id LIMIT 1"
            ).fetchone()
            if not job:
                return False
            run = dict(job)
            rid = run["id"]
            cfg = self.model(run["model_id"])
            cfg["api_key"] = (
                os.environ.get(cfg["key_env"]) if cfg["key_env"] else self.keys.get(cfg["id"])
            )
            self.db.execute("UPDATE runs SET started=?,state='running' WHERE id=?", (now(), rid))
        items = []
        try:
            for i, case in enumerate(cases(run["profile"], cfg["seed"])):
                with self.lock, self.db:
                    if (
                        self.done.is_set()
                        or self.one("SELECT stop FROM runs WHERE id=?", (rid,))["stop"]
                    ):
                        self._finish(run, items, "cancelled")
                        return True
                    self.db.execute("UPDATE runs SET active_case=? WHERE id=?", (case["title"], rid))
                result = evaluate(cfg, dict(case, max_tokens=case["max_tokens"] * cfg["multiplier"]), i)
                items.append(result)
                with self.lock, self.db:
                    self.db.execute("INSERT INTO items VALUES(?,?,?)", (rid, i, encode(result)))
                    self.db.execute("UPDATE runs SET progress=? WHERE id=?", (i + 1, rid))
                # Stop expensive repeated failures, but retain individual context-limit errors.
                if result["error_kind"] in ("auth", "rate_limit", "config") or (
                    len(items) >= 2
                    and all(r["error_kind"] in ("network", "timeout", "protocol") for r in items[-2:])
                ):
                    break
            with self.lock, self.db:
                stopped = self.one("SELECT stop FROM runs WHERE id=?", (rid,))["stop"]
                self._finish(run, items, "cancelled" if stopped else "done")
        except Exception:
            with self.lock, self.db:
                self.db.execute(
                    "UPDATE runs SET state='interrupted',ended=?, active_case=NULL WHERE id=?",
                    (now(), rid),
                )
            raise
        return True

    def worker(self):
        while not self.done.is_set():
            try:
                self.wake.clear()
                self.schedule()
                if self.process():
                    continue
            except Exception:
                traceback.print_exc()
            self.wake.wait(2)

    def start(self):
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()

    def close(self):
        self.done.set()
        self.wake.set()
        if hasattr(self, "thread"):
            self.thread.join(1)
            if self.thread.is_alive():
                return
        self.db.close()

    @staticmethod
    def unpack(record):
        run = dict(record)
        summary = json.loads(run.pop("summary"))
        summary.pop("results", None)
        cfg, notice = json.loads(run.pop("snapshot")), json.loads(run.pop("analysis"))
        # Derive this at read time so old records use the same ranking rule.
        # The persisted score and the regression baselines still use complete answers.
        summary["ranking_score"] = ranking_score(summary, run["total"]) if run["state"] == "done" else None
        return dict(run, **summary, config=cfg, notice=notice)

    def _ranking_history(self, models, runs):
        """Fill gaps in the recent window without scanning old failures on each poll."""
        if len(runs) < RECENT_RUNS:
            return []

        recent = {}
        for r in runs:
            if r["state"] == "done":
                key = (r["model_id"], r["epoch"], r["profile"], r["version"], r["config"].get("seed"))
                recent[key] = recent.get(key, False) or r["ranking_score"] is not None

        cutoff = runs[-1]["id"]
        history, cache = [], {}
        for m in models:
            for profile in LABELS:
                key = (m["id"], m["epoch"], profile, version(profile), m["seed"])
                if recent.get(key):
                    continue
                # Completed runs are immutable. Only check newer entries in the cohort index.
                checked, best = self._ranking_cache.get(key, (0, None))
                rows = self.db.execute(
                    "SELECT * FROM runs WHERE model_id=? AND epoch=? AND profile=? AND version=? "
                    "AND state='done' AND id>? AND id<? ORDER BY id DESC",
                    (*key[:4], checked, cutoff),
                )
                for row in rows:
                    checked = max(checked, row["id"])
                    r = self.unpack(row)
                    if r["config"].get("seed") != m["seed"]:
                        continue
                    if r["ranking_score"] is not None:
                        best = r
                        break
                    if not best or (best["ranking_score"] is None and r["id"] > best["id"]):
                        best = r
                cache[key] = checked, best
                if best and (key not in recent or best["ranking_score"] is not None):
                    history.append(best)
        self._ranking_cache = cache
        return sorted(history, key=lambda r: r["id"], reverse=True)

    def _local_export(self, row):
        """A saved copy of a local run must not compete with its newer results."""
        if not row.get("exported_id"):
            return False
        record = self.db.execute(
            "SELECT snapshot FROM runs WHERE id=? AND profile=? AND version=? AND ended=?",
            (row["exported_id"], row["profile"], row["version"], row["ended"]),
        ).fetchone()
        if not record:
            return False
        cfg = json.loads(record["snapshot"])
        return all(cfg.get(k) == row[k] for k in ("model", "name", "seed"))

    def state(self):
        # File I/O and regrading manual exports must not block the evaluation worker.
        exports = self.exports.load()
        with self.lock:
            models = [
                self.model(r[0])
                for r in self.db.execute("SELECT id FROM models WHERE archived=0 ORDER BY id")
            ]
            rows = self.db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (RECENT_RUNS,))
            runs = [self.unpack(r) for r in rows]
            return dict(
                models=models,
                runs=runs,
                ranking_history=self._ranking_history(models, runs),
                score_exports=[r for r in exports if not self._local_export(r)],
                profiles=catalog(),
                version=complete.VERSION,
                categories=complete.CATEGORIES,
            )

    def detail(self, rid):
        with self.lock:
            run = self.unpack(self.one("SELECT * FROM runs WHERE id=?", (rid,)))
            run["items"] = [
                json.loads(i[0])
                for i in self.db.execute("SELECT data FROM items WHERE run_id=? ORDER BY idx", (rid,))
            ]
            return run
