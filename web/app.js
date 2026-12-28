"use strict";
const $ = (s) => document.querySelector(s);
const paths = {
  home: "M3 10l9-7 9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z",
  dashboard: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  crown: "M3 6l5 4 4-7 4 7 5-4-2 11H5zM6 21h12",
  compare: "M4 20V9h4v11zm6-15h4v15h-4zm6 7h4v8h-4z",
  history: "M3 11a9 9 0 1 1 2 7M3 4v7h6m3-4v5l3 2",
  book: "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
  bell: "M18 9a6 6 0 0 0-12 0c0 6-3 6-3 8h18c0-2-3-2-3-8M10 20q2 3 4 0",
  plus: "M5 12h14M12 5v14",
  close: "M6 6l12 12M18 6 6 18",
  right: "M9 5l7 7-7 7",
  play: "M6 4v16l14-8z",
  stop: "M5 5h14v14H5z",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 16v-5m0-3h.01",
  help: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M9 9a3 3 0 1 1 5 2c-1 1-2 1-2 3m0 3h.01",
  score: "M3 17a10 10 0 1 1 18 0M12 14l5-6M6 11h1m4-5h1M3 19h18",
  check: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M8 12l3 3 5-6",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 6v6l4 2",
  tokens: "M3 7l9-4 9 4-9 4zM3 12l9 4 9-4M3 17l9 4 9-4",
  settings: "M4 6h6m4 0h6M4 12h10m4 0h2M4 18h2m4 0h10M10 4h4v4h-4zM14 10h4v4h-4zM6 16h4v4H6z",
  pulse: "M2 12h5l3-8 4 16 3-8h5",
  download: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  edit: "M4 16 17 3l4 4L8 20l-5 1zm10-10 4 4",
};
const icon = (k) => `<svg aria-hidden="true" viewBox="0 0 24 24" class="ico"><path d="${paths[k]}"/></svg>`;
const escapeMap = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const e = (x) => String(x ?? "").replace(/[&<>"']/g, (m) => escapeMap[m]);
const fmt = (n) => (n == null ? "—" : n.toLocaleString("en-US", { maximumFractionDigits: 2 }));
const ms = (n) => (n == null ? "—" : n >= 1000 ? (n / 1000).toFixed(2) + " s" : n + " ms");
const date = (n, short = false) => {
  if (!n) return "—";
  const t = new Date(n * 1000),
    p = (x) => ("0" + x).slice(-2);
  return (
    (short ? "" : p(t.getMonth() + 1) + "/" + p(t.getDate()) + " ") +
    [t.getHours(), t.getMinutes(), t.getSeconds()].map(p).join(":")
  );
};
const badge = (text, level = "") => `<span class="badge ${e(level)}">${e(text)}</span>`;
const btn = (act, label, ic = "", cls = "btn", id = "", other = "") =>
  `<button type="button" data-act="${act}" data-id="${e(id)}" class="${cls}" ${other}>${ic ? icon(ic) : ""}${label}</button>`;
const options = (obj, sel) =>
  Object.entries(obj)
    .map(
      ([k, v]) => `<option value="${e(k)}" ${String(k) == String(sel) ? "selected" : ""}>${e(v)}</option>`,
    )
    .join("");
const segment = (list, sel, act) =>
  `<div class="segment">${Object.entries(list)
    .map(([k, v]) => btn(act, e(v), "", sel === k ? "chosen" : "", k))
    .join("")}</div>`;
const tabs = { home: "首页", dashboard: "评测概览", compare: "模型对比", history: "运行记录", book: "评测题库" };
const apiNames = {
  openai: "OpenAI 兼容",
  responses: "OpenAI Responses",
  anthropic: "Anthropic Messages",
  gemini: "Gemini",
  demo: "离线演示",
};
// Keep legacy labels for history and scheduled subsets only.
let names, papers, selectable;
function loadProfiles(profiles) {
  const groups = Object.entries(profiles);
  names = Object.fromEntries(groups.map(([key, p]) => [key, p.name]));
  papers = Object.fromEntries(
    ["complete", "repeat"].map((key) => [key, `${names[key]} · ${profiles[key].count} 题`]),
  );
  selectable = Object.fromEntries(
    groups.filter(([, p]) => p.scheduled)
      .map(([key, p]) => [key, `抽测 ${p.count} 题 · v${p.version}`]),
  );
}
const states = {
  running: "评测中",
  queued: "排队中",
  cancelled: "已停止",
  interrupted: "意外中断",
  done: "已完成",
  pass: "通过",
  fail: "未通过",
  truncated: "截断",
  empty: "正文为空",
  error: "请求异常",
};
function paperNote(key) {
  const p = S.profiles[key];
  if (key === "repeat")
    return `每卷 ${p.count / 3} 题。同一题目换三组数据，重复题面自动重抽。结果会列出每卷通过数和三卷都答对的题目数。`;
  if (key === "complete")
    return `覆盖 ${Object.keys(p.dimensions).length} 个维度，每题独立作答。包含因果推断、反例构造、长程推演、证据核查和四组长文检索。`;
  return `使用 v${p.version} 的固定题目子集。`;
}
let S,
  mid = Number(localStorage.getItem("cc-mid")),
  tab = "home",
  boardKey = "",
  boardModel = "",
  profile = "complete",
  metric = "latency_ms",
  filter = "",
  filterProfile = "",
  filterLevel = "",
  library = "complete",
  compare = "complete",
  signature = "",
  refreshing = false,
  toastTimer,
  detailId = 0;
const model = () => S.models.find((m) => m.id === mid);
const job = (m) => S.runs.find((r) => r.model_id === m.id && ["running", "queued"].includes(r.state));
const cohort = (m, p) =>
  S.runs.filter(
    (r) =>
      r.model_id === m.id &&
      r.epoch === m.epoch &&
      r.profile === p &&
      r.version === S.profiles[r.profile]?.version &&
      r.state === "done",
  );
const avatar = (m, big = false) =>
  `<span class="avatar ${big ? "big" : ""} a${(m.id - 1) % 4}">${/muse/i.test(m.model) ? '<svg viewBox="0 0 32 32" fill="currentColor"><path d="M15 3c.9 9.1 3.8 12.6 12.5 13.5C19 17.6 16 20.2 15 30 14 20.5 11 17.6 2 16.5 11.3 15.4 14.1 12.2 15 3Z"/><path d="M25 1q.6 5.2 5.5 5.5Q25.6 7 25 12q-.4-5-5.5-5.5Q24.5 6.2 25 1Z"/></svg>' : e(m.name.slice(0, 1).toUpperCase())}</span>`;
function toast(text) {
  const t = $("#toast");
  t.textContent = text;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.textContent = ""), 3700);
}
function warn(err) {
  const out = $("#modal").open ? $(".formerror") : null;
  if (out) out.textContent = err.message;
  else toast(err.message);
}
async function api(path, data) {
  const resp = await fetch(
    "/api/" + path,
    data
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Context-Check": "1" },
          body: JSON.stringify(data),
        }
      : { cache: "no-store" },
  );
  const result = await resp.json();
  if (!resp.ok) throw Error(result.error || "请求失败");
  return result;
}
function show(title, content, footer = "", wide = false) {
  const d = $("#modal");
  detailId = 0;
  d.className = wide ? "wide" : "";
  $("#panel").innerHTML =
    `<div class="dhead"><h3>${e(title)}</h3>${btn("close", "", "close", "close", "", 'aria-label="关闭"')}</div><div class="body">${content}</div><div class="dfoot"><div class="formerror"></div>${footer || btn("close", "知道了", "", "btn primary")}</div>`;
  if (!d.open) d.showModal();
  d.scrollTop = 0;
}
function closeDialog() {
  detailId = 0;
  $("#modal").close();
}
function go(t) {
  tab = t;
  if (t === "home") boardKey = boardModel = "";
  window.scrollTo(0, 0);
  render();
}
function choose(id) {
  mid = Number(id);
  profile = preferred(model());
  localStorage.setItem("cc-mid", mid);
  go("dashboard");
}
function render() {
  if (!model()) mid = S.models[0]?.id || 0;
  $("#page").textContent = tabs[tab];
  $("#nav").innerHTML = Object.entries(tabs)
    .map(([k, v]) => btn("tab", v, k, k === tab ? "active" : "", k))
    .join("");
  $("#models").innerHTML =
    `<div class="sidehead">已接入模型 · ${S.models.length}${btn("add", "", "plus", "ghost", "", 'aria-label="添加新模型"')}</div>` +
    S.models
      .map((m) =>
        btn(
          "pick",
          avatar(m) +
            `<span class="ellipsis">${e(m.name)}</span>` +
            (m.interval_min ? ' <i class="dot right"></i>' : ""),
          "",
          tab === "dashboard" && m.id === mid ? "active" : "",
          m.id,
        ),
      )
      .join("");
  $("#help").innerHTML = icon("help") + "使用说明";
  const issues = S.runs.filter((r) => ["watch", "alert", "error"].includes(r.notice.level));
  $("#actions").innerHTML =
    btn(
      "issues",
      issues.length ? badge(issues.length, "watch") : "",
      "bell",
      "ghost",
      "",
      'aria-label="异常记录"',
    ) +
    btn("help", "", "help", "ghost", "", 'aria-label="帮助"') +
    btn("add", "接入模型", "plus");
  const root = $("#content");
  root.innerHTML = { home, dashboard, compare: comparison, history: historyView, book }[tab]();
  if (tab === "home") fitScoreColumns();
  if (tab === "dashboard") draw();
  if (tab === "compare") renderMatrix().catch(warn);
  if (tab === "book") loadLibrary().catch(warn);
}
async function refresh(force = false) {
  if (refreshing && !force) return;
  refreshing = true;
  try {
    const data = await api("state"),
      next = JSON.stringify(data);
    if (
      !force &&
      S &&
      data.runs[0]?.id &&
      data.runs.some(
        (r) => r.notice.level === "alert" && S.runs.find((v) => v.id === r.id)?.state !== "done",
      )
    )
      toast("巡检出现连续异常，请查看运行记录");
    const first = !S;
    S = data;
    if (first) {
      loadProfiles(S.profiles);
      profile = preferred(model() || S.models[0]);
    }
    $("#health").innerHTML = '<i class="dot"></i>本地服务运行中';
    if (force || (signature !== next && tab !== "book")) {
      signature = next;
      render();
    }
  } catch (err) {
    $("#health").innerHTML = '<i class="dot off"></i>本地服务未连接';
    if (force || !S) toast("无法读取服务，请检查启动终端");
  } finally {
    refreshing = false;
  }
}
function welcome() {
  return `<div class="welcome"><div class="card"><img src="/icon.svg" alt="" width="44"><h2>给模型做一次体检</h2><p>接入本地推理服务或云端 API，用 ${S.profiles.complete.count} 道题比较模型在 ${Object.keys(S.profiles.complete.dimensions).length} 个维度的表现。评测记录保存在本机。</p><div class="flex">${btn("add", "接入第一个模型", "plus", "btn primary")}${btn("demo", "离线体验", "play")}</div></div><div class="grid"><div class="card"><h3>先看评测内容</h3><p class="sub">按题查看输入、输出预算和参考答案。</p>${btn("tab", "进入题库与聊天盲测 →", "", "link", "book")}</div><div class="card"><h3>持续观察表现</h3><p class="sub">定时运行相同的题，区分能力、速度与服务故障。</p>${btn("help", "了解判定规则 →", "", "link")}</div></div></div>`;
}
function kpi(name, value, unit, desc, ic, cls) {
  return `<div class="metric"><div class="label"><span class="square ${cls}">${icon(ic)}</span>${name}</div><strong>${value}<span class="unit">${unit}</span></strong><div class="sub ellipsis" title="${e(desc)}">${e(desc)}</div></div>`;
}
function progress(j) {
  return `<div class="card strip"><div class="row"><span class="square">${icon("pulse")}</span><div><strong>${names[j.profile]} · ${j.stop ? "正在停止" : states[j.state]}　${j.progress}/${j.total}</strong><div class="sub">${e(j.active_case || "等候任务开始")}${j.stop ? " · 当前请求结束后停止" : ""}</div></div></div>${btn("cancel", "停止", "stop", "btn small", j.id, j.stop ? "disabled" : "")}</div>`;
}
// Deployment is independent of how the result arrived (API, export, or manual).
const localModelIds = new Set(["qwen4-35b-a3b", "muse-glimmer-1.5-30b"]);

// Each board represents one paper and seed. A partial run can show task coverage,
// but never takes the place of a complete result or wins a ranking.
function scoreBoards(state) {
  const groups = new Map(), active = new Map(state.models.map((m) => [m.id, m]));
  function add(row) {
    const plan = state.profiles[row.profile];
    if (!plan || row.version !== plan.version || row.total !== plan.count) return;
    const demo = row.origin === "demo", key = [row.profile, row.seed, demo].join("/");
    if (!groups.has(key)) groups.set(key, { key, plan, demo, seed: row.seed, rows: [] });
    const group = groups.get(key);
    // Older running servers expose only the original complete-answer score.
    const rankingScore = "ranking_score" in row ? row.ranking_score
      : row.counted + (row.breakdown?.truncated || 0) === row.total ? 100 * row.passed / row.total : null;
    const eligible = Number.isFinite(rankingScore);
    const previous = group.rows.findIndex((other) => other.key === row.key);
    if (previous !== -1) {
      if (!eligible || group.rows[previous].eligible) return;
      group.rows.splice(previous, 1);
    }
    const value = eligible ? rankingScore : row.counted ? (100 * row.passed) / row.total : null;
    const name = row.model === "qwen4-35b-a3b" && row.name === "Qwen4 · Windows" ? "Qwen4 35B" : row.name;
    group.rows.push({ ...row, name, eligible, value, deployedLocally: !demo && localModelIds.has(row.model) });
  }
  for (const r of [...state.runs, ...(state.ranking_history || [])]) {
    const m = active.get(r.model_id);
    if (!m || r.state !== "done" || r.epoch !== m.epoch || r.config.seed !== m.seed) continue;
    add({ ...r.config, ...r, key: "model-" + m.id, name: m.name, multiplier: r.config.multiplier ?? 1,
      origin: m.provider === "demo" ? "demo" : "local" });
  }
  for (const row of state.score_exports || []) add(row);
  for (const group of groups.values()) {
    group.rows.sort((a, b) => b.eligible - a.eligible || (b.value ?? -1) - (a.value ?? -1) ||
      a.key.localeCompare(b.key));
    group.rows.forEach((r, i, rows) => {
      if (r.eligible && !group.demo) r.rank = i && rows[i - 1].value === r.value ? rows[i - 1].rank : i + 1;
    });
  }
  // Prefer the full suite, then the most populated comparable set on that paper.
  const order = Object.keys(state.profiles);
  return [...groups.values()].sort((a, b) => a.demo - b.demo || b.rows[0].eligible - a.rows[0].eligible ||
    order.indexOf(a.rows[0].profile) - order.indexOf(b.rows[0].profile) ||
    b.rows.filter((r) => r.eligible).length - a.rows.filter((r) => r.eligible).length ||
    b.rows.length - a.rows.length || a.seed - b.seed);
}

// Keep the main paper's ranking intact. Show one other paper per missing
// configuration, preferring the widest test with usable answers over short checks.
function withHistoricalScores(boards) {
  const main = boards[0];
  if (!main || main.demo) return boards;
  const identity = (r) => r.origin === "local" ? r.key
    : JSON.stringify([r.origin, r.model, r.name, r.multiplier, r.effort, r.temperature]);
  const seen = new Set(main.rows.map(identity));
  const others = boards.slice(1)
    .filter((b) => !b.demo && b.seed === main.seed)
    .flatMap((b) => b.rows)
    .filter((r) => r.eligible || r.counted > 0)
    .sort((a, b) => b.total - a.total || b.eligible - a.eligible ||
      a.multiplier - b.multiplier || a.key.localeCompare(b.key));
  const history = [];
  for (const r of others) {
    const id = identity(r);
    if (seen.has(id)) continue;
    seen.add(id);
    history.push({ ...r, rank: null, historical: true });
  }
  if (!history.length) return boards;
  return [{ ...main, key: "all/" + main.key, mixed: true, rows: main.rows.concat(history) }, ...boards];
}

let currentBoard;
function scoreBars({ rows, selected, mixed }) {
  const ticks = [100, 75, 50, 25, 0];
  const split = rows.findIndex((r) => r.deployedLocally);
  return `<div class="score-plot${mixed ? " mixed" : ""}${split > 0 ? " grouped" : ""}">
    <div class="score-axis" aria-hidden="true">${ticks.map((n) => `<span>${n}</span>`).join("")}</div>
    <div id="scoreColumns" role="group" aria-label="选择模型查看维度得分">
      <div class="score-series">
        ${split > 0 ? `<div class="score-groups" aria-hidden="true">
          <span style="flex:${split}">其他模型</span>
          <span style="flex:${rows.length - split}">本地部署</span>
        </div>` : ""}
        <div class="score-grid" aria-hidden="true">${ticks.map(() => "<i></i>").join("")}</div>
        ${rows.map((r, index) => {
          const score = fmt(r.value) + (r.eligible || r.value == null ? "" : "%");
          const paper = `${names[r.profile]} · ${r.total}题${r.historical && r.multiplier ? " ×" + r.multiplier : ""}`;
          const base = r.historical && rows.find((v) => v.model === r.model && v.multiplier !== r.multiplier &&
            r.name.startsWith(v.name + " · "));
          const label = [r.name, r.deployedLocally && "本地部署", mixed && paper, r.historical && "历史参考",
            (r.eligible ? "综合得分 " : "通过率 ") + score].filter(Boolean).join(" · ");
          return btn("scoreModel", `<span class="score-bar" style="height:${r.value ?? 0}%">
            <strong>${r.rank === 1 ? icon("crown") : ""}${score}</strong></span>
            <span class="score-name ellipsis">${e(base?.name || r.name)}</span>
            ${mixed ? `<span class="score-paper">${e(paper)}</span>` : ""}`, "",
            "score-column" + (index === split && split > 0 ? " local-start" : ""), r.key,
            `aria-label="${e(label)}" title="${e(label)}" aria-controls="dimensionPanel" aria-pressed="${r === selected}"`);
        }).join("")}
      </div>
    </div>
  </div>`;
}

function fitScoreColumns() {
  const plot = $("#scoreColumns");
  if (!plot) return;
  const width = plot.clientWidth, slots = Math.max(1, Math.floor(width / (currentBoard.mixed ? 100 : 96)));
  plot.classList.toggle("compact-labels", width / Math.min(slots, currentBoard.rows.length) < 128);
  plot.style.setProperty("--column-width", width / slots + "px");
  $("#scoreSteps").hidden = currentBoard.rows.length <= slots;
  const active = plot.querySelector('[aria-pressed="true"]');
  const left = active.offsetLeft, right = left + active.offsetWidth;
  if (left < plot.scrollLeft) plot.scrollLeft = left;
  else if (right > plot.scrollLeft + width) plot.scrollLeft = right - width;
}

function scoreSummary(board) {
  const r = board.selected, tied = r.rank && board.rows.filter((row) => row.rank === r.rank).length > 1;
  const rank = r.historical ? "历史参考 · " + e(names[r.profile])
    : r.rank === 1 ? icon("crown") + (tied ? "并列冠军" : "冠军")
    : r.rank ? (tied ? "并列" : "") + "第 " + r.rank + " 名"
    : board.demo ? "离线演示" : "未完成 · 不排名";
  const origin = { manual: "手动导出", api: "API 导出", local: "API 评测", demo: "预设回答" }[r.origin];
  const spec = [r.deployedLocally ? "本地部署" : origin, r.effort && "推理 " + r.effort,
    r.multiplier ? "预算 ×" + r.multiplier : "未标注预算", r.temperature != null && "温度 " + r.temperature];
  return `<span class="rank-label ${r.rank === 1 ? "winner" : ""}">${rank}</span>
    <h2 title="${e(r.model)}">${e(r.name)}</h2>
    <div class="score-reading">${fmt(r.value)}<small>${r.eligible ? "/ 100" : r.value != null ? "% 通过率" : "无有效回答"}</small></div>
    <p>通过 ${r.passed} / ${r.total} 题${r.breakdown?.truncated ? ` · ${r.breakdown.truncated} 题达到生成上限` : ""}${!r.eligible ? ` · 缺失 ${r.total - r.counted - (r.breakdown?.truncated || 0)} 题` : ""}</p>
    <div class="sub">${e(spec.filter(Boolean).join(" · "))}</div>`;
}

function radar(dimensions) {
  if (dimensions.length < 3) return "";
  const radius = dimensions.length > 8 ? 137 : 116;
  const axes = dimensions.map((d, i) => {
    const angle = 2 * Math.PI * i / dimensions.length;
    const x = Math.sin(angle), y = -Math.cos(angle);
    const point = (distance) => [(225 + x * distance).toFixed(2), (173 + y * distance).toFixed(2)];
    return { ...d, point, anchor: Math.abs(x) < 0.2 ? "middle" : x > 0 ? "start" : "end" };
  });
  const points = (scale) => axes.map((a) => a.point(radius * scale(a) / 100).join(",")).join(" ");
  const scored = axes.every((a) => a.value != null);
  return `<svg class="radar" viewBox="0 0 450 346" aria-hidden="true">
    ${[100, 75, 50, 25].map((n) => `<polygon points="${points(() => n)}" fill="${n % 50 ? "#fff" : "#f8f8fe"}" stroke="#dfe2f0"/>`).join("")}
    ${axes.map((a) => {
      const [x, y] = a.point(radius + 19);
      return `<path d="M225 173L${a.point(radius)}" stroke="#dfe2f0"/>
        <text x="${x}" y="${y}" dy=".35em" text-anchor="${a.anchor}">${e(a.name)}</text>`;
    }).join("")}
    ${scored ? `<polygon class="radar-shape" points="${points((a) => a.value)}"/>` : ""}
    ${[25, 50, 75, 100].map((n) => `<text class="radar-tick" x="231" y="${174 - radius * n / 100}">${n}</text>`).join("")}
    ${axes.filter((a) => a.value != null).map((a) => {
      const [x, y] = a.point(radius * a.value / 100);
      return `<circle cx="${x}" cy="${y}" r="4"><title>${e(a.name)} · ${fmt(a.value)}</title></circle>`;
    }).join("")}
  </svg>`;
}

function dimensionPanel(r) {
  const plan = S.profiles[r?.profile || "complete"];
  const incomplete = r && !r.eligible;
  const dimensions = Object.entries(plan.dimensions).filter(([key]) => plan.counts[key]).map(([key, name]) => {
    const g = r?.categories?.[key], total = plan.counts[key];
    const passed = g?.passed ?? (g?.n ? Math.round(g.score * g.n / 100) : 0);
    const value = r?.eligible || r?.counted ? 100 * passed / total : null;
    return { name, passed, value, total };
  });
  const chart = radar(dimensions);
  return `<div class="between flex">
    <div class="row dimension-title"><h3>${chart ? "能力雷达图" : "维度表现"}</h3>
      ${r ? `<span class="ellipsis" title="${e(r.name)}">${e(r.name)}</span>` : ""}</div>
    ${r?.id ? btn("detail", "查看本轮详情 →", "", "link", r.id) : `<small>${dimensions.length} 个维度</small>`}
    </div>
    ${r?.historical ? `<p class="sub">${e(plan.name)} · ${r.total} 题 · ${dimensions.length} 个维度${incomplete ? "，各维度显示通过率" : ""}。仅供参考，不参与${e(currentBoard.plan.name)}排名。</p>`
      : incomplete ? '<p class="sub">本轮有未完成题目，各维度显示通过率（通过数 ÷ 计划题数）。</p>' : ""}
    <div class="dimension-body ${chart ? "" : "no-chart"}">
      ${chart}
      <div class="dimension-list">
        <div class="dimension-line"><span>能力维度</span><span>通过题数</span><span>${incomplete ? "通过率" : "得分"}</span></div>
        ${dimensions.map((d) => `<div class="dimension-line">
          <span>${e(d.name)}</span><div class="track"><i style="width:${d.value ?? 0}%"></i></div>
          <span>${r ? d.passed : "—"} / ${d.total}</span><strong>${fmt(d.value)}${incomplete && d.value != null ? "%" : ""}</strong>
        </div>`).join("")}
      </div>
    </div>`;
}

function home() {
  const boards = withHistoricalScores(scoreBoards(S));
  currentBoard = boards.find((b) => b.key === boardKey) || boards[0];
  const board = currentBoard;
  if (!board) {
    const active = S.runs.filter((r) => ["running", "queued"].includes(r.state));
    return `<section class="card pad"><h3>综合得分</h3>
      ${active.length ? active.map(progress).join("") : `<div class="emptybox score-empty">
        <span class="square">${icon("compare")}</span><h3>还没有评测成绩</h3>
        <p>完成评测后，这里会展示各模型的综合得分和维度表现。</p>
        <div class="flex">${S.models.length ? btn("tab", "前往评测概览", "play", "btn primary", "dashboard")
          : btn("add", "接入第一个模型", "plus", "btn primary") + btn("demo", "离线体验", "play")}</div>
      </div>`}</section>
      <section class="card pad spaced">${dimensionPanel()}</section>`;
  }
  board.selected = board.rows.find((r) => r.key === boardModel) || board.rows[0];
  // Group only after determining ranks and the default champion. Keyboard navigation
  // follows the same order as the bars, even when the winner is on the right.
  board.rows.sort((a, b) => a.deployedLocally - b.deployedLocally);
  if (board.selected.key !== boardModel) boardModel = "";
  const choices = Object.fromEntries(boards.map((b) => [b.key,
    b.mixed ? `全部模型 · 种子 ${b.seed}` : `${b.demo ? "离线演示 · " : ""}${b.plan.name} · ${b.plan.count} 题 · 种子 ${b.seed}`]));
  const notes = [];
  if (board.demo) notes.push("离线演示，不参与排名");
  if (board.rows.some((r) => r.origin === "manual")) notes.push("含手动导出，评测条件可能不同");
  if (board.mixed) notes.push(`仅${board.plan.name}参与排名`);
  if (board.rows.some((r) => r.breakdown?.truncated)) notes.push("达到生成上限的题目按未通过计分");
  if (board.rows.some((r) => !r.eligible)) notes.push("百分比为全卷通过率，不参与排名");
  return `<section class="card pad score-card">
    <div class="between flex">
      <div class="row"><h3>综合得分</h3>${btn("help", "", "info", "ghost", "", 'aria-label="查看评分规则"')}
        <small>${board.rows.length} ${board.mixed ? "组实测" : "个模型"}</small></div>
      <select id="rankingPaper" aria-label="选择排名试卷与种子">${options(choices, board.key)}</select>
    </div>
    <div class="score-body">
      ${scoreBars(board)}
      <div id="scoreSummary">${scoreSummary(board)}</div>
    </div>
    <div class="score-caption">
      <div class="row"><span id="scoreSteps" hidden>
        ${btn("stepScore", "", "right", "ghost", -1, 'aria-label="上一个模型"')}
        ${btn("stepScore", "", "right", "ghost", 1, 'aria-label="下一个模型"')}
      </span>${board.rows.length > 1 ? "点击柱子查看各维度表现" : "题库 v" + e(board.plan.version)}</div>
      <span>${notes.join(" · ") || "每个模型取最近一次可排名的评测"}</span>
    </div>
    </section>
    <section class="card pad spaced" id="dimensionPanel">${dimensionPanel(board.selected)}</section>`;
}

function selectScore(key) {
  const row = currentBoard.rows.find((v) => v.key === key);
  if (!row) return;
  boardKey = currentBoard.key;
  boardModel = key;
  currentBoard.selected = row;
  for (const el of document.querySelectorAll(".score-column"))
    el.setAttribute("aria-pressed", el.dataset.id === key);
  $("#scoreSummary").innerHTML = scoreSummary(currentBoard);
  $("#dimensionPanel").innerHTML = dimensionPanel(row);
  fitScoreColumns();
}

function dashboard() {
  const m = model();
  if (!m) return welcome();
  const plan = S.profiles[profile],
    runs = cohort(m, profile),
    r = runs[0],
    a = r?.notice,
    j = job(m),
    on = m.interval_min > 0;
  const incomplete = r && r.counted !== r.total;
  const scores = r && r.counted ? fmt(r.score) : "—",
    rate = r ? fmt((100 * r.passed) / r.total) : "—";
  const lat = r?.latency_ms,
    tok =
      r?.completion_tokens != null && r?.prompt_tokens != null
        ? r.completion_tokens + r.prompt_tokens
        : null;
  const selected = Object.fromEntries(S.models.map((v) => [v.id, v.name]));
  const choices = profile in papers ? papers : { ...papers, [profile]: names[profile] };
  const schedule = on
    ? m.missing
      ? "密钥缺失，已暂停"
      : `${names[m.monitor_profile]} · 每 ${m.interval_min} 分钟 · 下次 ${date(m.next_at)}`
    : "自动检查得分、响应耗时和服务异常";
  return `<div class="heading"><div class="modelhead">${avatar(m, true)}<div>
 <div class="flex">${S.models.length > 1 ? `<select id="picker" aria-label="当前模型">${options(selected, mid)}</select>` : `<h2>${e(m.name)}</h2>`}
 ${a?.level ? badge(a.title, a.level) : ""}</div>
 <div class="meta">${e(m.model)}<b>·</b>${apiNames[m.provider]}<b>·</b>${r ? "最近评测 " + date(r.ended) : "种子 " + m.seed + " · 预算 ×" + m.multiplier}</div>
 </div>${btn("edit", "", "settings", "ghost", mid, 'aria-label="模型设置" title="模型设置"')}</div>
 <div class="row"><select id="profile" aria-label="选择试卷">${options(choices, profile)}</select>${btn("run", "立即评测", "play", "btn primary", mid, j ? "disabled" : "")}</div></div>
 ${m.missing ? '<div class="note warning">当前密钥不可用，请到模型设置中更新密钥。</div>' : ""}
 ${m.provider === "demo" ? '<div class="note">离线演示使用预设回答，包含刻意设计的错题，不会调用模型或参与真实对比。</div>' : ""}
 ${j ? progress(j) : ""}
 ${a && ["alert", "watch", "error"].includes(a.level) ? `<div class="note warning between"><span>${e(runNotice(r))}</span>${btn("detail", "查看详情 →", "", "link", r.id)}</div>` : ""}
 ${r?.breakdown?.forms ? overview(r) : ""}<div class="grid kpis">
 ${r ? `
 ${kpi("任务通过率", rate, "%", r ? `${r.passed} / ${r.total} 道题通过` : "按全部题目计算", "score", "")}
 ${kpi(incomplete ? "未完成题数" : "评测得分", incomplete ? r.total - r.counted : scores, incomplete ? "/ " + r.total : "/ 100", incomplete ? `完整回答中答错 ${r.counted - r.passed} 题` : a?.delta != null ? `基线 ${a.baseline_score} 分 · ${a.delta === 0 ? "持平" : (a.delta > 0 ? "+" : "") + a.delta + " 分"}` : r ? "正在积累可比样本" : "等待首次评测", "check", incomplete ? "gold" : "green")}
 ${kpi("中位响应时间", lat != null ? fmt(lat >= 1000 ? lat / 1000 : lat) : "—", lat >= 1000 ? "s" : "ms", r?.first_ms != null ? "首段正文 " + ms(r.first_ms) : "可评分题端到端耗时", "clock", "blue")}
 ${kpi("Token 用量", fmt(tok), "", tok != null ? `输入 ${fmt(r.prompt_tokens)} · 输出 ${fmt(r.completion_tokens)}` : "尚无用量数据", "tokens", "gold")}
 ` : `
 ${kpi("试卷题量", fmt(plan.count), "题", "每题单独发起一次请求", "book", "")}
 ${kpi("能力维度", Object.keys(plan.dimensions).length, "项", "题库 v" + plan.version, "score", "green")}
 ${kpi("单题超时", fmt(m.timeout), "s", "超时单独记录", "clock", "blue")}
 ${kpi("生成上限", fmt(plan.budget * m.multiplier), "", "全卷 token 上限 · 预算 ×" + m.multiplier, "tokens", "gold")}
 `}
 </div>
 <div class="grid charts ${Object.keys(plan.dimensions).length > 6 ? "advanced" : ""}"><div class="card pad">${!r ? `
 <div class="plan">
   <div class="flex"><h3>${names[profile]}</h3>${badge("种子 " + m.seed)}</div>
   <p>${paperNote(profile)}</p>
   <div class="plan-row">${icon("book")}<div><strong>核对上下文长度</strong><p>最长一题约 ${fmt(plan.max_chars)} 字符。模型还需要留出生成答案的空间。</p></div></div>
   <div class="plan-row">${icon("clock")}<div><strong>区分答错与未完成</strong><p>截断、超时和空回答单独统计。若出现截断，可提高生成预算后用相同种子复测。</p></div></div>
   ${btn("tab", "查看全部题目 →", "", "link", "book")}
 </div>` : `${
   runs.length === 1
     ? `<div class="between"><h3>逐题表现</h3>${segment({ latency_ms: "响应时间", score: "生成量" }, metric, "metric")}</div><div class="legend"><span><i></i>通过</span><span><i style="background:#de5e74"></i>答错</span><span><i style="background:#e9a147"></i>未完成</span><span class="right">${metric === "score" ? "token" : "秒"}</span></div>`
     : `<div class="between"><h3>表现趋势</h3>${segment({ latency_ms: "响应时间", score: "得分" }, metric, "metric")}</div>
 <div class="legend"><span><i></i>${metric === "score" ? "评测得分" : "中位耗时 · ms"}</span>${a?.baseline_score != null ? '<span><i class="dashed"></i>参考基线</span>' : ""}<span class="right">近 ${Math.min(20, runs.length)} 轮</span></div>`
 }<div class="chart" id="chart"></div>`}</div>
 <div class="card pad"><div class="between"><h3>${r ? "能力分布" : "各维度题量"}</h3>${r ? btn("detail", "逐题查看 →", "", "link", r.id) : `<small>共 ${plan.count} 题</small>`}</div>
 <div class="bars">${Object.entries(plan.dimensions)
   .map(([k, v]) => {
     const g = r?.categories?.[k];
     const qty = plan.counts[k];
     if (!r) {
       const width = (100 * qty) / Math.max(...Object.values(plan.counts));
       return `<div class="bar"><span>${v}</span><div class="track"><i style="width:${width}%"></i></div><strong>${qty} 题</strong></div>`;
     }
     if (r && qty) {
       const hit = g?.passed ?? Math.round(((g?.score ?? 0) * (g?.n ?? 0)) / 100);
       return `<div class="bar"><span>${v}</span><div class="track"><i style="width:${(100 * hit) / qty}%"></i></div><strong>${hit}/${qty}</strong></div>`;
     }
     return `<div class="bar"><span>${v}</span><div class="track"><i style="width:${g?.score || 0}%"></i></div>${g?.n ? `<strong title="计入 ${g.n} 道题">${fmt(Math.round(g.score))}</strong>` : '<span class="nodata" style="text-align:right">—</span>'}</div>`;
   })
   .join("")}</div>${r ? '<div class="sub">通过数 / 计划数</div>' : ""}</div></div>
 ${m.provider === "demo" ? "" : `<div class="card strip"><div class="row"><span class="square">${icon("clock")}</span><div><div class="row"><strong>定时巡检</strong>${badge(on ? "已开启" : "未开启", on ? "ok" : "")}</div><div class="sub">${schedule}</div></div></div><div class="row">${btn("schedule", "设置频率", "", "link", mid)}<button class="switch ${on ? "on" : ""}" role="switch" aria-label="定时巡检" aria-checked="${on}" data-act="${on ? "pause" : "schedule"}" data-id="${mid}"></button></div></div>`}
 ${table(S.runs.filter((v) => v.model_id === mid).slice(0, 6), "最近运行", true)}`;
}
async function barsForRun(root, record, usage) {
  const items = (await api("run?id=" + record.id)).items;
  if (!root.isConnected) return;
  const values = items.map((x) =>
    usage ? x.completion_tokens : x.latency_ms == null ? null : x.latency_ms / 1000,
  );
  const width = root.clientWidth,
    h = root.clientHeight,
    top = 13,
    base = h - 26,
    left = 40,
    step = (width - left - 6) / items.length;
  const max = Math.max(1, ...values),
    unit = 10 ** Math.floor(Math.log10(max)),
    limit = (Math.ceil((max / unit) * 4) * unit) / 4;
  let out = "";
  for (let tick = 0; tick < 5; tick++) {
    const t = base - ((base - top) * tick) / 4;
    out += `<path d="M${left} ${t}H${width - 6}" stroke="#e9ebf4" stroke-dasharray="4 4"/><text x="32" y="${t + 4}" text-anchor="end">${fmt((limit * tick) / 4)}</text>`;
  }
  items.forEach((x, i) => {
    const color = x.status === "pass" ? "#8271ec" : x.status === "fail" ? "#de5e74" : "#e9a147",
      bh = Math.max(3, ((values[i] ?? 0) / limit) * (base - top)),
      center = left + step * (i + 0.5),
      w = Math.min(32, step * 0.65);
    const label = `${x.title} · ${states[x.status]} · ${usage ? fmt(x.completion_tokens) + " token" : ms(x.latency_ms)}`;
    out += `<rect data-act="detail" data-id="${record.id}" x="${center - w / 2}" y="${base - bh}" height="${bh}" width="${w}" rx="${Math.min(5, w / 3)}" fill="${color}" style="cursor:pointer"><title>${e(label)}</title></rect>`;
    if (i % Math.max(1, Math.ceil(26 / step)) === 0)
      out += `<text x="${center}" y="${h - 5}" text-anchor="middle">${i + 1}</text>`;
  });
  root.innerHTML = `<svg viewBox="0 0 ${width} ${h}" aria-label="逐题表现">${out}</svg>`;
}
function draw() {
  const root = $("#chart");
  if (!root || !model()) return;
  const rows = cohort(model(), profile).slice(0, 20).reverse(),
    score = metric === "score",
    end = rows[rows.length - 1];
  if (rows.length === 1) {
    barsForRun(root, end, score).catch(warn);
    return;
  }
  const data = rows.map((r) => r[metric]),
    vals = data.filter((v) => v != null);
  if (!vals.length) {
    root.innerHTML = `<div class="emptybox">${icon("pulse")}<p>暂无可用趋势数据</p>${btn("run", "运行" + names[profile], "play", "link", mid, job(model()) ? "disabled" : "")}</div>`;
    return;
  }
  const w = root.clientWidth,
    h = root.clientHeight,
    x0 = 40,
    x1 = w - 23,
    y0 = 15,
    y1 = h - 26;
  const base = score ? end.notice.baseline_score : end.notice.baseline_latency_ms;
  const max = Math.max(...vals, base || 0, 1),
    min = Math.min(...vals, base ?? Infinity);
  const step = score ? 25 : Math.max(1, Math.ceil((Math.max(0.32 * max, max - min) * 1.2) / 4 / 10) * 10);
  const high = score ? 100 : Math.ceil((max + step * 0.2) / step) * step,
    low = score ? 0 : Math.max(0, high - 4 * step);
  const x = (i) => x0 + (x1 - x0) * (rows.length === 1 ? 0.5 : i / (rows.length - 1)),
    y = (n) => y1 - ((n - low) / (high - low)) * (y1 - y0);
  let out = `<defs><linearGradient id="wash" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#8473f8" stop-opacity=".23"/><stop offset="1" stop-color="#8473f8" stop-opacity=".02"/></linearGradient></defs>`;
  for (let i = 0; i <= 4; i++) {
    const v = low + (i * (high - low)) / 4,
      t = y(v);
    out += `<path d="M${x0} ${t}H${x1}" stroke="#e9ebf4" stroke-dasharray="4 4"/><text x="${x0 - 8}" y="${t + 4}" text-anchor="end">${Math.round(v)}</text>`;
  }
  if (base != null) out += `<path d="M${x0} ${y(base)}H${x1}" stroke="#a3aabe" stroke-dasharray="5 4"/>`;
  data.forEach((v, i) => {
    if (v == null || i === 0 || data[i - 1] == null) return;
    const l = x(i - 1),
      t = y(data[i - 1]),
      r = x(i),
      b = y(v);
    out += `<path d="M${l} ${t}L${r} ${b}V${y1}H${l}Z" fill="url(#wash)"/><path d="M${l} ${t}L${r} ${b}" stroke="#725bea" stroke-width="2.6" stroke-linecap="round"/>`;
  });
  data.forEach((v, i) => {
    const r = rows[i],
      last = i === rows.length - 1,
      label = `#${r.id} · ${date(r.ended)} · ${fmt(v)}${score ? " 分" : " ms"}${r.issues ? " · 部分题目无效" : ""}`;
    if (v != null)
      out += `<circle r="4.5" cx="${x(i)}" cy="${y(v)}" fill="white" stroke="${r.issues ? "#d69235" : "#715aea"}" stroke-width="2.5" data-act="detail" data-id="${r.id}"><title>${label}</title></circle>`;
    const stride = Math.max(1, Math.ceil(((rows.length - 1) * 68) / (x1 - x0)));
    if (last || (i % stride === 0 && rows.length - i - 1 >= stride))
      out += `<text x="${x(i)}" y="${h - 4}" text-anchor="middle">${date(r.ended, true)}</text>`;
  });
  root.innerHTML = `<svg aria-label="各轮评测数据，点击圆点查看详情" viewBox="0 0 ${w} ${h}">${out}</svg>`;
}
function table(rows, title, compact = false) {
  return `<div class="card"><div class="cardhead"><h3>${title}</h3>${compact ? btn("more", "查看全部 →", "", "link") : `<small>${rows.length} 条</small>`}</div>
 <div class="tablewrap">${rows.length ? `<table><thead><tr><th>运行时间</th>${compact ? "" : "<th>模型</th>"}<th>评测试卷</th><th>通过题数</th><th>中位耗时</th><th>评测状态</th><th></th></tr></thead><tbody>${rows.map((r) => `<tr data-act="detail" data-id="${r.id}"><td>${date(r.created)}</td>${compact ? "" : `<td>${e(r.config.name)}</td>`}<td>${names[r.profile]} ${r.source === "timer" ? badge("定时") : ""}</td><td>${r.passed == null ? "—" : r.passed + " / " + r.total}</td><td>${ms(r.latency_ms)}</td><td>${badge(r.notice.title || states[r.state], r.notice.level || r.state)}</td><td>${btn("detail", "详情", "right", "link", r.id)}</td></tr>`).join("")}</tbody></table>` : '<div class="emptybox">暂无对应记录</div>'}</div></div>`;
}
function filtered() {
  return S.runs.filter(
    (r) =>
      (!filter || r.model_id == filter) &&
      (!filterProfile || r.profile === filterProfile) &&
      (!filterLevel ||
        (filterLevel === "issues"
          ? ["error", "alert", "watch"].includes(r.notice.level)
          : r.notice.level === filterLevel)),
  );
}
function historyView() {
  const models = { "": "所有模型" };
  S.runs.forEach((r) => (models[r.model_id] = r.config.name));
  return `<div class="heading"><div class="flex"><select id="filter" aria-label="筛选模型">${options(models, filter)}</select><select id="filterProfile" aria-label="筛选试卷">${options({ "": "全部试卷", ...names }, filterProfile)}</select><select id="filterLevel" aria-label="筛选状态">${options({ "": "全部状态", issues: "所有异常", alert: "连续告警", watch: "需要关注", error: "服务异常", ok: "正常", learning: "建立基线" }, filterLevel)}</select></div>${btn("csv", "导出筛选结果", "download", "btn small")}</div>
 ${S.runs
   .filter((r) => ["queued", "running"].includes(r.state))
   .map(progress)
   .join("")}
 ${table(filtered(), "评测记录")}<p class="sub">界面展示最近 250 轮，历史数据保存在本机 SQLite。归档模型会保留评测记录。</p>`;
}
function preferred(m) {
  const active = m && job(m);
  return active && active.profile in papers ? active.profile : "complete";
}
async function renderMatrix() {
  const root = $("#matrix");
  const group = S.models
    .filter((m) => m.provider !== "demo")
    .map((m) => cohort(m, compare)[0])
    .filter(Boolean);
  if (!root || group.length < 2) return;
  const partitions = new Map();
  for (const row of group) {
    const key = row.config.seed;
    if (!partitions.has(key)) partitions.set(key, []);
    partitions.get(key).push(row);
  }
  const matching = [...partitions.values()].filter((a) => a.length >= 2);
  if (!matching.length) return;
  root.innerHTML = "";
  for (const subset of matching) {
    const pane = document.createElement("div");
    root.appendChild(pane);
    await matrixSection(subset, pane);
  }
}
async function matrixSection(group, root) {
  const runs = await Promise.all(group.map((r) => api("run?id=" + r.id)));
  const ids = [...new Set(runs.flatMap((r) => r.items.map((item) => item.case_id)))];
  const rows = ids
    .map((id) => {
      const items = runs.map((r) => r.items.find((i) => i.case_id === id));
      return {
        title: items.find(Boolean).title,
        different: new Set(items.map((i) => i?.status)).size > 1,
        items,
      };
    })
    .sort((a, b) => Number(b.different) - Number(a.different));
  root.innerHTML =
    paired(runs) +
    `<div class="card spaced"><div class="cardhead"><h3>逐题对照 · 种子 ${runs[0].config.seed}</h3><small>${rows.filter((a) => a.different).length} 题状态不同 · 差异优先 · 生成量 / 上限</small></div>
 <div class="tablewrap"><table><thead><tr><th>任务</th>${runs.map((r) => `<th>${e(r.config.name)} · #${r.id}</th>`).join("")}</tr></thead>
 <tbody>${rows.map((row) => `<tr><td>${e(row.title)}</td>${row.items.map((item, k) => `<td>${item ? btn("detail", badge(states[item.status], item.status) + ` <small>${fmt(item.completion_tokens)} / ${fmt(item.max_tokens)}</small>`, "", "", runs[k].id) : "未请求"}</td>`).join("")}</tr>`).join("")}</tbody></table></div></div>`;
}

function comparison() {
  const models = S.models.filter((m) => m.provider !== "demo"),
    same = new Set(models.map((m) => m.seed)).size <= 1;
  const ready = models.filter((m) => !m.missing && !job(m)).length >= 2;
  function row(m) {
    const r = cohort(m, compare)[0],
      active = job(m);
    return `<tr ${r ? `data-act="detail" data-id="${r.id}"` : ""}><td><div class="row">${avatar(m)}<div><strong>${e(m.name)}</strong><div class="sub">${e(m.model)} · 种子 ${m.seed} · 预算 ×${m.multiplier || 1} · 推理 ${e(m.effort || "默认")}</div></div></div></td>
  <td>${r ? date(r.ended) : "—"}</td><td>${r ? r.passed + "/" + r.total : "—"}</td><td>${ms(r?.latency_ms)}</td>
  ${Object.keys(S.profiles[compare].dimensions)
    .map((cat) => `<td>${fmt(r?.categories?.[cat]?.score)}</td>`)
    .join(
      "",
    )}<td>${active ? badge(states[active.state], "running") : btn("single", "评测", "", "link", m.id)}</td></tr>`;
  }
  return `<div class="heading">${segment(papers, compare, "compareProfile")}${btn("batch", "选择模型评测", "play", "btn primary", "", ready ? "" : "disabled")}</div>
 <div class="card"><div class="cardhead"><h3>同卷对比</h3><small>最近一轮 · 题库 v${e(S.profiles[compare].version)}</small></div><div class="tablewrap"><table><thead><tr><th>模型</th><th>时间</th><th>通过题数</th><th>中位耗时</th>${Object.values(
   S.profiles[compare].dimensions,
 )
   .map((n) => `<th>${e(n)}</th>`)
   .join("")}<th></th></tr></thead><tbody>${models.map(row).join("")}</tbody></table></div>
 ${models.length < 2 ? `<div class="emptybox"><p>接入至少两个真实模型，即可用相同题目逐一测试。</p>${btn("add", "接入模型", "plus")}</div>` : ""}</div>
 <div class="note spaced">${same ? "每个模型只展示当前配置下的最新结果。" : "不同种子生成不同题目，请先在模型设置中统一种子再批量运行。"} 各维度仅统计可评分题。请同时查看通过题数、生成预算和采样参数，点击行可核对详情。离线演示不参与对比。</div><div id="matrix"></div>`;
}
function overview(r) {
  if (!r?.breakdown) return "";
  const b = r.breakdown;
  const counts = [
    ["通过", r.passed, "pass"],
    ["答错", b.wrong, "fail"],
    ["截断", b.truncated, "watch"],
    ["空正文", b.empty, "watch"],
    ["接口异常", b.errors, "error"],
    ["未调用", b.missing, ""],
  ];
  const tags = counts
    .filter((v) => v[1])
    .map(([k, n, cls]) => badge(k + " " + n, cls))
    .join(" ");
  const perForm = b.forms && r.total / b.forms.length;
  const forms = b.forms
    ? `<p class="sub">三卷都通过的题型 ${b.stable}/${perForm}　部分通过 ${b.mixed} 类　已请求三次 ${b.complete_groups} 类<br>${b.forms.map((f, i) => "ABC"[i] + " 卷通过 " + f.passed + "/" + perForm).join("　")}</p>`
    : "";
  return `<div class="resultsline">${tags}${forms}</div>`;
}
function book() {
  const p = S.profiles[library];
  return `<div class="heading">${segment(papers, library, "library")}<small>题库 v${p.version} · 种子 ${model()?.seed ?? 42}</small></div>
 <div class="card pad"><div class="between flex"><h3>${names[library]} · ${p.count} 题</h3>
 <div class="flex">${btn("paper", "无答案试卷", "download", "btn small")}${btn("blind", "聊天盲测", "play", "btn primary small")}</div></div>
 <p class="spaced">${paperNote(library)}</p>
 <div class="note">约 ${fmt(p.chars)} 输入字符 · 单题最长 ${fmt(p.max_chars)} 字符 · 默认最多生成 ${fmt(p.budget)} token<br>点击题目查看输入和评分依据。正式测试只发送输入。建议在全新会话中使用「聊天盲测」。</div>
 <div class="fields spaced"><label>能力维度<select id="dim">${options({ "": "全部维度", ...p.dimensions }, "")}</select></label>
 <label>筛选题目<input placeholder="输入题目名称或编号" id="searchCase" maxlength="80"></label></div>
 <div id="library">正在生成题目…</div></div>`;
}
const pretty = (x) => e(typeof x === "string" ? x : JSON.stringify(x, null, 2));
async function loadLibrary() {
  const box = $("#library"),
    list = await api(`cases?profile=${library}&seed=${model()?.seed ?? 42}`);
  if (!box.isConnected) return;
  const dim = $("#dim"),
    search = $("#searchCase");
  const display = () => {
    const query = search.value.trim().toLowerCase();
    box.innerHTML =
      list
        .map((item, i) => {
          if (
            (dim.value && item.category !== dim.value) ||
            !(item.title + " " + item.id).toLowerCase().includes(query)
          )
            return "";
          return `<details><summary>${i + 1}. ${e(item.title)} ${badge(S.profiles[library].dimensions[item.category])}<span class="right muted">${fmt(item.input_chars)} 字符</span></summary>
   <div class="sub">${e(item.id)} · 最多生成 ${fmt(item.max_tokens)} token</div>
   <pre>${e(item.messages.map((m) => m.content).join("\n"))}</pre><details><summary>查看标准答案</summary><pre>${pretty(item.expected)}</pre></details>
   ${btn("blindOne", "单题盲测", "play", "link", i)}</details>`;
        })
        .join("") || '<div class="emptybox">没有符合筛选条件的题目</div>';
  };
  dim.onchange = display;
  search.oninput = display;
  display();
}
let paper = null;
function seedNumber() {
  return model()?.seed ?? 42;
}
async function exam(profile, seed) {
  return await api(`paper?profile=${profile}&seed=${seed}`);
}
async function blind(index, rotate = false) {
  const seed = rotate ? Math.floor(Math.random() * 10000000) : seedNumber();
  const form = await exam(library, seed);
  paper = { ...form, records: {}, index, model: "", draft: "" };
  showQuestion();
}
function showQuestion() {
  const p = paper,
    q = p.questions[p.index],
    g = p.records[q.id],
    count = Object.keys(p.records).length;
  const passed = Object.values(p.records).filter((v) => v.pass).length;
  const prompt = q.messages.map((m) => m.content).join("\n");
  show(
    "聊天盲测 · " + names[p.profile],
    `<div class="fields"><label>记录模型名称（选填）<input id="candidate" value="${e(p.model)}" placeholder="会话中的模型标识" maxlength="120"></label>
 <label>题目<select id="questionPick">${options(Object.fromEntries(p.questions.map((v, i) => [i, (p.records[v.id] ? "✓ " : "") + (i + 1) + ". " + v.title])), p.index)}</select></label></div>
 <div class="between spaced flex"><small>种子 ${p.seed} · 已判 ${count}/${p.questions.length} · 通过 ${passed} 题</small>
 ${btn("shuffle", "换一套新题", "", "link", "", count || p.draft ? "disabled" : "")}</div>
 <div class="note">请为每道题单独开启不含答案的新会话，统一工具权限。粘贴最终正文原文。手动结果只保留在弹窗中，可导出，不计入自动巡检。</div>
 <div class="between spaced"><strong>${e(q.title)}</strong>${btn("copy", "复制题目", "", "link", "", "id=copyButton")}</div>
 <pre tabindex="0" id="stimulus">${e(prompt)}</pre>
 <label>模型回答<textarea rows="4" maxlength="24000" id="manualText" placeholder="粘贴模型返回的完整正文" ${g ? "readonly" : ""}>${e(g?.answer ?? p.draft)}</textarea></label>
 ${g ? `<div class="spaced">${badge(g.pass ? "通过" : "未通过", g.pass ? "ok" : "fail")} ${e(g.detail)}</div><small>标准答案</small><pre>${pretty(g.expected)}</pre>` : ""}`,
    btn("manualExport", "导出结果", "download", "btn small", "", count ? "" : "disabled") +
      (g
        ? btn(
            "next",
            "下一道未答题",
            "right",
            "btn primary",
            "",
            count === p.questions.length ? "disabled" : "",
          )
        : btn("grade", "提交判分", "check", "btn primary")),
    true,
  );
  $("#candidate").oninput = (ev) => (p.model = ev.target.value);
  $("#manualText").oninput = (ev) => {
    p.draft = ev.target.value;
    $("[data-act=shuffle]").disabled = !!p.draft || !!count;
  };
  $("#questionPick").onchange = (ev) => {
    p.index = Number(ev.target.value);
    p.draft = "";
    showQuestion();
  };
}
async function manualGrade() {
  const p = paper,
    q = p.questions[p.index],
    answer = $("#manualText").value;
  if (!answer.trim()) throw Error("请先粘贴模型的回答");
  const g = await api("grade", { profile: p.profile, seed: p.seed, id: q.id, answer, version: p.version });
  if (paper !== p || !$("#modal").open) return;
  p.records[q.id] = { ...g, answer };
  p.draft = "";
  showQuestion();
  $("#panel .body").lastElementChild.scrollIntoView({ block: "nearest" });
}
function paired(runs) {
  if (runs.length !== 2) return "";
  const [a, b] = runs;
  const items = Object.fromEntries(b.items.map((x) => [x.case_id, x]));
  let onlyA = 0,
    onlyB = 0,
    shared = 0,
    miss = 0;
  for (const i of a.items) {
    const j = items[i.case_id];
    if (!j || i.score == null || j.score == null) continue;
    if (i.score > j.score) onlyA++;
    else if (i.score < j.score) onlyB++;
    else if (i.score === 1) shared++;
    else miss++;
  }
  const invalid = a.total - onlyA - onlyB - shared - miss;
  return `<div class="card pad spaced"><div class="between flex"><h3>相同题目对照</h3><small>双方均可评分 ${a.total - invalid} / ${a.total}</small></div>
 <div class="paired">${[
   [a.config.name + " 独对", onlyA],
   [b.config.name + " 独对", onlyB],
   ["同时答对", shared],
   ["同时答错", miss],
   ["单方或双方无效", invalid],
 ]
   .map(([label, n]) => `<div><strong>${n}</strong><div class="sub">${e(label)}</div></div>`)
   .join("")}</div>
 <div class="sub">只比较两边都给出完整回答的题目。截断、空正文、未调用和请求错误另列。样本有限，不据此判定整体优劣。</div></div>`;
}

function download(filename, body, mime) {
  const link = document.createElement("a");
  link.download = filename;
  link.href = URL.createObjectURL(new Blob([body], { type: mime }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}
function csv() {
  const rows = [
    [
      "编号",
      "模型",
      "模型 ID",
      "试卷",
      "题库",
      "种子",
      "时间",
      "通过",
      "计划题数",
      "有效题数",
      "可评分题得分",
      "中位毫秒",
      "输入token",
      "生成token",
      "状态",
    ],
  ];
  filtered().forEach((r) =>
    rows.push([
      r.id,
      r.config.name,
      r.config.model,
      names[r.profile],
      r.version,
      r.config.seed,
      new Date(r.created * 1000).toISOString(),
      r.passed,
      r.total,
      r.counted,
      r.score,
      r.latency_ms,
      r.prompt_tokens,
      r.completion_tokens,
      r.notice.title || states[r.state],
    ]),
  );
  const quote = (v) =>
    '"' +
    String(v ?? "")
      .replace(/^\s*[+@=\-]/, "'$&")
      .replaceAll('"', '""') +
    '"';
  download(
    "context-check.csv",
    "\uFEFF" + rows.map((row) => row.map(quote).join(",")).join("\r\n"),
    "text/csv;charset=utf-8",
  );
}
function runNotice(r) {
  if (r.breakdown?.truncated && Number.isFinite(r.ranking_score))
    return `全卷得分 ${fmt(r.ranking_score)} 分。截断的 ${r.breakdown.truncated} 题按未通过计分，本轮不纳入巡检基线。`;
  return r.notice.detail || "该轮尚未完整结束。";
}
async function detail(id) {
  const r = await api("run?id=" + id),
    c = r.config;
  const desc = `${e(c.name)} · ${e(c.model)} · ${names[r.profile]} · ${date(r.created)}`;
  const firstBad = r.items.findIndex((i) => i.status !== "pass");
  const content = `<div class="between flex"><strong>${desc}</strong>${badge(r.notice.title || states[r.state], r.notice.level || r.state)}</div>
 <div class="sub">题库 v${r.version} · 种子 ${c.seed} · 预算 ×${c.multiplier || 1} · 推理 ${e(c.effort || "默认")} · 温度 ${c.temperature ?? "默认"} · 超时 ${c.timeout}s · ${c.stream ? "流式" : "非流式"} · ${apiNames[c.provider]} · 配置 #${r.epoch}</div>
 ${overview(r)}${r.reported_models?.length ? `<p class="sub">接口返回模型标识　${e(r.reported_models.join(", "))}</p>` : ""}<div class="note spaced">${r.passed ?? r.items.filter((x) => x.status === "pass").length}/${r.total} 题通过 · 可评分 ${r.counted ?? "—"} 题 · 中位耗时 ${ms(r.latency_ms)} · 缓存命中 ${fmt(r.cached_tokens)} token<br>${e(runNotice(r))}${r.notice.baseline_score != null ? ` 参考基线 ${fmt(r.notice.baseline_score)} 分，${ms(r.notice.baseline_latency_ms)}。` : ""}</div>
 ${
   r.items
     .map(
       (
         i,
         index,
       ) => `<details ${index === firstBad ? "open" : ""}><summary>${badge(states[i.status], i.status)}${e(i.title)}<span class="right muted">${ms(i.latency_ms)}</span></summary>
 <div>${i.status === "truncated" ? "达到生成上限，首页按未通过计 0 分。" : e(i.detail)}</div><div class="sub">输入 ${fmt(i.prompt_tokens)} token · 生成 ${fmt(i.completion_tokens)} / ${fmt(i.max_tokens)} token · 推理 ${fmt(i.reasoning_tokens)} · 首段正文 ${ms(i.first_ms)} · ${e(i.error_kind || i.finish_reason || "—")}</div>
 <div class="grid" style="grid-template-columns:repeat(2,minmax(0,1fr))"><div><small>参考答案</small><pre>${pretty(i.expected)}</pre></div><div><small>模型正文${i.clipped ? " · 展示已截短" : ""}</small><pre>${pretty(i.text || "（空）")}</pre></div></div>
 ${r.version === S.profiles[r.profile]?.version ? btn("question", "查看原题", "", "link", index) : ""}<pre id="question${index}" hidden></pre></details>`,
     )
     .join("") || "<p>还没有逐题结果。</p>"
 }`;
  show(
    "评测详情 #" + id,
    content,
    btn("export", "导出 JSON", "download", "btn", id) + btn("close", "关闭", "", "btn primary"),
    true,
  );
  detailId = r.id;
}
function settings(m) {
  const add = !m,
    proto = m?.provider || "openai",
    demo = proto === "demo";
  const presets = {
    openai: "OpenAI 兼容 · 本地或云端",
    responses: "OpenAI Responses",
    anthropic: "Anthropic Messages",
    gemini: "Google Gemini",
  };
  const content = `<form id="settings" class="fields" autocomplete="off">
 <label class="span">模型别名<input required maxlength="60" name="name" placeholder="例如 Muse Glimmer 1.5" value="${e(m?.name)}"></label>
 <label class="span">接口协议<select name="provider">${options(demo ? { demo: "离线演示" } : presets, proto)}</select></label>
 <label class="span" ${demo ? "hidden" : ""}>API 根地址<input name="base_url" placeholder="http://127.0.0.1:8080/v1" value="${e(m?.base_url)}" ${demo ? "" : "required"}><div class="help">保留版本号，不填 /chat/completions 等操作路径。请只连接可信服务。</div></label>
 <label class="span" ${demo ? "hidden" : ""}>模型 ID<input required name="model" placeholder="填写模型服务声明的 ID" value="${e(m?.model)}"></label>
 <label class="span" ${demo ? "hidden" : ""}>临时 API Key（本地免密可留空）<input name="api_key" autocomplete="new-password" type="password" placeholder="${m?.temporary && !m?.missing ? "留空保留当前密钥" : "仅保存在进程内存中，重启后需重填"}"></label>
 ${m?.temporary ? '<label class="check span"><input type="checkbox" name="clear_key">清除临时密钥</label>' : ""}
 <details class="span" ${m?.key_env ? "open" : ""}><summary>高级设置 · 推理强度、预算、种子与密钥</summary><div class="fields">
 <label class="span" ${demo ? "hidden" : ""}>密钥环境变量名（与临时密钥二选一）<input name="key_env" placeholder="MODEL_API_KEY" value="${e(m?.key_env)}"></label>
 <label>题目种子<input type="number" name="seed" min="0" max="9999999" required value="${m?.seed ?? 42}"></label>
 <label>超时秒数<input type="number" name="timeout" min="5" max="900" required value="${m?.timeout ?? 120}"></label>
 <label>温度（选填）<input name="temperature" type="number" min="0" max="2" step="any" placeholder="服务默认值" value="${m?.temperature ?? ""}"></label>
 <label id="param">输出上限字段<select name="token_param">${options({ max_tokens: "max_tokens", max_completion_tokens: "max_completion_tokens" }, m?.token_param)}</select></label>
 <label>生成预算倍数<select name="multiplier">${options({ 1: "1 × 默认", 2: "2 ×", 3: "3 ×", 4: "4 ×" }, m?.multiplier || 1)}</select></label>
 <label class="span" id="reasoning">推理强度（按模型支持选择）<select name="effort">${options({ "": "使用接口默认值", low: "low", medium: "medium", high: "high", xhigh: "xhigh" }, m?.effort || "")}</select><div class="help">只在明确支持时指定。不同厂商的同名强度不等价，推理型模型建议温度留空。</div></label>
 <label id="stream" class="check span"><input name="stream" type="checkbox" ${add || m?.stream ? "checked" : ""}>开启流式响应，记录首段正文耗时</label></div></details>
 ${add ? `<label class="span">接入后自动评测<select name="auto">${options({ "": "仅保存", ...selectable }, "")}</select></label><div class="note span" id="autoNote"></div>` : '<div class="help span">更换模型、端点、采样或请求参数会另建基线，并暂停原巡检。仅更名或更新密钥不会重置。</div>'}
 </form>`;
  show(
    add ? "接入模型" : "模型设置",
    content,
    (!add
      ? btn("archive", "归档", "", "link danger", m.id) +
        btn("reset", "重建基线", "", "link", m.id) +
        '<span class="right"></span>'
      : "") +
      btn("close", "取消") +
      `<button form="settings" type="submit" class="btn primary">${add ? "接入并评测" : "保存修改"}</button>`,
  );
  const f = $("#settings");
  function update() {
    const chat = f.elements.provider.value === "openai";
    $("#param").hidden = !chat;
    $("#stream").hidden = !chat;
    const ignore = !["openai", "responses", "anthropic"].includes(f.elements.provider.value);
    $("#reasoning").hidden = ignore;
    if (ignore) f.elements.effort.value = "";
    if (add) {
      const p = S.profiles[f.elements.auto.value];
      $("#autoNote").textContent = p
        ? `将发送 ${p.count} 次请求，约 ${fmt(p.chars)} 输入字符，最多生成 ${fmt(p.budget * Number(f.elements.multiplier.value))} token。云端可能收费。`
        : "只保存连接配置，不发送评测请求。";
      $("button[form=settings]").textContent = p ? "接入并评测" : "仅保存";
    }
  }
  f.onchange = (evt) => {
    if (evt.target.name === "provider") {
      const host = {
        openai: "",
        responses: "https://api.openai.com/v1",
        anthropic: "https://api.anthropic.com/v1",
        gemini: "https://generativelanguage.googleapis.com/v1beta",
      };
      f.elements.base_url.value = host[evt.target.value];
      f.elements.api_key.value = "";
      f.elements.key_env.value = "";
      f.elements.effort.value = "";
    }
    update();
  };
  update();
  f.onsubmit = async (ev) => {
    ev.preventDefault();
    const b = $("button[form=settings]");
    b.disabled = true;
    try {
      const d = Object.fromEntries(new FormData(f)),
        auto = d.auto;
      d.id = m?.id;
      d.temperature = d.temperature === "" ? null : Number(d.temperature);
      d.stream = !!d.stream;
      const saved = await api("save", d);
      closeDialog();
      mid = saved.id;
      localStorage.setItem("cc-mid", mid);
      tab = "dashboard";
      profile = auto || preferred(saved);
      if (auto && !saved.missing) await api("run", { ids: [mid], profile: auto });
      await refresh(true);
      toast(saved.missing ? "模型已保存，请配置密钥" : auto ? "模型已接入，开始评测" : "模型已保存");
    } catch (err) {
      warn(err);
    } finally {
      b.disabled = false;
    }
  };
}
function schedule(m) {
  const n = m.interval_min || 60;
  show(
    "定时巡检 · " + m.name,
    `<label>定时评测试卷<select id="monitorProfile">${options(selectable, m.monitor_profile)}</select></label>
 <label class="spaced">运行间隔（分钟）<input id="interval" type="number" min="5" max="10080" value="${n}"></label>
 <div class="flex spaced">${[15, 30, 60, 360, 1440].map((i) => btn("interval", i < 60 ? i + " 分钟" : i / 60 + " 小时", "", "btn small", i)).join("")}</div>
 <div class="note" id="cost"></div><p class="help spaced">仅在本地服务运行、电脑唤醒且模型可访问时执行。首次将在一个间隔后触发。服务重启时最多补一次到期巡检。云端接口可能产生费用。</p>
 ${m.temporary ? '<p class="note warning">临时密钥重启后失效，届时需重新输入。</p>' : ""}`,
    btn("close", "取消") + btn("enable", "保存并开启", "clock", "btn primary", m.id),
  );
  $("#interval").oninput = cost;
  $("#monitorProfile").onchange = cost;
  cost();
}
function cost() {
  const n = Number($("#interval").value),
    p = S.profiles[$("#monitorProfile").value],
    times = Math.ceil(1440 / n);
  $("#cost").textContent =
    n >= 5 && n <= 10080
      ? `每轮 ${p.count} 道固定题。每 24 小时预计最多 ${fmt(times * p.count)} 次请求，生成上限合计 ${fmt(times * p.budget * (model().multiplier || 1))} token，另计输入。连续两轮出现同类回落会在本机标记告警。`
      : "请输入 5 到 10080 之间的分钟数";
}
function help() {
  show(
    "如何读懂评测结果",
    `<h3>先接入，再评测</h3><p>选择协议，填入根地址和模型 ID。保存后在「评测概览」选择全题库并点击「立即评测」。想检查换题后的稳定性，可以再选「三卷复测」。ChatGPT 和 Claude 聊天网页也可使用「评测题库 → 聊天盲测」。只发送题库的合成题。密钥可临时输入，或通过启动服务前设置的环境变量提供。</p>
 <h3>首页如何排名？</h3><p>同一试卷、版本和种子下，每个模型配置取最近一次可排名的评测。综合得分为通过题数除以全卷题数再乘 100。答错或达到生成上限被截断，每题均计 0 分，维度得分也按相同规则计算。分数相同则并列。虚线右侧是本地部署的模型，分组不影响排名。点击柱子可查看该轮各维度的得分。存在请求错误、空正文或未执行题目的轮次不排名，仅显示通过率。</p>
 <p>「全部模型」还会列出只测过其他试卷的模型配置。优先展示同种子下题量最多、有可评分回答的一张卷。历史参考不参与主卷排名，可用下拉菜单单独查看每张试卷。</p>
 <p>首页也会显示数据目录中的具名手动导出和 API 导出。评测方式、温度、推理强度和预算可能不同。导出只用于首页展示，不写入模型对比和巡检基线。</p>
 <h3>首页与巡检为什么会显示不同的数字？</h3><p>首页按全卷计分。巡检单独计算完整回答的正确率，截断、空正文或服务异常会单列，整轮不进入回归比较。</p>
 <h3>何时发出告警？</h3><p>同模型配置、同版本、同试卷和种子下，前 3 个有效轮次建立中位数基线，最多采纳 5 个无预警样本。得分下降至少 10 个百分点且达到 2 倍中位绝对偏差，或中位耗时至少翻倍且增加 1 秒，先提示观察。连续两次同类问题才告警。</p>
 <h3>有哪些限制？</h3><p>固定题便于复查，可能命中缓存。每题只有一次独立请求，长文按字符生成，不能直接换算成 token。结果只反映这些任务，不足以证明厂商更换了模型。提醒保存在运行记录，本地进程退出后不会继续巡检。</p>`,
  );
}
let pending;
function confirmRun(ids, p) {
  const group = S.profiles[p],
    models = ids.map((id) => S.models.find((m) => m.id === id));
  pending = { ids, profile: p };
  show(
    "开始" + names[p],
    `<h3>${models.map((m) => e(m.name)).join("、")}</h3><p class="spaced">${paperNote(p)}</p><div class="note">种子 ${models[0].seed} · 每个模型 ${group.count} 道题 · 最长一题约 ${fmt(group.max_chars)} 字符。<br>合计 ${group.count * ids.length} 次请求，最多生成 ${fmt(group.budget * models.reduce((n, m) => n + (m.multiplier || 1), 0))} token。<br>云端服务按各自规则计费，运行中可停止后续请求。</div>`,
    btn("close", "取消") + btn("start", "开始评测", "play", "btn primary"),
  );
}
async function click(el) {
  const { act, id } = el.dataset,
    n = Number(id),
    m = S.models.find((v) => v.id === n);
  switch (act) {
    case "close":
      closeDialog();
      return;
    case "tab":
      filter = filterProfile = filterLevel = "";
      go(id);
      return;
    case "scoreModel":
      selectScore(id);
      return;
    case "stepScore": {
      const { rows, selected } = currentBoard;
      selectScore(rows[(rows.indexOf(selected) + n + rows.length) % rows.length].key);
      return;
    }
    case "pick":
      choose(n);
      return;
    case "add":
      settings();
      return;
    case "edit":
      settings(m);
      return;
    case "paper": {
      const d = await exam(library, seedNumber());
      download("blind-" + library + "-" + d.seed + ".json", JSON.stringify(d, null, 2), "application/json");
      return;
    }
    case "blind":
    case "blindOne":
      await blind(n || 0);
      return;
    case "shuffle":
      await blind(paper.index, true);
      return;
    case "copy": {
      try {
        await navigator.clipboard.writeText($("#stimulus").textContent);
        el.textContent = "已复制";
      } catch {
        const range = document.createRange();
        range.selectNodeContents($("#stimulus"));
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        el.textContent = "已选中，请手动复制";
      }
      return;
    }
    case "grade":
      await manualGrade();
      return;
    case "next":
      paper.index = paper.questions.findIndex((q) => !paper.records[q.id]);
      paper.draft = "";
      showQuestion();
      return;
    case "manualExport": {
      const { model, records, profile, seed, version } = paper;
      download(
        "manual-" + profile + "-" + seed + ".json",
        JSON.stringify({ model, records, profile, seed, version, source: "manual" }, null, 2),
        "application/json",
      );
      return;
    }
    case "help":
      help();
      return;
    case "detail":
      await detail(n);
      return;
    case "export":
      download(
        "context-check-" + id + ".json",
        JSON.stringify(await api("run?id=" + id), null, 2),
        "application/json",
      );
      return;
    case "question": {
      const pre = $("#question" + id),
        r = await api("run?id=" + detailId),
        rows = await api(`cases?profile=${r.profile}&seed=${r.config.seed}`);
      pre.textContent = rows[n].messages.map((m) => m.content).join("\n");
      pre.hidden = !pre.hidden;
      el.textContent = pre.hidden ? "查看原题" : "收起原题";
      return;
    }
    case "csv":
      csv();
      return;
    case "more":
      filter = String(mid);
      filterProfile = filterLevel = "";
      go("history");
      return;
    case "issues":
      filter = filterProfile = "";
      filterLevel = "issues";
      go("history");
      return;
    case "library":
      library = id;
      render();
      return;
    case "compareProfile":
      compare = id;
      render();
      return;
    case "metric":
      metric = id;
      render();
      return;
    case "single":
      confirmRun([n], compare);
      return;
    case "batch": {
      const choices = S.models.filter((m) => m.provider !== "demo");
      show(
        "选择对比模型",
        `<div class="note">只向勾选的模型发送相同试卷。请统一题目种子，核对预算和推理强度。</div>${choices.map((m) => `<label class="check spaced"><input type="checkbox" class="batchModel" value="${m.id}" ${m.missing || job(m) ? "disabled" : ""}><strong>${e(m.name)}</strong> · 种子 ${m.seed} · ×${m.multiplier} · ${e(m.effort || "默认")} ${m.missing ? " · 缺少密钥" : job(m) ? " · 运行中" : ""}</label>`).join("")}`,
        btn("close", "取消") + btn("batchConfirm", "核对用量", "right", "btn primary"),
      );
      return;
    }
    case "batchConfirm": {
      const ids = [...document.querySelectorAll(".batchModel:checked")].map((v) => Number(v.value));
      if (ids.length < 2) throw Error("请至少选择两个模型");
      if (new Set(S.models.filter((m) => ids.includes(m.id)).map((m) => m.seed)).size > 1)
        throw Error("请先统一所选模型的题目种子");
      confirmRun(ids, compare);
      return;
    }
    case "run":
      confirmRun([n], profile);
      return;
    case "start":
      await api("run", pending);
      closeDialog();
      toast("已加入评测队列");
      break;
    case "cancel":
      await api("cancel", { id: n });
      toast("将停止后续请求");
      break;
    case "demo": {
      const d = await api("save", { provider: "demo", model: "offline-demo", name: "离线演示" });
      mid = d.id;
      profile = "complete";
      boardKey = boardModel = "";
      await api("run", { ids: [mid], profile });
      break;
    }
    case "schedule":
      schedule(m);
      return;
    case "interval":
      $("#interval").value = n;
      cost();
      return;
    case "enable":
    case "pause":
      await api("schedule", {
        id: n,
        profile: act === "enable" ? $("#monitorProfile").value : m.monitor_profile,
        interval: act === "enable" ? Number($("#interval").value) : 0,
      });

      closeDialog();
      toast(act === "enable" ? "已开启巡检" : "已暂停巡检");
      break;
    case "archive":
    case "reset": {
      const archive = act === "archive";
      show(
        archive ? "归档模型" : "重建基线",
        `<p>${e(m.name)} 将${archive ? "从模型列表移除并停止巡检" : "对全部试卷重新收集基线"}，旧结果可在运行记录中查看。${archive ? "如需恢复，请重新接入。" : ""}</p>`,
        btn("close", "取消") + btn("do-" + act, "确认", "", "btn primary", n),
      );
      return;
    }
    case "do-archive":
    case "do-reset":
      await api(act.slice(3), { id: n });
      closeDialog();
      break;
  }
  await refresh(true);
}
document.addEventListener("click", async (evt) => {
  const el = evt.target.closest("[data-act]");
  if (!el || el.disabled || el.dataset.working || !S) return;
  el.dataset.working = "1";
  try {
    await click(el);
  } catch (err) {
    warn(err);
  } finally {
    delete el.dataset.working;
  }
});
document.addEventListener("change", (evt) => {
  const v = evt.target.value;
  switch (evt.target.id) {
    case "rankingPaper":
      boardKey = v;
      boardModel = "";
      break;
    case "profile":
      profile = v;
      break;
    case "picker":
      choose(v);
      return;
    case "filter":
      filter = v;
      break;
    case "filterLevel":
      filterLevel = v;
      break;
    case "filterProfile":
      filterProfile = v;
      break;
    default:
      return;
  }
  render();
});
window.addEventListener("resize", draw);
window.addEventListener("resize", fitScoreColumns);
refresh(true);
setInterval(() => refresh(), 2200);
