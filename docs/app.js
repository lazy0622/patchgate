const select = (id) => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role="tab"]')];
const status = select("status");
const cache = new Map();
const number = new Intl.NumberFormat("zh-CN");
const failureColors = {
  BUDGET_EXCEEDED: "#5941c5", FORMAT_ERROR: "#c34465", INVALID_PATCH: "#bc6b1d",
  UNVERIFIED_SUBMIT: "#327591", INCORRECT_FIX: "#38846b", REGRESSION: "#8948a5",
  LOCALIZATION_ERROR: "#728345", ENV_INFRA: "#626d82", UNCLASSIFIED: "#9ea9bc",
};
const failureLabels = {
  RESOLVED: "已解决", BUDGET_EXCEEDED: "预算耗尽", FORMAT_ERROR: "格式错误", INVALID_PATCH: "无效补丁",
  UNVERIFIED_SUBMIT: "未验证即提交", INCORRECT_FIX: "修复逻辑错误", REGRESSION: "引入回归",
  LOCALIZATION_ERROR: "代码定位错误", ENV_INFRA: "环境异常", UNCLASSIFIED: "未归类",
};
const exitLabels = {
  Submitted: "已提交", LimitsExceeded: "达到步数或费用上限", TimeExceeded: "达到时间上限",
  RepeatedFormatError: "连续格式错误", ContextWindowExceededError: "超出模型上下文", Unknown: "退出状态未知",
};
const gradeLabels = {resolved: "已解决", unresolved: "未解决", error: "评分报错", empty_patch: "无补丁"};
const reasonLabels = {
  ...exitLabels, step_limit: "达到步数上限", invalid_diff: "无效补丁",
  apply_check_failed: "补丁应用检查未通过", patch_apply_failed: "补丁应用失败",
};
const bypassLabels = {rejection_limit: "达到驳回次数上限", step_budget: "步数预算将尽", time_budget: "时间预算将尽"};
let index;
let view = "overview";
let revision = 0;

function escapeHTML(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function codeLabel(code, labels, fallback = "其他") {
  return '<span title="' + escapeHTML(code) + '">' + escapeHTML(labels[code] ?? fallback) + '</span>';
}

function read(path) {
  if (!cache.has(path)) {
    cache.set(path, fetch(new URL(path, import.meta.url)).then(async (response) => {
      if (!response.ok) throw new Error("HTTP " + response.status);
      if (!path.endsWith(".gz")) return response.json();
      const bytes = await response.arrayBuffer();
      // A host may apply transparent gzip decoding before returning the body.
      if (new Uint8Array(bytes, 0, 2).join(",") !== "31,139") {
        return JSON.parse(new TextDecoder().decode(bytes));
      }
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
      return new Response(stream).json();
    }).catch((error) => {
      cache.delete(path);
      throw error;
    }));
  }
  return cache.get(path);
}

function announce(message = "", error = false) {
  status.textContent = message;
  status.hidden = !message;
  status.classList.toggle("error", error);
}

function legend(label, color, code = label) {
  return '<span class="key" title="' + escapeHTML(code) + '" style="--swatch:' + color + '">' +
    escapeHTML(label) + '</span>';
}

function renderOverview() {
  const groups = Object.entries(index.groups);
  const y = (value) => 206 - value * 6;
  const grid = [0, 10, 20, 30].map((n) => (
    '<line class="grid" x1="36" x2="543" y1="' + y(n) + '" y2="' + y(n) + '"/>' +
    '<text x="27" y="' + (y(n) + 4) + '" text-anchor="end">' + n + '</text>'
  )).join("");
  const points = groups.map(([name, row], i) => {
    const x = 36 + (i + 0.5) * 507 / groups.length;
    const high = y(row.mean + row.sd);
    const low = y(row.mean - row.sd);
    const sample = row.counts.map((count, j) => (
      '<circle class="round" cx="' + (x + (j - 1) * 19) + '" cy="' + y(count) + '" r="4">' +
      '<title>' + escapeHTML(name) + ' 第 ' + (j + 1) + ' 轮 · ' + count + ' / 30</title></circle>'
    )).join("");
    return '<g><path class="mean" d="M' + x + ' ' + high + 'V' + low +
      'M' + (x - 6) + ' ' + high + 'h12M' + (x - 6) + ' ' + low + 'h12"/>' + sample +
      '<rect class="mean" x="' + (x - 4) + '" y="' + (y(row.mean) - 4) + '" width="8" height="8">' +
      '<title>均值 ' + row.mean.toFixed(2) + '，样本标准差 ' + row.sd.toFixed(2) + '</title></rect>' +
      '<text class="mean-value" x="' + x + '" y="' + (high - 11) + '" text-anchor="middle">' +
      row.mean.toFixed(2) + '</text><text x="' + x + '" y="230" text-anchor="middle">' +
      escapeHTML(name) + '</text><text x="' + x + '" y="248" text-anchor="middle">' +
      row.counts.join(" / ") + '</text></g>';
  }).join("");

  const failureNames = Object.keys(failureColors).filter((name) => (
    groups.some(([, row]) => row.failures[name])
  ));
  const failureTotal = (row) => Object.values(row.failures).reduce((sum, value) => sum + value, 0);
  const maxFailures = Math.max(1, ...groups.map(([, row]) => failureTotal(row)));
  const failures = groups.map(([name, row]) => {
    const bars = failureNames.filter((label) => row.failures[label]).map((label) => (
      '<span title="' + failureLabels[label] + ' · ' + label + ' · ' + row.failures[label] + '" style="background:' + failureColors[label] +
      ';width:' + (row.failures[label] / maxFailures * 100) + '%"></span>'
    )).join("");
    const description = failureNames.filter((label) => row.failures[label])
      .map((label) => failureLabels[label] + " " + row.failures[label]).join("，");
    return '<div class="failure-row"><span>' + escapeHTML(name) + '</span><div class="failure-bar" role="img" aria-label="' +
      escapeHTML(description || "零次失败") + '">' + bars + '</div><span>' + failureTotal(row) + '</span></div>';
  }).join("");
  select("overview").innerHTML =
    '<div class="overview-grid"><article class="card"><h2>官方评分通过数（每轮 30 题，重复 3 轮）</h2>' +
    '<p class="subtitle">空心圆：单轮通过数 · 实心方块：3 轮均值 · 竖线：±1 样本标准差</p>' +
    '<div class="scroll"><svg class="chart overview-chart" viewBox="0 0 560 261" role="img" aria-label="各配置三轮通过数和均值">' +
    grid + points + '</svg></div></article><article class="card"><h2>失败原因分布（3 轮共 90 次运行）</h2>' +
    '<p class="subtitle">按官方未通过运行汇总。因格式错误退出且未解决的归为「格式错误」。</p>' +
    '<div class="failures">' + failures + '</div><div class="failure-legend">' +
    failureNames.map((label) => legend(failureLabels[label], failureColors[label], label)).join("") + '</div></article></div>' +
    '<article class="card configs"><h2>' + (groups.length === 4 ? "四组对照配置（由左至右逐层叠加）" : "对照配置") +
    '</h2><dl>' + groups.map(([name, row]) => (
      '<div><dt>' + escapeHTML(name) + '</dt><dd>' + escapeHTML(row.description) + '</dd></div>'
    )).join("") + '</dl></article><article class="card configs"><h2>精选案例</h2><div class="case-grid">' +
    index.featured.map((item, i) => (
      '<button type="button" data-case="' + i + '"><strong>' + escapeHTML(item.label) +
      '</strong><span>' + escapeHTML(item.instance) + '</span></button>'
    )).join("") + '</div></article><p class="results-link"><a href="./results/RESULTS.md">实验结果报告</a></p>';
}

function labelFor(key) {
  return key.replace(/-r(\d)$/, " · 第 $1 轮");
}

function currentInstance() {
  const value = select("instance").value;
  return value.startsWith("case-") ? index.featured[Number(value.slice(5))].instance : value;
}

function setCase() {
  const value = select("instance").value;
  if (!value.startsWith("case-")) return;
  const item = index.featured[Number(value.slice(5))];
  select("baseline").value = item.left;
  select("variant").value = item.right;
}

function fillControls() {
  const featured = document.createElement("optgroup");
  featured.label = "精选案例";
  index.featured.forEach((item, i) => {
    featured.append(new Option(item.label + " · " + item.instance, "case-" + i));
  });
  const all = document.createElement("optgroup");
  all.label = "全部题目";
  for (const instance of index.instances) all.append(new Option(instance, instance));
  select("instance").append(featured, all);
  for (const name of Object.keys(index.groups)) {
    const field = select(name === "base" ? "baseline" : "variant");
    for (const round of [1, 2, 3]) {
      if (name === "base" && round === 1) continue;
      const key = name + "-r" + round;
      field.add(new Option(labelFor(key), key));
    }
  }
  select("instance").value = "case-0";
  setCase();
}

const eventLabels = {
  budget: "预算提醒", compaction: "观察折叠", diff_repair: "diff 校验修复",
  truncation_retry: "截断重试", fallback: "兜底提交",
};
const checkLabels = {
  worktree_diff: "工作区 diff", test_edits: "已有测试改动", verification: "有效验证", smoke: "公开冒烟测试",
};
const checkStates = {
  passed: "通过", failed: "失败", skipped: "跳过", no_matching_tests: "无匹配测试",
  inconclusive: "结果不确定", empty: "空 diff", error: "出错",
};
function eventLabel(event) {
  if (event.kind !== "gate") return eventLabels[event.kind];
  if (event.decision === "rejected") return "门控驳回";
  return event.bypass ? "门控豁免放行" : "门控通过";
}

function eventDetails(event) {
  if (event.kind === "gate") {
    const checks = Object.entries(event.checks).map(([name, result]) => (
      checkLabels[name] + " " + (checkStates[result] ?? result)
    ));
    if (event.reasons.length) checks.push("驳回原因 " + event.reasons.map((name) => checkLabels[name]).join("、"));
    if (event.bypass) checks.push("豁免原因 " + (bypassLabels[event.bypass] ?? "其他"));
    return checks.join(" · ");
  }
  if (event.kind === "compaction") {
    return "重写 " + event.rewritten + " 条历史观察，省去 " + number.format(event.savedChars) + " 字符";
  }
  if (event.kind === "truncation_retry") {
    if (event.truncated == null) return "未记录重试结果";
    return event.truncated ? "重试仍截断" : "重试未截断";
  }
  if (event.kind === "budget") {
    return (event.detail || "").replace(
      /Remaining steps: (\d+|unlimited) \/ remaining time: (\d+s|unlimited)\./,
      (_, steps, time) => "剩余步数 " + (steps === "unlimited" ? "不限" : steps) +
        " · 剩余时间 " + (time === "unlimited" ? "不限" : time.replace("s", " 秒")) + "。",
    ).replace(" Verify your changes now. You must verify before submitting.", " 请立即验证改动，提交前必须验证。");
  }
  return reasonLabels[event.reason] ?? event.reason ?? "";
}

const visibilityLabels = {full: "完整", long: "长摘录", short: "短摘录", hide: "已隐藏"};

function stepHTML(step, i) {
  const badges = step.events.map((event) => (
    '<span class="badge ' + (event.kind === "gate" ? escapeHTML(event.decision) : "") +
    '">' + escapeHTML(eventLabel(event)) + '</span>'
  )).join("");
  const caption = step.tools[0]?.command?.split("\n")[0] || "无工具动作";
  const body = step.tools.map((tool) => {
    const level = tool.visibility ? " · 上下文级别 " + codeLabel(tool.visibility, visibilityLabels) +
      (tool.foldedAt != null ? "（第 " + tool.foldedAt + " 步起已折叠）" : "") : "";
    return '<div class="tool"><pre>' + escapeHTML(tool.command || "无记录命令") +
      '</pre><p>工具观察' + level + '</p><pre>' +
      escapeHTML(tool.observation || "无记录输出") + '</pre></div>';
  }).join("");
  const events = step.events.map((event) => (
    '<p title="' + escapeHTML(event.bypass || event.reason || event.kind) + '"><strong>' +
    escapeHTML(eventLabel(event)) + '</strong> ' + escapeHTML(eventDetails(event)) + '</p>'
  )).join("");
  return '<details class="step" data-step="' + i + '"><summary><span class="step-head"><span class="step-no">#' +
    (i + 1) + '</span><span class="step-command">' + escapeHTML(caption) +
    '</span><span class="badges">' + badges + '</span></span></summary><div class="step-body">' +
    (body + events || "<p>本步无工具观察。</p>") + '</div></details>';
}

const keyEventOrder = [
  "门控驳回", "diff 校验修复", "观察折叠", "截断重试", "兜底提交", "预算提醒", "门控通过", "门控豁免放行",
];

function keyEventButtons(steps) {
  const first = new Map();
  steps.forEach((step, i) => step.events.forEach((event) => {
    const label = eventLabel(event);
    if (!first.has(label)) first.set(label, i);
  }));
  const buttons = keyEventOrder.filter((label) => first.has(label)).map((label, i) => (
    '<button type="button" data-jump="' + first.get(label) + '" aria-pressed="' + (i === 0) + '">' +
    label + ' #' + (first.get(label) + 1) + '</button>'
  )).join("");
  return buttons ? '<div class="key-events" role="group" aria-label="关键事件跳转">' + buttons + '</div>' : "";
}

function tracePanel(key, trace) {
  const grade = trace.grade;
  const resolved = grade.resolved ? "已解决" : grade.status === "error" ? "评分报错" : "未解决";
  const failed = ["f2p_failed", "p2p_failed"].map((field) => {
    const label = field === "f2p_failed" ? "FAIL_TO_PASS" : "PASS_TO_PASS";
    const tests = grade[field];
    return '<p>' + label + ' 失败 ' + tests.length + (tests.length ? ' · ' + escapeHTML(tests.join(" · ")) : "") + '</p>';
  }).join("");
  return '<article class="card"><div class="trace-title"><div><h2>' + escapeHTML(labelFor(key)) +
    '</h2><p class="subtitle">' + trace.steps.length + ' 步 · ' + codeLabel(trace.exit, exitLabels) +
    ' · ' + codeLabel(trace.attribution, failureLabels) + '</p></div><span class="grade ' +
    (grade.resolved ? "good" : "") + '" title="' + escapeHTML(grade.status) + '">官方评分：' + resolved +
    '</span></div><div class="trace-actions"><button type="button" class="download" data-otel="' +
    escapeHTML(key) + '">导出追踪 (OTLP)</button>' + keyEventButtons(trace.steps) +
    '</div><div class="steps">' + trace.steps.map(stepHTML).join("") +
    '</div><details class="verdict"><summary>评分明细</summary><p>' + codeLabel(grade.status, gradeLabels) +
    (grade.reason ? " · " + codeLabel(grade.reason, reasonLabels, grade.reason) : "") + '</p>' + failed +
    '</details><details class="diff"><summary>最终 diff</summary><pre>' +
    escapeHTML(trace.diff || "无提交补丁") + '</pre></details></article>';
}

function renderCompare(traces, keys) {
  const panel = select("compare");
  panel.innerHTML = '<div class="compare-grid">' +
    keys.map((key) => tracePanel(key, traces[key])).join("") + '</div>';
  panel.querySelectorAll('[data-jump][aria-pressed="true"]').forEach((button) => jumpToEvent(button, false));
}

function jumpToEvent(button, focus = true) {
  const card = button.closest(".card");
  const list = card.querySelector(".steps");
  const target = list.querySelector('[data-step="' + button.dataset.jump + '"]');
  card.querySelector('[data-jump][aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
  button.setAttribute("aria-pressed", "true");
  list.querySelector(".is-key")?.classList.remove("is-key");
  target.open = true;
  target.classList.add("is-key");
  list.scrollTop += target.getBoundingClientRect().top - list.getBoundingClientRect().top;
  if (focus) target.querySelector("summary").focus({preventScroll: true});
}

function renderTokens(traces, keys, selected = 1) {
  const key = keys[selected];
  const rows = traces[key].steps.flatMap((step, i) => step.requests.map((usage, attempt) => ({
    ...usage, step: i + 1,
    events: step.events.filter((event) => (
      (event.kind === "compaction" && attempt === 0) ||
      (event.kind !== "compaction" && attempt === step.requests.length - 1)
    )),
  })));
  const withPrompt = rows.filter((row) => row.prompt != null);
  const withCache = withPrompt.filter((row) => row.cached != null);
  const totalInput = withPrompt.reduce((sum, row) => sum + row.prompt, 0);
  const measuredInput = withCache.reduce((sum, row) => sum + row.prompt, 0);
  const hits = withCache.reduce((sum, row) => sum + row.cached, 0);
  const hitRate = measuredInput > 0 ? (hits / measuredInput * 100).toFixed(2) + "%" : "无可用用量";
  const maximum = Math.max(1, ...rows.map((row) => row.prompt ?? 0));
  const tick = Math.ceil(maximum / 4000) * 1000;
  const y = (count) => 239 - count * 205 / (tick * 4);
  const grid = Array.from({length: 5}, (_, i) => {
    const label = i === 0 ? "0" : number.format(i * tick);
    return '<line class="grid" x1="58" x2="1030" y1="' + y(i * tick) + '" y2="' + y(i * tick) +
      '"/><text x="51" y="' + (y(i * tick) + 4) + '" text-anchor="end">' + label + '</text>';
  }).join("");
  const width = 974 / Math.max(rows.length, 1);

  function rect(x, top, bottom, className) {
    return '<rect class="' + className + '" x="' + x + '" y="' + top + '" width="' +
      Math.max(width - 1.4, 1) + '" height="' + (bottom - top) + '"/>';
  }

  const descriptions = rows.map((row, i) => (
    "请求 " + (i + 1) + " · 第 " + row.step + " 步" +
    (row.attempt ? (row.attempt === "first" ? " · 首次调用" : " · 重试") : "") +
    " · 输入 " + (row.prompt == null ? "未知" : number.format(row.prompt)) +
    " · 命中 " + (row.cached == null ? "未知" : number.format(row.cached)) +
    " · 未命中 " + (row.missed == null ? "未知" : number.format(row.missed)) +
    row.events.map((event) => " · " + eventLabel(event)).join("")
  ));
  const bars = rows.map((row, i) => {
    const x = 58 + i * width;
    const mid = x + width / 2;
    const bar = row.cached == null
      ? rect(x, y(row.prompt ?? 0), y(0), "bar-unknown")
      : rect(x, y(row.cached), y(0), "bar-hit") + rect(x, y(row.prompt), y(row.cached), "bar-miss");
    const label = escapeHTML(descriptions[i]);
    return '<g role="button" tabindex="0" aria-pressed="false" aria-label="' + label + '" data-request="' + i +
      '"><title>' + label + '</title>' + rect(x, 17, 239, "target") + bar + row.events.filter((event) => (
        event.kind === "compaction" || (event.kind === "gate" && event.decision === "rejected")
      )).map((event) => (
        event.kind === "compaction"
          ? '<path fill="#137359" d="M' + mid + ' 8l5 6-5 6-5-6z"/>'
          : '<circle fill="#b82c47" cx="' + mid + '" cy="14" r="4.5"/>'
      )).join("") + '</g>';
  }).join("");
  const ticks = rows.map((_, i) => i === 0 || (i + 1) % 10 === 0
    ? '<text text-anchor="middle" x="' + (58 + (i + 0.5) * width) + '" y="258">' + (i + 1) + '</text>' : ""
  ).join("");
  const panel = select("tokens");
  panel.innerHTML = '<article class="card"><div class="tokens-header"><div><h2>逐请求输入 Token 与缓存命中</h2>' +
    '<p class="subtitle">按调用顺序排列。点击任一根柱查看该步缓存命中与触发事件。</p>' +
    '<p class="subtitle">缓存命中数取自本地 vLLM 返回的 usage 字段。</p></div>' +
    '<div class="token-sides"><span>切换配置轨迹</span><div role="group" aria-label="切换配置轨迹">' +
    keys.map((option, i) => (
      '<button type="button" data-side="' + i + '" aria-pressed="' + (i === selected) + '">' +
      escapeHTML(labelFor(option)) + '</button>'
    )).join("") + '</div></div></div><p class="token-totals" aria-live="polite">当前轨迹总输入 <strong>' +
    (withPrompt.length ? number.format(totalInput) : "无可用用量") + '</strong> · 缓存命中占比 <strong>' +
    hitRate + '</strong></p>' + (withPrompt.length < rows.length || withCache.length < rows.length
      ? '<p class="subtitle">' + (withPrompt.length < rows.length ? "总输入仅统计有输入用量的请求。 " : "") +
        (withCache.length < rows.length ? "命中占比仅统计有缓存明细和输入用量的请求。" : "") + '</p>' : '') +
    '<div class="token-legend">' +
    legend("缓存命中", "var(--hit)") + legend("未命中", "var(--miss)") +
    (rows.some((row) => row.cached == null) ? legend("缓存明细缺失", "#aab2c2") : "") +
    legend("◆ 观察折叠", "#137359") + legend("● 门控驳回", "#b82c47") +
    '</div><div class="scroll"><svg class="chart token-chart" viewBox="0 0 1050 270" role="group" aria-label="逐请求输入 token 堆叠图">' +
    grid + bars + ticks + '</svg></div><p class="request-detail" role="status">' +
    (rows.length ? "点击上方任一柱，查看该次请求的输入 Token、缓存命中与所在步骤。"
      : "这条轨迹没有记录模型请求。") + '</p></article>';
  panel.querySelectorAll("[data-side]").forEach((button) => button.addEventListener("click", () => {
    if (Number(button.dataset.side) === selected) return;
    renderTokens(traces, keys, Number(button.dataset.side));
    panel.querySelector('[data-side][aria-pressed="true"]').focus();
  }));
  const chart = panel.querySelector(".token-chart");
  const inspect = (target) => {
    if (!target) return;
    chart.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
    target.setAttribute("aria-pressed", "true");
    select("tokens").querySelector(".request-detail").textContent = descriptions[Number(target.dataset.request)];
  };
  chart.addEventListener("click", (event) => inspect(event.target.closest("[data-request]")));
  chart.addEventListener("keydown", (event) => {
    if (["Enter", " "].includes(event.key)) {
      event.preventDefault();
      inspect(event.target.closest("[data-request]"));
    }
  });
}

async function update() {
  const active = ++revision;
  select("controls").hidden = !index || view === "overview";
  if (!index || view === "overview") {
    if (index) announce();
    return;
  }
  const panel = select(view);
  panel.replaceChildren();
  const instance = currentInstance();
  const keys = [select("baseline").value, select("variant").value];
  announce("正在读取 " + instance + " 的轨迹…");
  try {
    const traces = await read("./data/traces/" + encodeURIComponent(instance) + ".json.gz");
    if (active !== revision) return;
    if (view === "compare") renderCompare(traces, keys);
    else renderTokens(traces, keys);
    announce();
  } catch (error) {
    if (active === revision) announce("读取轨迹失败（" + error.message + "）。", true);
  }
}

function showTab(tab) {
  view = tab.getAttribute("aria-controls");
  for (const element of tabs) {
    element.setAttribute("aria-selected", element === tab);
    element.tabIndex = element === tab ? 0 : -1;
    select(element.getAttribute("aria-controls")).hidden = element !== tab;
  }
  update();
}

for (const [i, tab] of tabs.entries()) {
  tab.addEventListener("click", () => showTab(tab));
  tab.addEventListener("keydown", (event) => {
    const target = {
      ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i + tabs.length - 1) % tabs.length,
      Home: 0, End: tabs.length - 1,
    }[event.key];
    if (target == null) return;
    event.preventDefault();
    showTab(tabs[target]);
    tabs[target].focus();
  });
}
function syncHash() {
  const value = select("instance").value;
  history.replaceState(null, "", value.startsWith("case-") ? "#" + value : location.pathname + location.search);
}
select("instance").addEventListener("change", () => { setCase(); syncHash(); update(); });
select("overview").addEventListener("click", (event) => {
  const button = event.target.closest("[data-case]");
  if (!button) return;
  select("instance").value = "case-" + button.dataset.case;
  setCase();
  syncHash();
  const tab = select("tab-compare");
  showTab(tab);
  tab.focus({preventScroll: true});
  tab.scrollIntoView({block: "center"});
});
select("baseline").addEventListener("change", update);
select("variant").addEventListener("change", update);
select("compare").addEventListener("click", async (event) => {
  const jump = event.target.closest("[data-jump]");
  if (jump) {
    jumpToEvent(jump);
    return;
  }
  const button = event.target.closest("[data-otel]");
  if (!button) return;
  const instance = currentInstance();
  const key = button.dataset.otel;
  button.disabled = true;
  try {
    const payloads = await read("./data/otel/" + encodeURIComponent(instance) + ".json.gz");
    const url = URL.createObjectURL(new Blob([JSON.stringify(payloads[key])], {type: "application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = instance + "-" + key + ".otlp.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) {
    announce("导出追踪失败（" + error.message + "）。", true);
  } finally {
    button.disabled = false;
  }
});

try {
  const linked = /^#case-(\d+)$/.exec(location.hash);
  index = await read("./data/index.json");
  const first = index.dates[0];
  const last = index.dates.at(-1);
  select("dates").textContent = (first === last ? first : first + " 至 " + last) + "（UTC+8）";
  renderOverview();
  fillControls();
  if (linked && index.featured[Number(linked[1])]) {
    select("instance").value = "case-" + linked[1];
    setCase();
    showTab(select("tab-compare"));
  } else {
    update();
  }
} catch (error) {
  announce("读取数据失败（" + error.message + "）。请通过静态 HTTP 服务打开。", true);
}
