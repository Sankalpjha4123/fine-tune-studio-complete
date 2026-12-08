"use strict";
/* Fine-Tune Studio front end: plain JavaScript, hash routing, no build step.
   Fine-tune menu: 1 jobs · 2 new fine-tune (6-step wizard) · 3 datasets · 4 playground.
   A job page continues with 7 training · 8 evaluation · 9 save & deploy. */

const view = document.getElementById("view");
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let pollTimer = null;
let HW = { cuda: false, models: [], target_modules: [] };
const ALL_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
const METHOD_NAME = { qlora: "QLoRA", lora: "LoRA", full: "Full fine-tuning" };
const ACCEPT = ".jsonl,.ndjson,.json,.yaml,.yml,.csv,.tsv,.xlsx,.parquet,.feather,.arrow,.xml,.sqlite,.sqlite3,.db," +
  ".pdf,.docx,.txt,.md,.html,.htm,.zip,.tar,.gz,.tgz,.bz2,.tbz2,.xz,.txz";

/* Every URL is relative to the page, so the Studio also works behind a path prefix,
   e.g. JupyterLab's https://<host>/.../proxy/8800/ */
const BASE = new URL(".", location.href.split("#")[0]).href;   // ends with "/"
const url = path => BASE + String(path).replace(/^\//, "");

async function api(path, opts = {}) {
  const init = { ...opts };
  if (opts.json !== undefined) {
    init.method = init.method || "POST";
    init.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
    init.body = JSON.stringify(opts.json);
    delete init.json;
  }
  const res = await fetch(url(path), init);
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) throw new Error((data && data.detail) || res.statusText);
  return data;
}

function toast(msg, bad = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "show" + (bad ? " bad" : "");
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.className = ""), 4200);
}

/* "Are you sure?" box drawn by the page. Some embedded browsers block window.confirm():
   it returns false without showing anything, so Delete silently did nothing. */
function ask(message, okLabel = "Delete") {
  return new Promise(resolve => {
    const box = document.createElement("div");
    box.className = "modal";
    box.innerHTML = `<div class="modal-card" role="dialog" aria-modal="true"><p>${esc(message)}</p>
      <div class="row end"><button class="btn" data-a="0">Cancel</button><button class="btn danger" data-a="1">${esc(okLabel)}</button></div></div>`;
    const onKey = e => { if (e.key === "Escape") done(false); };
    const done = ok => { document.removeEventListener("keydown", onKey); box.remove(); resolve(ok); };
    box.onclick = e => {
      if (e.target === box) return done(false);  // click outside the card = cancel
      const b = e.target.closest("[data-a]");
      if (b) done(b.dataset.a === "1");
    };
    document.addEventListener("keydown", onKey);
    document.body.appendChild(box);
    $('[data-a="0"]', box).focus();  // Enter alone never deletes
  });
}

function poll(fn, ms) {
  clearInterval(pollTimer);
  pollTimer = setInterval(() => fn().catch(() => {}), ms);
}
const stopPoll = () => clearInterval(pollTimer);

function debounce(fn, ms) {
  let h;
  return (...a) => { clearTimeout(h); h = setTimeout(() => fn(...a), ms); };
}

const fmtDate = ts => ts ? new Date(ts * 1000).toLocaleString([], { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }) : "–";
const fmtDur = s => {
  if (s == null) return "–";
  s = Math.round(s);
  const m = Math.floor(s / 60), sec = s % 60;
  return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : m ? `${m}m ${sec}s` : `${sec}s`;
};
const fmtMin = m => m >= 60 ? fmtDur(m * 60) : `${Math.round(m * 10) / 10} min`;  // a time limit or estimate in minutes
const fmtNum = n => n == null ? "–" : Number(n).toLocaleString();
const fmtLoss = v => v == null ? "–" : Number(v).toFixed(3);
const fmtPct = v => v == null ? "–" : `${Math.round(v * 1000) / 10}%`;
const fmtVal = v => Array.isArray(v) ? v.join(", ") : typeof v === "boolean" ? (v ? "On" : "Off")
  : typeof v === "number" && v !== 0 && Math.abs(v) < 0.001 ? v.toExponential().replace("e-", "e-") : String(v ?? "–");
const fmtParams = n => n == null ? "–" : n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : fmtNum(n);
const pill = (s, label) => `<span class="pill ${esc(s)}">${esc(label || s)}</span>`;
const pct = (a, b) => b ? Math.min(100, Math.round(100 * a / b)) : 0;
const bar = (a, b) => `<div class="bar" title="${a}/${b || "?"}"><i style="width:${pct(a, b)}%"></i></div>`;
const modelName = id => (HW.models.find(m => m.id === id) || {}).name || id;
const stat = (v, label) => `<div class="stat"><b>${v}</b><span>${esc(label)}</span></div>`;
const errBox = msg => `<div class="errbox">${esc(msg)}</div>`;
const spinner = text => `<span class="spin"></span>${text}`;
const ACTIVE = ["queued", "starting", "running"];
const pageHead = (title, sub, actions = "") =>
  `<div class="page-head"><div><h1>${title}</h1>${sub ? `<p class="sub">${sub}</p>` : ""}</div><div class="row">${actions}</div></div>`;

/* ------------------------------------------------------------------ router */

const routes = {
  jobs: jobsView, job: jobView, new: newView, datasets: datasetsView, playground: playgroundView,
  hub: hubView, inference: inferenceView, deployments: inferenceView,
};

async function route() {
  stopPoll();
  const parts = (location.hash || "#/jobs").replace(/^#\/?/, "").split("/");
  let page = parts[0] || "jobs";
  const id = parts[1] ? decodeURIComponent(parts[1]) : undefined;
  if (page === "jobs" && id) page = "job";
  const nav = page === "job" ? "jobs" : page === "deployments" ? "inference" : page;
  $$("nav a").forEach(a => a.classList.toggle("active", a.dataset.nav === nav));
  try {
    await (routes[page] || jobsView)(id);
  } catch (e) {
    view.innerHTML = `<div class="card">${errBox(e.message)}</div>`;
  }
}
window.addEventListener("hashchange", route);

$("#ftToggle").onclick = () => {
  const open = $("#ftToggle").getAttribute("aria-expanded") !== "true";
  $("#ftToggle").setAttribute("aria-expanded", open);
  $("#ftMenu").hidden = !open;
};

(async () => {
  try { HW = await api("/api/models"); } catch { /* server still starting */ }
  try {
    const hw = await api("/api/hardware");
    $("#hw").innerHTML = `<b>This machine</b><br>${hw.gpus.length ? hw.gpus.map(g => esc(g.name) + ` (${g.memory_gb} GB)`).join("<br>")
      : "No GPU · training runs on the CPU"}<br>${hw.cpu_threads} CPU threads · ${hw.ram_total_gb} GB RAM`;
  } catch { $("#hw").textContent = ""; }
  route();
})();

/* ------------------------------------------------------------------ 1. jobs list */

async function jobsView() {
  const draw = async () => {
    const jobs = await api("/api/jobs");
    const rows = jobs.map(j => {
      const acc = j.accuracy && j.accuracy.tuned != null ? `${fmtPct(j.accuracy.base)} → <b>${fmtPct(j.accuracy.tuned)}</b>` : "–";
      const prog = ACTIVE.includes(j.status)
        ? `${bar(j.step, j.max_steps)}<div class="small muted">${j.status === "queued" ? "waiting" : `step ${j.step}/${j.max_steps || "?"}`}</div>`
        : ["running", "pending"].includes(j.eval_status) ? `<span class="small">${spinner("evaluating")}</span>`
        : j.hub_status ? `<span class="small muted">${j.hub_status === "ready" ? "saved to hub" : esc(j.hub_status)}</span>` : "";
      return `<tr class="click" data-id="${esc(j.id)}">
        <td><b>${esc(j.name)}</b><div class="small muted">${fmtDate(j.created_at)}</div></td>
        <td>${esc(modelName(j.model))}<div class="small muted">${esc(METHOD_NAME[j.method] || j.method || "")} · ${esc(j.device || "cpu")}</div></td>
        <td>${esc(j.dataset_name)}</td>
        <td>${pill(j.status)}${j.stopped_early ? `<div class="small muted">stopped early</div>` : ""}</td>
        <td>${prog}</td>
        <td class="small">${acc}</td>
        <td class="small">${fmtDur(j.duration)}</td></tr>`;
    }).join("");
    view.innerHTML = pageHead("Fine-tune jobs", "Every training run, its progress and how it scored against the original model.",
      `<a class="btn primary" href="#/new">＋ New fine-tune</a>`) +
      `<div class="card tbl">${jobs.length ? `<table><thead><tr><th>Name</th><th>Model</th><th>Dataset</th><th>Status</th>
        <th>Progress</th><th>Accuracy (original → tuned)</th><th>Time</th></tr></thead><tbody>${rows}</tbody></table>`
        : `<div class="empty">No fine-tune jobs yet. <a href="#/new">Start one</a>.</div>`}</div>`;
    $$("tr.click").forEach(tr => tr.onclick = () => (location.hash = `#/jobs/${tr.dataset.id}`));
    return jobs.some(j => ACTIVE.includes(j.status) || ["running", "pending"].includes(j.eval_status) || j.hub_status === "building");
  };
  if (await draw()) poll(async () => { if (!(await draw())) stopPoll(); }, 4000);
}

/* ------------------------------------------------------------------ dataset upload + report (shared) */

const CLEAN_LABELS = {
  removed_duplicates: "duplicate rows removed",
  removed_empty_or_placeholder: "empty or placeholder rows (N/A, null, -) removed",
  removed_answer_equals_question: "rows where the answer only repeats the question removed",
  excluded_too_long: "rows too long to train on set aside",
  excluded_number_mismatch: "rows set aside: a number in the answer is not in its context",
  excluded_conflicts: "rows set aside: the same question has different answers",
  masked_email: "email addresses masked",
  masked_phone: "phone numbers masked",
  masked_pan: "PAN numbers masked",
};

function reportHtml(m) {
  const s = m.stats || {}, c = m.counts || {};
  const removed = (s.removed_duplicates || 0) + (s.removed_empty_or_placeholder || 0) + (s.removed_answer_equals_question || 0);
  const masked = (s.masked_email || 0) + (s.masked_phone || 0) + (s.masked_pan || 0);
  const steps = Object.entries(CLEAN_LABELS).filter(([k]) => s[k]).map(([k, label]) => `<li><b>${fmtNum(s[k])}</b> ${label}</li>`);
  const text = m.kind === "text";
  return `<div class="grid g4 stats">
      ${stat(fmtNum(s.rows_in), text ? "Text pieces" : "Rows in the file")}
      ${stat(fmtNum(s.kept ?? ((c.train || 0) + (c.val || 0) + (c.test || 0))), "Kept for training")}
      ${stat(fmtNum(removed), "Removed (empty, duplicate)")}
      ${stat(fmtNum(s.excluded || 0), "Set aside (suspicious)")}
    </div>
    <div class="grid g4 stats">${stat(fmtNum(c.train), "Training")}${stat(fmtNum(c.val), "Validation")}${stat(fmtNum(c.test), "Test (unseen)")}${stat(fmtNum(masked), "Personal data masked")}</div>
    <p class="small muted">Detected: ${esc(m.structure_label || m.structure || "")}${m.pages ? ` · ${m.pages} pages` : ""} · about ${fmtNum(m.avg_chars)} characters per example${m.has_context ? " · context added to each question" : ""}${m.has_group ? " · company / group added to each question" : ""}</p>
    ${text ? `<div data-qbox></div>` : ""}
    ${steps.length ? `<h3>What the automatic cleaning did</h3><ul class="sugg-list">${steps.join("")}</ul>` : `<p class="small muted">No problems were found in the data.</p>`}
    ${m.note ? `<p class="small muted">${esc(m.note)}</p>` : ""}
    ${(m.preview || []).length ? `<details><summary>See converted examples (JSONL)</summary><pre>${esc(m.preview.map(r => JSON.stringify(r)).join("\n"))}</pre></details>` : ""}
    ${(m.excluded || []).length ? `<details><summary>Review the ${m.excluded.length} rows that were set aside</summary><div class="tbl"><table>
      <thead><tr><th>Row</th><th>Question</th><th>Answer</th><th>Reason</th></tr></thead><tbody>
      ${m.excluded.map(x => `<tr><td>${x.row ?? ""}</td><td>${esc(x.question)}</td><td>${esc(x.answer)}</td><td class="small">${esc(x.reason)}</td></tr>`).join("")}
      </tbody></table></div></details>` : ""}`;
}

/* questions from a document: a plain-text dataset gets question-answer pairs written from it (convert_worker.py) */
function questionsBox(m) {
  const q = m.questions || {};
  if (q.status === "running") {
    const writing = q.stage === "writing";
    return `<div class="infobox"><b>Writing questions from this document…</b>
      ${writing ? `${fmtNum(q.done)} of ${fmtNum(q.total)} ${esc(q.unit || "passages")}${q.eta_sec ? ` · about ${fmtDur(q.eta_sec)} left` : ""}`
        : esc({ starting: "Starting…", loading: `Loading ${q.model || "the model"}…`, cleaning: "Cleaning and splitting the questions…" }[q.stage] || "Working…")}
      ${writing ? bar(q.done, q.total) : ""}
      <p class="small muted">${q.per_passage === 0
        ? "The whole document is read in order: every match box (score, scorers, stadium, attendance, referee and the other officials, managers, captains) is read directly, the model writes a question for every fact of the rest, part by part, then asks again about sentences no question covers."
        : `The model reads each passage and writes about ${q.per_passage || 5} questions about its facts.`} You can leave this page; it keeps running.</p></div>`;
  }
  if (q.status === "completed") {
    const c = q.counts || {}, st = q.stats || {};
    return `<div class="okbox">✓ Questions written: <b>${fmtNum((c.train || 0) + (c.val || 0) + (c.test || 0))}</b> question-answer pairs
      from ${fmtNum(st.passages_used)} passages (${fmtNum(c.train)} training, ${fmtNum(c.val)} validation, ${fmtNum(c.test)} test).
      ${st.matches != null ? `${fmtNum(st.from_match_boxes)} of them were read directly from ${fmtNum(st.matches)} match boxes; ${fmtNum(st.from_parts)} were written for ${fmtNum(st.parts)} parts of the other text and ${fmtNum(st.from_gap_check)} by the gap check.`
        : st.from_result_lines ? `${fmtNum(st.from_result_lines)} of them were read directly from match results.` : ""}
      ${st.dropped ? `${fmtNum(st.dropped)} were dropped by the checks.` : ""}</div>
      ${st.fact_sentences ? `<div class="${st.coverage_pct >= 95 ? "okbox" : "warnbox"}"><b>Coverage: ${st.coverage_pct}%</b> — ${fmtNum(st.covered)} of ${fmtNum(st.fact_sentences)} sentences with facts in the text have a question
        (${fmtNum(st.covered_before_gap_check)} before the gap check). Every field of the match boxes has its own question.
        ${(q.uncovered_sample || []).length ? `<details><summary>Sentences still without a question (${fmtNum(st.fact_sentences - st.covered)}; the first ${q.uncovered_sample.length} shown)</summary>
          <ul class="small">${q.uncovered_sample.map(u => `<li><span class="muted">${esc(u.article)}:</span> ${esc(u.sentence)}</li>`).join("")}</ul></details>` : ""}</div>` : ""}
      <div class="row end">${qControls(q, "Make questions again")}
        <button class="btn primary" data-qopen="${esc(q.new_id)}">Use the questions dataset</button></div>`;
  }
  return `<div class="warnbox"><b>This is a document without questions.</b> Trained as it is, the model only learns to continue the text.
      To teach it to <b>answer questions</b> about it, let the Studio write question-answer pairs first: the model reads every passage
      and writes questions about its facts, with answers taken only from that passage (a made-up number is dropped).
      The result is a new Q&amp;A dataset; training it with the goal <i>Remember the data</i> then adds 5 extra questions per fact.</div>
    ${q.status === "failed" ? errBox(`The last attempt failed: ${q.error || "unknown error"}`) : ""}
    <div class="row end">${qControls(q, "Make questions", true)}</div>`;
}

// how many questions: "Every fact" (0, the default) or about 3 / 5 / 8 per passage
function qControls(q, label, primary) {
  const sel = 0;  // "Every fact" is suggested, also when making them again after a run with a fixed count
  return `<label class="small muted">Questions
      <select data-qn>${[[0, "Every fact"], [3, "3 per passage"], [5, "5 per passage"], [8, "8 per passage"]].map(([n, t]) =>
        `<option value="${n}" ${n === sel ? "selected" : ""}>${t}</option>`).join("")}</select></label>
    <button class="btn ${primary ? "primary" : ""}" data-qmake>${esc(label)}</button>`;
}

// fills the [data-qbox] in `root` for dataset `m`; onDone(newMeta) is called when the questions dataset is chosen
function wireQuestions(root, m, onDone) {
  const box = $("[data-qbox]", root);
  if (!box) return;
  const draw = () => {
    box.innerHTML = questionsBox(m);
    const make = $("[data-qmake]", box), open = $("[data-qopen]", box);
    if (make) make.onclick = async () => {
      make.disabled = true;
      try {
        m.questions = await api(`/api/datasets/${m.id}/questions`, { json: { per_passage: Number($("[data-qn]", box).value) } });
        draw();
      } catch (e) { toast(e.message, true); make.disabled = false; }
    };
    if (open) open.onclick = async () => onDone(await api(`/api/datasets/${open.dataset.qopen}`));
    if ((m.questions || {}).status === "running") setTimeout(async () => {
      if (!document.body.contains(box)) return;  // the page was left: stop polling
      try { m.questions = (await api(`/api/datasets/${m.id}`)).questions; } catch (e) { /* try again next time */ }
      draw();
    }, 3000);
  };
  draw();
}

function previewTable(rows) {
  if (!rows || !rows.length) return "";
  const cols = Object.keys(rows[0]);
  return `<div class="tbl"><table><thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>
    ${rows.map(r => `<tr>${cols.map(c => `<td class="small">${esc(r[c])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

/* uploader(el, onReady, label): drop zone -> detect -> (column mapping only if unsure) -> clean -> report */
function uploader(el, onReady, actionLabel) {
  el.innerHTML = `<label class="drop" id="drop"><input type="file" id="file" hidden accept="${ACCEPT}">
      <b>Drop a file here or click to choose</b>
      <span>JSONL · JSON · YAML · CSV · TSV · Excel · Parquet · Arrow · XML · SQLite · PDF · Word · TXT · HTML · ZIP / TAR / GZ</span></label>
    <p class="hint">Any layout works: question and answer columns with any names, chat messages, multi-turn chats, Alpaca,
      ShareGPT, prompt / completion, nested JSON (e.g. TAT-QA, FinQA: questions found inside, with their tables and text as
      context), a database table, a document, or an archive of these. Everything else is automatic: broken characters are fixed,
      empty rows, duplicates and contradicting answers are removed, emails and phone numbers are masked, and the data is
      converted to chat JSONL and split into training, validation and test.</p>
    <div id="upOut"></div>`;
  const input = $("#file", el), drop = $("#drop", el), out = $("#upOut", el);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) go(e.dataTransfer.files[0]); };
  input.onchange = () => input.files[0] && go(input.files[0]);

  async function go(file) {
    out.innerHTML = `<div class="card soft">${spinner(`Reading <b>${esc(file.name)}</b>… (a large archive can take a minute or two)`)}</div>`;
    const fd = new FormData();
    fd.append("file", file);
    let up;
    try { up = await api("/api/uploads", { method: "POST", body: fd }); } catch (e) { out.innerHTML = errBox(e.message); return; }
    const ins = up.inspect, name = file.name.replace(/\.[^.]+$/, "");
    if (ins.confident) return prepare(up, name, null);
    const sel = (k, label, req) => `<div class="field"><label>${label}${req ? " (required)" : ""}</label><select data-map="${k}">
        <option value="">${req ? "Choose a column…" : "(none)"}</option>
        ${ins.columns.map(c => `<option ${ins.mapping[k] === c ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></div>`;
    out.innerHTML = `<div class="card soft"><h3>Which column is which?</h3>
      <p class="sub">${esc(ins.structure_label)} with ${fmtNum(ins.rows)} rows. The column names were not recognised, so match them once; the rest is automatic.</p>
      <div class="grid g4">${sel("question", "Question", 1)}${sel("answer", "Answer", 1)}${sel("context", "Context")}${sel("group", "Company / group")}</div>
      ${previewTable(ins.preview)}
      ${ins.can_generate ? `<div class="infobox">No question or answer columns in this file? The Studio can
        <b>generate the questions from the table</b>: each row is asked about, and nearby rows become the context.</div>` : ""}
      <div class="row end">${ins.can_generate ? `<button class="btn" id="doGen">Generate questions from the table</button>` : ""}
        <button class="btn primary" id="doPrep">Clean and convert</button></div></div>`;
    if ($("#doGen", out)) $("#doGen", out).onclick = () => prepare(up, name, null, true);
    $("#doPrep", out).onclick = () => {
      const mapping = {};
      $$("[data-map]", out).forEach(s => (mapping[s.dataset.map] = s.value));
      if (!mapping.question || !mapping.answer) return toast("Choose the question and the answer columns", true);
      prepare(up, name, mapping);
    };
  }

  async function prepare(up, name, mapping, generate = false) {
    out.innerHTML = `<div class="card soft">${spinner(generate ? "Generating questions from the table, then cleaning and converting…"
      : `Detected <b>${esc(up.inspect.structure_label)}</b>. Cleaning and converting to JSONL…`)}</div>`;
    let meta;
    try { meta = await api("/api/datasets/prepare", { json: { upload_id: up.upload_id, name, mapping, generate } }); }
    catch (e) { out.innerHTML = errBox(e.message); return; }
    out.innerHTML = `<div class="card soft"><div class="okbox">✓ <b>${esc(meta.name)}</b> is ready: ${fmtNum(meta.counts.train)} training,
      ${fmtNum(meta.counts.val)} validation and ${fmtNum(meta.counts.test)} test examples.</div>${reportHtml(meta)}
      <div class="row end"><button class="btn primary" id="useDs">${actionLabel}</button></div></div>`;
    $("#useDs", out).onclick = () => onReady(meta);
    wireQuestions(out, meta, onReady);
  }
}

/* ------------------------------------------------------------------ 2. new fine-tune wizard (steps 1-6) */

let W = null;
const newDraft = () => ({ step: 1, done: 0, model: null, dataset: null, dsTab: "upload", plan: null, method: null,
  rec: null, settings: null, compute: null, est: null, name: "", from: null, showSettings: false, showAdvanced: false,
  goal: "seen", limitByUser: false });  // limitByUser: the time limit was typed in step 5, so it is no longer filled in

// What the fine-tuned model should be good at: picks the settings and which checkpoint is kept (planner.GOALS)
const GOALS = [  // ids stay seen/both/unseen (saved jobs use them); the names say what the model is for
  { id: "seen", name: "Remember the data", line: "Answer questions about your data, also when they are asked in other words.",
    focus: "Recommended for a Q&A assistant",
    note: "Writes 5 extra questions per fact before training, more epochs, a bigger adapter; keeps the last step. In our pilot, questions asked in new words went from 22% to 82% right." },
  { id: "both", name: "Balanced", line: "Good on your data and reasonable on other questions.", focus: "Focus: both",
    note: "3 extra questions per fact, a few epochs, a medium adapter; keeps the checkpoint that is almost the best on new questions." },
  { id: "unseen", name: "New questions (style)", line: "Learn the answer style and format for questions outside your data.",
    focus: "Focus: validation loss",
    note: "No extra questions, early stopping; keeps the checkpoint best on new questions. It does not learn new facts." },
];
const GOAL_NAME = Object.fromEntries(GOALS.map(g => [g.id, g.name]));

const STEPS = [
  { n: 1, title: "Select model", hint: "The base model to fine-tune.", sum: () => modelName(W.model) },
  { n: 2, title: "Select dataset", hint: "Upload a file in any format, or pick a saved dataset.",
    sum: () => W.dataset ? `${W.dataset.name} · ${fmtNum(W.dataset.counts.train)} training rows` : "" },
  { n: 3, title: "Training method", hint: "Shown only if it fits this model and this machine.", sum: () => METHOD_NAME[W.method] || "" },
  { n: 4, title: "Goal and settings", hint: "Choose what the model should be good at; the settings are filled in for it.",
    sum: () => W.settings ? `${GOAL_NAME[W.goal] || ""} · ${W.settings.epochs} epoch(s) · learning rate ${fmtVal(W.settings.learning_rate)} · batch ${W.settings.batch_size} × ${W.settings.grad_accum}` : "" },
  { n: 5, title: "Compute", hint: "Where training runs. Detected automatically; you can change it.",
    sum: () => W.compute ? `${deviceName(W.compute.device)} · time limit ${W.compute.max_runtime_min} min` : "" },
  { n: 6, title: "Review and start", hint: "Check everything once, then start.", sum: () => "" },
];
const STEP_BODY = { 1: stepModel, 2: stepDataset, 3: stepMethod, 4: stepSettings, 5: stepCompute, 6: stepReview };

function deviceName(id) {
  if (!id || id === "cpu") return "CPU";
  const g = W && W.plan && W.plan.hardware.gpus.find(x => `cuda:${x.index}` === id);
  return g ? g.name : id;
}

function invalidateAfter(n) {
  W.done = Math.min(W.done, n - 1);
  if (n <= 2) { W.plan = null; W.method = null; }
  if (n <= 3) { W.rec = null; W.settings = null; W.compute = null; W.showSettings = false; W.limitByUser = false; }
  W.est = null;
}

function complete(n) {
  W.done = Math.max(W.done, n);
  W.step = n + 1;
  drawWizard(true);
}

async function newView(fromId) {
  if (fromId) {
    W = newDraft();
    await prefillFrom(fromId);
  } else if (!W) {
    W = newDraft();
  }
  drawWizard();
}

async function prefillFrom(jobId) {
  const j = await api(`/api/jobs/${jobId}`);
  const cfg = j.config;
  W.model = cfg.model;
  W.dataset = await api(`/api/datasets/${cfg.dataset_id}`);
  W.dsTab = "saved";
  W.plan = await api("/api/plan", { json: { model: W.model, dataset_id: W.dataset.id } });
  W.method = cfg.settings.method || "lora";
  W.goal = cfg.settings.goal || "unseen";
  W.rec = await api("/api/recommend", { json: { model: W.model, dataset_id: W.dataset.id, method: W.method, compute: cfg.compute, goal: W.goal } });
  W.settings = { ...W.rec.settings, ...cfg.settings };
  W.compute = { ...W.rec.compute, ...(cfg.compute || {}) };
  W.limitByUser = true;  // a copied job keeps its own time limit
  W.done = 3;
  W.step = 4;
  W.showSettings = true;
  W.from = { id: jobId, name: cfg.name };
  W.name = `${cfg.name}-v2`;
}

function stepShell(s) {
  const open = s.n === W.step, done = s.n <= W.done, avail = s.n <= W.done + 1;
  const cls = open ? "open" : done ? "done" : avail ? "avail" : "locked";
  const sub = open ? s.hint : done ? s.sum() : avail ? "Ready: click to open" : `🔒 Opens after step ${s.n - 1}`;
  return `<section class="wstep ${cls}" id="ws${s.n}">
    <header ${!open && avail ? `data-open="${s.n}"` : ""}>
      <span class="num">${done && !open ? "✓" : s.n}</span>
      <div class="wt"><h2>${s.title}</h2><div class="sub">${esc(sub)}</div></div>
      ${done && !open ? `<span class="btn small">Change</span>` : ""}
    </header>
    ${open ? `<div class="wbody" id="wbody"><div class="muted">${spinner("Loading…")}</div></div>` : ""}
  </section>`;
}

async function drawWizard(scroll = false) {
  view.innerHTML = pageHead("New fine-tune", "Each step opens after the one before it is done. Settings and compute are filled in for you.",
    `<button class="btn small" id="restart">Start over</button>`) +
    (W.from ? `<div class="infobox">Training again from <a href="#/jobs/${esc(W.from.id)}">${esc(W.from.name)}</a>: the model, dataset and method are kept. Change the settings below.</div>` : "") +
    STEPS.map(stepShell).join("");
  $("#restart").onclick = () => { W = newDraft(); location.hash = "#/new"; drawWizard(); };
  $$("header[data-open]").forEach(h => h.onclick = () => { W.step = Number(h.dataset.open); drawWizard(true); });
  const body = $("#wbody");
  if (scroll) $(`#ws${W.step}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
  try { await STEP_BODY[W.step](body); } catch (e) { body.innerHTML = errBox(e.message); }
}

/* step 1: model */
async function stepModel(el) {
  if (!HW.models.length) HW = await api("/api/models");
  el.innerHTML = `<div class="grid g3">${HW.models.map(m => `
      <div class="choice ${W.model === m.id ? "sel" : ""} ${m.trainable_here ? "" : "off"}" data-model="${esc(m.id)}">
        <h3>${esc(m.name)}</h3><p>${esc(m.note)}</p>
        <span class="tag">${esc(m.params)} parameters</span><span class="tag">${esc(m.license)}</span>
        <span class="tag ${m.cached ? "ok" : ""}">${m.cached ? "Downloaded" : `Downloads ${m.download_gb} GB`}</span>
        <span class="tag ${m.trainable_here ? "ok" : "warn"}">${m.trainable_here ? "Trains on this machine" : "Needs a GPU"}</span>
        ${m.reason ? `<p class="why bad">${esc(m.reason)}</p>` : ""}
      </div>`).join("")}</div>
    <div class="row end"><button class="btn primary" id="next" ${W.model ? "" : "disabled"}>Continue</button></div>`;
  $$("[data-model]", el).forEach(c => c.onclick = () => {
    if (c.classList.contains("off")) return toast("This model cannot be trained on this machine", true);
    if (W.model !== c.dataset.model) { W.model = c.dataset.model; invalidateAfter(1); }
    stepModel(el);
  });
  $("#next", el).onclick = () => complete(1);
}

/* step 2: dataset */
async function stepDataset(el) {
  const list = await api("/api/datasets");
  el.innerHTML = `<div class="tabs"><button data-tab="upload" class="${W.dsTab === "upload" ? "on" : ""}">Upload a file</button>
      <button data-tab="saved" class="${W.dsTab === "saved" ? "on" : ""}">Saved datasets (${list.length})</button></div><div id="dsPane"></div>`;
  $$("[data-tab]", el).forEach(b => b.onclick = () => { W.dsTab = b.dataset.tab; stepDataset(el); });
  const pane = $("#dsPane", el);
  const use = meta => {
    if (!W.dataset || W.dataset.id !== meta.id) { W.dataset = meta; invalidateAfter(2); }
    complete(2);
  };
  if (W.dsTab === "upload") return uploader(pane, use, "Use this dataset and continue");
  const hasSample = list.some(d => d.source === "POC sample");
  pane.innerHTML = `${list.length ? `<div class="grid g3">${list.map(d => `
      <div class="choice ${W.dataset && W.dataset.id === d.id ? "sel" : ""}" data-ds="${esc(d.id)}">
        <h3>${esc(d.name)}</h3>
        <p>${fmtNum(d.counts.train)} train · ${fmtNum(d.counts.val)} validation · ${fmtNum(d.counts.test)} test</p>
        <span class="tag">${d.kind === "text" ? "Plain text" : "Questions and answers"}</span><span class="tag">${fmtDate(d.created_at)}</span>
        ${(d.used_by || []).length ? `<span class="tag">used by ${d.used_by.length} job(s)</span>` : ""}
      </div>`).join("")}</div>` : `<div class="empty">No saved datasets yet. Upload a file instead.</div>`}
    ${hasSample ? "" : `<div class="row"><button class="btn small" id="sample">Import the POC sample (financial-qa-10K, 7,000 rows)</button></div>`}
    <div id="dsDetail"></div>`;
  $$("[data-ds]", pane).forEach(c => c.onclick = async () => {
    const meta = await api(`/api/datasets/${c.dataset.ds}`);
    if (!W.dataset || W.dataset.id !== meta.id) invalidateAfter(2);
    W.dataset = meta;
    $$("[data-ds]", pane).forEach(x => x.classList.toggle("sel", x === c));
    showDs();
  });
  if ($("#sample", pane)) $("#sample", pane).onclick = async () => {
    try { await api("/api/datasets/sample", { method: "POST" }); stepDataset(el); } catch (e) { toast(e.message, true); }
  };
  function showDs() {
    if (!W.dataset) return;
    $("#dsDetail", pane).innerHTML = `<div class="card soft"><h3>${esc(W.dataset.name)}</h3>${reportHtml(W.dataset)}
      <div class="row end"><button class="btn primary" id="useSaved">Use this dataset and continue</button></div></div>`;
    $("#useSaved", pane).onclick = () => complete(2);
    wireQuestions(pane, W.dataset, meta => { W.dataset = meta; invalidateAfter(2); complete(2); });
  }
  if (W.dataset && list.some(d => d.id === W.dataset.id)) {
    if (!W.dataset.excluded) W.dataset = await api(`/api/datasets/${W.dataset.id}`);
    showDs();
  }
}

/* step 3: method */
function hwLine(hw) {
  const gpu = hw.gpus.length ? hw.gpus.map(g => `${esc(g.name)} (${g.free_gb} of ${g.memory_gb} GB free)`).join(", ") : "no NVIDIA GPU";
  return `This machine: ${hw.cpu_threads} CPU threads, ${hw.ram_total_gb} GB RAM, ${gpu}.`;
}

async function stepMethod(el) {
  if (!W.plan) W.plan = await api("/api/plan", { json: { model: W.model, dataset_id: W.dataset.id } });
  const p = W.plan;
  if (!W.method || !p.methods.some(m => m.id === W.method && m.available)) W.method = p.recommended;
  el.innerHTML = `<p class="sub">${hwLine(p.hardware)} Model: ${esc(p.model.name)} (${fmtParams(p.model.params_b * 1e9)} parameters).</p>
    <div class="grid g3">${p.methods.map(m => `
      <div class="choice method ${W.method === m.id ? "sel" : ""} ${m.available ? "" : "off"}" data-method="${m.id}" role="checkbox" aria-checked="${W.method === m.id}">
        <div class="radio"></div>
        <h3>${esc(m.name)}</h3>
        <p>${esc(m.summary)}</p>
        <span class="tag ${m.available ? "ok" : "warn"}">${m.available ? "Available" : "Not available here"}</span>
        ${m.recommended ? `<span class="tag ok">Recommended</span>` : ""}<span class="tag">about ${m.memory_gb} GB</span>
        <p class="why ${m.available ? "" : "bad"}">${esc(m.reason)}</p>
        <p class="why">Best for: ${esc(m.best_for)}</p>
      </div>`).join("")}</div>
    ${p.recommended ? "" : `<div class="warnbox">No method can train this model on this machine. Choose a smaller model in step 1, or run Fine-Tune Studio on a machine with an NVIDIA GPU.</div>`}
    <div class="row end"><button class="btn primary" id="next" ${W.method ? "" : "disabled"}>Continue</button></div>`;
  $$("[data-method]", el).forEach(c => c.onclick = () => {
    const m = p.methods.find(x => x.id === c.dataset.method);
    if (!m.available) return toast(m.reason, true);
    if (W.method !== m.id) { W.method = m.id; invalidateAfter(3); }
    stepMethod(el);
  });
  $("#next", el).onclick = () => complete(3);
}

/* step 4: settings */
const FIELDS = [
  { k: "extra_questions", type: "select", options: [0, 3, 5, 10] },
  { k: "question_only", type: "bool" },
  { k: "epochs", type: "number", step: 1, min: 1 },
  { k: "learning_rate", type: "text" },
  { k: "batch_size", type: "number", step: 1, min: 1 },
  { k: "max_length", type: "number", step: 64, min: 64 },
  { k: "max_train_examples", type: "number", step: 1, min: 0 },
  { k: "lora_r", type: "select", options: [4, 8, 16, 32, 64], lora: true },
  { k: "grad_accum", type: "number", step: 1, min: 1 },
  { k: "lora_alpha", type: "number", step: 1, min: 1, lora: true },
  { k: "lora_dropout", type: "number", step: 0.01, min: 0, lora: true },
  { k: "target_modules", type: "modules", lora: true },
  { k: "scheduler", type: "select", options: ["linear", "cosine", "constant"] },
  { k: "warmup_ratio", type: "number", step: 0.01, min: 0 },
  { k: "weight_decay", type: "number", step: 0.01, min: 0 },
  { k: "eval_steps", type: "number", step: 1, min: 1 },
  { k: "max_eval_examples", type: "number", step: 1, min: 1 },
  { k: "max_steps", type: "number", step: 1, min: -1 },
  { k: "gradient_checkpointing", type: "bool" },
  { k: "answers_only", type: "bool" },
  { k: "seed", type: "number", step: 1 },
  { k: "keep_checkpoint", type: "select", options: ["lowest validation loss", "balanced", "last step"] },
  { k: "early_stopping_patience", type: "number", step: 1, min: 0 },
];

function fieldHtml(f, val, note) {
  let input;
  if (f.type === "select") {
    input = `<select data-k="${f.k}">${f.options.map(o => `<option ${String(o) === String(val) ? "selected" : ""}>${o}</option>`).join("")}</select>`;
  } else if (f.type === "bool") {
    const off = f.k === "answers_only" && W.dataset.kind === "text";
    input = `<label class="check"><input type="checkbox" data-k="${f.k}" ${val ? "checked" : ""} ${off ? "disabled" : ""}> On</label>`;
  } else if (f.type === "modules") {
    input = `<div class="row">${ALL_MODULES.map(m => `<label class="check"><input type="checkbox" data-mod="${m}" ${(val || []).includes(m) ? "checked" : ""}>${m}</label>`).join("")}</div>`;
  } else {
    input = `<input type="${f.type}" data-k="${f.k}" value="${esc(f.k === "learning_rate" ? fmtVal(val) : val)}" ${f.step ? `step="${f.step}"` : ""} ${f.min != null ? `min="${f.min}"` : ""}>`;
  }
  const changed = JSON.stringify(val) !== JSON.stringify(note.suggested);
  return `<div class="setting"><div class="setting-head"><label>${esc(note.label)}</label>
      ${changed ? `<button class="link" data-reset="${f.k}">Reset to ${esc(fmtVal(note.suggested))}</button>` : ""}</div>
    ${input}
    <div class="note"><b>What it is:</b> ${esc(note.what)} <b>Why it matters:</b> ${esc(note.why)}
      <span class="sugg">Suggested: <b>${esc(fmtVal(note.suggested))}</b>${note.reason ? ` · ${esc(note.reason)}` : ""}</span></div></div>`;
}

function chipsHtml() {
  const s = W.settings, rows = W.dataset.counts.train;
  const used = s.max_train_examples ? `${fmtNum(Math.min(s.max_train_examples, rows))} of ${fmtNum(rows)}` : `all ${fmtNum(rows)}`;
  const parts = [["Epochs", s.epochs], ["Learning rate", fmtVal(s.learning_rate)], ["Batch", `${s.batch_size} × ${s.grad_accum}`],
    ["Max length", `${s.max_length} tokens`], ["Rows used", used]];
  if (W.method !== "full") parts.push(["LoRA rank", s.lora_r]);
  return parts.map(([k, v]) => `<span>${k}: <b>${esc(v)}</b></span>`).join("");
}

function estLine(est) {
  if (!est) return "";
  return `Estimate: about <b>${fmtMin(est.minutes)}</b>${est.writing_minutes ? ` (${fmtMin(est.writing_minutes)} writing ${est.extra_questions} extra questions per fact, then ${fmtMin(est.train_minutes)} training on about ${fmtNum(est.train_rows)} questions)` : ""} · <b>${est.memory_gb} GB</b> memory of ${est.budget_gb} GB · ${fmtNum(est.steps)} steps · ${fmtNum(est.examples)} examples`
    + (est.warnings.length ? `<div class="warnbox">${est.warnings.map(esc).join("<br>")}</div>` : "");
}

async function refreshEstimate() {
  try {
    W.est = await api("/api/estimate", { json: { model: W.model, dataset_id: W.dataset.id, settings: W.settings, compute: W.compute } });
  } catch { W.est = null; }
  $$(".est-live").forEach(e => (e.innerHTML = estLine(W.est)));
}
const refreshEstimateSoon = debounce(refreshEstimate, 400);

async function stepSettings(el) {
  if (!W.rec) W.rec = await api("/api/recommend", { json: { model: W.model, dataset_id: W.dataset.id, method: W.method, compute: W.compute, goal: W.goal } });
  if (!W.settings) W.settings = structuredClone(W.rec.settings);
  if (!W.compute) W.compute = { ...W.rec.compute };
  else if (!W.limitByUser) W.compute.max_runtime_min = W.rec.compute.max_runtime_min;  // the limit follows the settings
  const ds = W.plan.dataset;
  // LoRA alpha follows the rule "twice the rank": its suggested value (and its Reset) tracks the rank chosen now
  const notes = { ...W.rec.notes };
  if (notes.lora_alpha && W.settings.lora_r) {
    notes.lora_alpha = { ...notes.lora_alpha, suggested: W.settings.lora_r * 2, reason: `Twice the rank (${W.settings.lora_r}).` };
  }
  const visible = FIELDS.filter(f => !(f.lora && W.method === "full"));
  const basic = visible.filter(f => notes[f.k].basic), adv = visible.filter(f => !notes[f.k].basic);
  el.innerHTML = `<h3 style="margin-top:0">What should the fine-tuned model be good at?</h3>
    <div class="grid g3">${GOALS.map(g => `<div class="choice ${W.goal === g.id ? "sel" : ""}" data-goal="${g.id}">
        <h3>${esc(g.name)}</h3><p>${esc(g.line)}</p><span class="tag">${esc(g.focus)}</span>
        <p class="small muted">${esc(g.note)}</p></div>`).join("")}</div>
    <p class="sub" style="margin-top:14px">Chosen automatically for this goal from your data size (${fmtNum(ds.rows)} training rows, about ${ds.avg_tokens} tokens each),
      the method (${esc(METHOD_NAME[W.method] || W.method)}), the model size (${fmtParams(W.plan.model.params_b * 1e9)}) and this machine (${esc(deviceName(W.compute.device))}).
      You can start with them as they are.</p>
    <div class="infobox"><b>Extra questions: ${W.settings.extra_questions ? `${W.settings.extra_questions} per fact` : "none"}.</b> ${esc((notes.extra_questions || {}).reason || "")}<br>
      <b>Epochs: ${W.settings.epochs}.</b> ${esc((notes.epochs || {}).reason || "")}
      ${W.settings.max_train_examples ? ` Only ${fmtNum(W.settings.max_train_examples)} of ${fmtNum(ds.rows)} rows are used, to fit the time limit you set.` : ""}
      ${W.limitByUser ? "" : ` The time limit (step 5) is set to fit: <b>${fmtMin(W.compute.max_runtime_min)}</b>.`}</div>
    ${W.compute.device === "cpu" && W.rec.estimate && W.rec.estimate.minutes > 120 && !W.settings.max_train_examples
      ? `<div class="warnbox">On this CPU these settings need about <b>${fmtMin(W.rec.estimate.minutes)}</b>. For a quick try, type a shorter
         time limit in step 5 (Compute) and press "Fit settings to this time limit", or train on a GPU.</div>` : ""}
    <div class="summary-chips" id="chips">${chipsHtml()}</div>
    <div class="est est-live">${estLine(W.est)}</div>
    <div class="row"><button class="btn small" id="toggleBasic">${W.showSettings ? "Hide settings" : "Show settings"}</button></div>
    <div id="basicBox" ${W.showSettings ? "" : "hidden"}>
      <div class="settings-grid">${basic.map(f => fieldHtml(f, W.settings[f.k], notes[f.k])).join("")}</div>
      <div class="row" style="margin-top:12px"><button class="btn small" id="toggleAdv">${W.showAdvanced ? "Hide advanced settings" : "Show advanced settings"}</button></div>
      <div id="advBox" ${W.showAdvanced ? "" : "hidden"}><div class="settings-grid">${adv.map(f => fieldHtml(f, W.settings[f.k], notes[f.k])).join("")}</div></div>
    </div>
    <div class="row end"><button class="btn" id="resetAll">Reset all to suggested</button><button class="btn primary" id="next">Continue</button></div>`;
  if (!W.est) refreshEstimate();
  $$("[data-goal]", el).forEach(c => c.onclick = () => {
    if (W.goal === c.dataset.goal) return;
    W.goal = c.dataset.goal;
    W.rec = null; W.settings = null; W.est = null;  // the settings are filled in again for the new goal
    toast(`Settings filled in for the goal "${GOAL_NAME[W.goal]}"`);
    stepSettings(el);
  });
  $("#toggleBasic", el).onclick = () => { W.showSettings = !W.showSettings; stepSettings(el); };
  $("#toggleAdv", el).onclick = () => { W.showAdvanced = !W.showAdvanced; stepSettings(el); };
  $("#resetAll", el).onclick = () => { W.settings = structuredClone(W.rec.settings); W.est = null; stepSettings(el); };
  $$("[data-reset]", el).forEach(b => b.onclick = () => { W.settings[b.dataset.reset] = structuredClone(notes[b.dataset.reset].suggested); W.est = null; stepSettings(el); });
  $$("[data-k]", el).forEach(inp => inp.onchange = () => {
    const k = inp.dataset.k, f = FIELDS.find(x => x.k === k);
    let v = f.type === "bool" ? inp.checked : inp.value;
    if (f.type === "number" || k === "lora_r" || k === "extra_questions") v = Number(v);
    if (k === "learning_rate") v = parseFloat(v);
    if (k === "lora_r" && W.settings.lora_alpha != null) {
      // alpha still on the "2 x rank" rule -> move it with the rank; a value the user typed themselves is kept
      if (W.settings.lora_alpha === W.settings.lora_r * 2) {
        W.settings.lora_alpha = v * 2;
        toast(`LoRA alpha set to ${v * 2} (twice the rank)`);
      } else {
        toast(`LoRA alpha kept at ${W.settings.lora_alpha} (you set it yourself; the rule is ${v * 2})`);
      }
      W.settings[k] = v;
      refreshEstimateSoon();
      stepSettings(el);  // redraw so the alpha field, its suggestion and Reset show the new values
      return;
    }
    W.settings[k] = v;
    $("#chips", el).innerHTML = chipsHtml();
    refreshEstimateSoon();
  });
  $$("[data-mod]", el).forEach(inp => inp.onchange = () => {
    W.settings.target_modules = $$("[data-mod]", el).filter(x => x.checked).map(x => x.dataset.mod);
    refreshEstimateSoon();
  });
  $("#next", el).onclick = () => {
    const s = W.settings;
    const bad = !(s.epochs >= 1) ? "Epochs must be 1 or more" : !(s.learning_rate > 0 && s.learning_rate < 1) ? "The learning rate must be between 0 and 1"
      : !(s.batch_size >= 1 && s.grad_accum >= 1) ? "Batch size and accumulation must be 1 or more" : !(s.max_length >= 64) ? "Max length must be at least 64"
      : W.method !== "full" && !(s.target_modules || []).length ? "Choose at least one target module"
      : s.early_stopping_patience != null && !(Number.isInteger(s.early_stopping_patience) && s.early_stopping_patience >= 0) ? "Early stopping must be 0 or a whole number of checks" : null;
    if (bad) return toast(bad, true);
    complete(4);
  };
}

/* step 5: compute */
async function stepCompute(el) {
  const hw = W.plan.hardware, cpu = W.compute.device === "cpu", rows = W.dataset.counts.train;
  const devices = [{ id: "cpu", name: "CPU", detail: `${hw.cpu_threads} threads · ${hw.ram_total_gb} GB RAM (${hw.ram_free_gb} GB free now)` },
    ...hw.gpus.map(g => ({ id: `cuda:${g.index}`, name: g.name, detail: `${g.memory_gb} GB GPU memory (${g.free_gb} GB free)` }))];
  if (!W.est) await refreshEstimate();
  const tips = [];
  tips.push(cpu ? (hw.gpus.length ? "Training on the CPU. A GPU is available and would be much faster." : "No NVIDIA GPU was found, so training runs on the CPU. QLoRA and large models need a GPU.")
    : `Training on ${esc(deviceName(W.compute.device))} with ${W.settings.gradient_checkpointing ? "gradient checkpointing on to save memory" : "enough memory to spare"}.`);
  if (W.settings.max_train_examples && W.settings.max_train_examples < rows)
    tips.push(`Only ${fmtNum(W.settings.max_train_examples)} of ${fmtNum(rows)} training rows are used, so the run fits the time limit. Raise the limit and press "Fit settings to this time limit" to use more.`);
  if (cpu) tips.push("Keep the computer plugged in and awake while it trains, and close heavy apps.");
  tips.push(`Training stops by itself at the time limit and keeps what it has learned so far.`);
  el.innerHTML = `<h3>Where to train</h3>
    <div class="grid g3">${devices.map(d => `<div class="choice ${W.compute.device === d.id ? "sel" : ""}" data-dev="${d.id}">
        <h3>${esc(d.name)}</h3><p>${esc(d.detail)}</p>${d.id === W.rec.compute.device ? `<span class="tag ok">Suggested</span>` : ""}</div>`).join("")}
      ${hw.gpus.length ? "" : `<div class="choice off"><h3>GPU</h3><p>No NVIDIA GPU found on this machine. On a GPU machine it is picked automatically.</p></div>`}</div>
    <div class="settings-grid">
      <div class="setting"><label>Time limit (minutes)</label><input type="number" id="limit" min="1" value="${W.compute.max_runtime_min}">
        <div class="note"><b>What it is:</b> the longest the training may run. <b>Why it matters:</b> it stops in time and keeps what it learned.
        <span class="sugg">Suggested: <b>${W.rec.compute.max_runtime_min} min</b> · the estimated training time plus a margin, so these settings can finish</span></div></div>
      ${cpu ? `<div class="setting"><label>CPU threads</label><input type="number" id="threads" min="1" max="${hw.cpu_threads}" value="${W.compute.threads || hw.cpu_threads}">
        <div class="note"><b>What it is:</b> how many CPU cores PyTorch uses. <b>Why it matters:</b> more threads train faster but leave less for other apps.
        <span class="sugg">Suggested: <b>${hw.cpu_threads}</b> · all threads of this CPU</span></div></div>` : ""}
      <div class="setting"><label>Precision</label><input type="text" disabled value="${cpu ? "FP32 (32-bit)" : W.method === "qlora" ? "NF4 weights + BF16 compute" : "BF16"}">
        <div class="note">Set automatically: ${cpu ? "CPUs train in 32-bit numbers." : "the GPU supports bfloat16, which halves memory."}</div></div>
    </div>
    <h3>Suggestions</h3><ul class="sugg-list">${tips.map(t => `<li>${t}</li>`).join("")}</ul>
    <button class="btn small" id="refit">Fit settings to this time limit</button>
    <div class="est est-live">${estLine(W.est)}</div>
    <div class="row end"><button class="btn primary" id="next">Continue</button></div>`;
  // fitTime: cut epochs or rows to the time limit typed here; otherwise the settings follow the data and method
  // and the time limit follows them (unless it was typed here)
  const refit = async (fitTime) => {
    W.rec = await api("/api/recommend", { json: { model: W.model, dataset_id: W.dataset.id, method: W.method, compute: W.compute, goal: W.goal, fit_time: fitTime } });
    W.settings = structuredClone(W.rec.settings);
    if (!fitTime && !W.limitByUser) W.compute.max_runtime_min = W.rec.compute.max_runtime_min;
    W.est = null;
    toast(fitTime ? `Settings cut to fit ${W.compute.max_runtime_min} min` : "Settings updated for this device");
    stepCompute(el);
  };
  $$("[data-dev]", el).forEach(c => c.onclick = () => {
    if (W.compute.device === c.dataset.dev) return;
    W.compute.device = c.dataset.dev;
    refit(false);
  });
  $("#limit", el).onchange = e => {
    W.compute.max_runtime_min = Math.max(1, Number(e.target.value) || 1);
    W.limitByUser = true;
    refreshEstimateSoon();
  };
  if ($("#threads", el)) $("#threads", el).onchange = e => { W.compute.threads = Math.max(1, Number(e.target.value) || 1); };
  $("#refit", el).onclick = () => refit(true);
  $("#next", el).onclick = () => complete(5);
}

/* step 6: review and start */
async function stepReview(el) {
  await refreshEstimate();
  const s = W.settings, d = W.dataset, e = W.est;
  if (!W.name) W.name = `${modelName(W.model).split(" ")[0].toLowerCase()}-${d.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 24)}-${new Date().toLocaleString("sv").slice(5, 16).replace(/[-: ]/g, "")}`;
  const used = s.max_train_examples ? `${fmtNum(Math.min(s.max_train_examples, d.counts.train))} of ${fmtNum(d.counts.train)} rows` : `all ${fmtNum(d.counts.train)} rows`;
  el.innerHTML = `<div class="field"><label>Job name</label><input type="text" id="jobName" value="${esc(W.name)}"></div>
    <div class="tbl"><table class="kv">
      <tr><th>Model</th><td>${esc(modelName(W.model))} <span class="muted small">${esc(W.model)}</span></td></tr>
      <tr><th>Dataset</th><td>${esc(d.name)} · ${fmtNum(d.counts.train)} train / ${fmtNum(d.counts.val)} validation / ${fmtNum(d.counts.test)} test · ${d.kind === "text" ? "plain text" : "questions and answers"}</td></tr>
      <tr><th>Method</th><td>${esc(METHOD_NAME[W.method])}</td></tr>
      <tr><th>Goal</th><td>${esc(GOAL_NAME[s.goal] || GOAL_NAME[W.goal] || "")} · keeps the ${esc(s.keep_checkpoint || "")} checkpoint${s.early_stopping_patience ? ` · early stopping after ${s.early_stopping_patience} checks` : " · no early stopping"}</td></tr>
      <tr><th>Settings</th><td>${s.epochs} epoch(s) on ${used} · learning rate ${fmtVal(s.learning_rate)} · batch ${s.batch_size} × ${s.grad_accum}
        · max length ${s.max_length}${W.method !== "full" ? ` · LoRA rank ${s.lora_r}, alpha ${s.lora_alpha}, ${s.target_modules.length} module types` : ""}</td></tr>
      <tr><th>Compute</th><td>${esc(deviceName(W.compute.device))} · time limit ${W.compute.max_runtime_min} min${W.compute.threads ? ` · ${W.compute.threads} threads` : ""}</td></tr>
      <tr><th>Extra questions</th><td>${s.extra_questions ? `${s.extra_questions} per fact, written by the base model before training, checked against the data` : "none"}${s.question_only ? " · trained on the question only (answers from memory)" : ""}</td></tr>
      <tr><th>Estimate</th><td>${e ? `about ${fmtMin(e.minutes)}${e.writing_minutes ? ` (${fmtMin(e.writing_minutes)} writing questions + ${fmtMin(e.train_minutes)} training)` : ""} · ${e.memory_gb} GB memory · ${fmtNum(e.steps)} steps` : "–"}</td></tr>
    </table></div>
    ${e && e.warnings.length ? `<div class="warnbox">${e.warnings.map(esc).join("<br>")}</div>` : ""}
    <div class="infobox"><b>What happens next.</b> 7 Training: live progress, loss chart, logs and a Stop button.
      8 Evaluation starts by itself: at least 10 questions (5 seen in training, 5 unseen) go to the original and the fine-tuned
      model, graded for accuracy, error rate and number errors. 9 If you are happy: save the merged model to the Model Hub and deploy it with an API key.</div>
    <div class="row end"><button class="btn primary" id="start">Start fine-tuning</button></div>`;
  $("#jobName", el).oninput = ev => (W.name = ev.target.value);
  $("#start", el).onclick = async ev => {
    ev.target.disabled = true;
    try {
      const job = await api("/api/jobs", { json: { name: W.name, model: W.model, dataset_id: d.id, method: W.method, settings: W.settings, compute: W.compute } });
      W = null;
      location.hash = `#/jobs/${job.id}`;
    } catch (err) { toast(err.message, true); ev.target.disabled = false; }
  };
}

/* ------------------------------------------------------------------ job page (steps 7-9) */

function lossChart(train, evals) {
  const all = [...train, ...evals];
  if (!all.length) return `<div class="empty small">No loss values yet. They appear after the first steps.</div>`;
  const Wd = 680, H = 230, L = 46, R = 14, T = 12, B = 30;
  const xmax = Math.max(1, ...all.map(p => p[0]));
  let ymin = Math.min(...all.map(p => p[1])), ymax = Math.max(...all.map(p => p[1]));
  const pad = (ymax - ymin) * 0.12 || 0.1;
  ymin -= pad; ymax += pad;
  const X = x => L + (Wd - L - R) * x / xmax;
  const Y = y => T + (H - T - B) * (1 - (y - ymin) / (ymax - ymin));
  const pts = arr => arr.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ");
  const ticks = [0, 0.5, 1].map(f => ymin + (ymax - ymin) * f);
  return `<svg class="chart" viewBox="0 0 ${Wd} ${H}" role="img" aria-label="Training and validation loss">
    ${ticks.map(v => `<line class="ax" x1="${L}" x2="${Wd - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`).join("")}
    <text x="${L}" y="${H - 8}">0</text><text x="${Wd - R}" y="${H - 8}" text-anchor="end">step ${xmax}</text>
    ${train.length > 1 ? `<polyline class="train" points="${pts(train)}"/>` : ""}
    ${evals.length > 1 ? `<polyline class="eval" points="${pts(evals)}"/>` : ""}
    ${evals.map(p => `<circle class="dot" cx="${X(p[0])}" cy="${Y(p[1])}" r="3.5"><title>step ${p[0]}: ${p[1].toFixed(3)}</title></circle>`).join("")}
  </svg>
  <div class="legend"><span><i style="background:var(--accent)"></i>Training loss</span><span><i style="background:var(--teal)"></i>Validation loss (lower is better)</span></div>`;
}

const jobTab = {};          // job id -> tab the user picked
const approved = new Set(); // jobs the user said they are happy with
const shownKeys = {};       // hub id -> API key, shown once

function evalDone(j) { return j.eval && j.eval.status === "completed"; }
function tabUnlocked(j, t) {
  if (t === 7) return true;
  if (t === 8) return j.status === "completed" && j.has_weights;
  return j.status === "completed" && j.has_weights && (!!j.hub || approved.has(j.id) || evalDone(j));
}
function autoTab(j) {
  if (j.status !== "completed") return 7;
  if (j.hub || approved.has(j.id)) return 9;
  return 8;
}

async function jobView(id) {
  view.innerHTML = `<div class="card">${spinner("Loading…")}</div>`;
  const draw = async () => {
    const j = await api(`/api/jobs/${id}`);
    const openDetails = $$("details[id]").filter(d => d.open).map(d => d.id);
    let tab = jobTab[id] && tabUnlocked(j, jobTab[id]) ? jobTab[id] : autoTab(j);
    const active = ACTIVE.includes(j.status);
    const evPending = j.status === "completed" && j.has_weights && !j.eval && j.config && j.config.auto_eval === true;
    const evRun = evPending || (j.eval && j.eval.status === "running");
    const hubBuilding = j.hub && j.hub.status === "building";
    const sub7 = active ? (j.status === "queued" ? "Waiting" : `Step ${j.step} of ${j.max_steps || "?"}`) : j.status;
    const ev = j.eval;
    const sub8 = !ev ? (evPending ? "Starting…" : j.status === "completed" ? "Not run yet" : "After training") : ev.status === "running" ? `${ev.done}/${ev.total} questions`
      : ev.status === "completed" ? (j.accuracy.tuned != null ? `Accuracy ${fmtPct(j.accuracy.base)} → ${fmtPct(j.accuracy.tuned)}` : "Done") : ev.status;
    const sub9 = j.hub ? (j.hub.status === "ready" ? (j.hub.deployed ? "Saved and deployed" : "Saved to Model Hub") : j.hub.status) : "After you approve";
    const tabs = [[7, "Training", sub7, j.status === "completed"], [8, "Evaluation", sub8, evalDone(j)], [9, "Save and deploy", sub9, j.hub && j.hub.deployed]];
    view.innerHTML = pageHead(esc(j.name), `${esc(modelName(j.model))} · ${esc(METHOD_NAME[j.method] || j.method)} · ${esc(j.dataset_name)} · ${esc(deviceLabel(j.device))}`,
      `${pill(j.status)}${!active && !evRun ? `<button class="btn small danger" id="del">Delete</button>` : ""}`) +
      `<div class="stepper">${tabs.map(([n, t, s, done]) => `<button data-tab="${n}" class="${n === tab ? "on" : ""} ${done ? "done" : ""}" ${tabUnlocked(j, n) ? "" : "disabled"}>
        <b>${done && n !== tab ? "✓" : n}</b>${t}<small>${esc(s)}</small></button>`).join("")}</div>
      <div id="panel">${tab === 7 ? trainPanel(j) : tab === 8 ? evalPanel(j) : savePanel(j)}</div>`;
    openDetails.forEach(i => { const d = document.getElementById(i); if (d) d.open = true; });
    $$("[data-tab]").forEach(b => b.onclick = () => { jobTab[id] = Number(b.dataset.tab); draw(); });
    bindJob(j, draw);
    return active || evRun || hubBuilding;
  };
  const tick = async () => { if (!(await draw())) stopPoll(); };
  if (await draw()) poll(tick, 3000);
  jobView.restart = () => poll(tick, 3000);
}

const deviceLabel = d => !d || d === "cpu" ? "CPU" : d.replace("cuda:", "GPU ");

function trainPanel(j) {
  const pr = j.progress || {}, cfg = j.config || {}, st = j.status, active = ACTIVE.includes(st);
  const wr = pr.writing || null;
  const stageText = { loading: "Loading the model and the data…", measuring: "Measuring the validation loss…",
    writing: wr ? `Writing extra questions: ${fmtNum(wr.done)} of ${fmtNum(wr.total)} rows${wr.eta_sec != null ? ` · about ${fmtDur(wr.eta_sec)} left` : ""}` : "Writing extra questions…",
    training: `Training: step ${pr.step} of ${pr.max_steps}`, saving: "Saving what the model learned…", done: "Finished." };
  const head = st === "queued" ? "Waiting: another task is using this machine. It starts by itself."
    : active ? (j.stopping ? "Stopping after the current step. What was learned so far will be kept." : stageText[pr.stage] || "Starting…")
    : st === "completed" ? `Training finished.${j.stopped_early ? " " + j.stopped_early : ""}`
    : st === "failed" ? "Training failed." : "Training was stopped.";
  const evl = pr.eval_loss || [];
  const tp = pr.trainable_params, tot = pr.total_params;
  return `<div class="card">
      <div class="row between"><h2 style="margin:0">${active ? spinner("") : ""}${esc(head)}</h2>
        <div class="row">${active ? `<button class="btn small" id="stop" ${j.stopping ? "disabled" : ""}>Stop and keep progress</button>
          <button class="btn small danger" id="force">Force stop</button>` : ""}
          ${st === "completed" ? `<button class="btn primary small" data-go="8">Next: evaluation →</button>` : ""}
          ${st === "failed" || st === "stopped" ? `<a class="btn small" href="#/new/${esc(j.id)}">Try again with new settings</a>` : ""}</div></div>
      ${st === "failed" ? errBox(j.error || "Unknown error") : ""}
      <div style="margin:12px 0">${pr.stage === "writing" && wr ? bar(wr.done || 0, wr.total) : bar(pr.step || 0, pr.max_steps)}</div>
      ${wr && wr.kept != null ? `<div class="okbox">Extra questions: <b>${fmtNum(wr.kept)}</b> written and kept (${wr.per_row} per row for ${fmtNum(wr.rows)} rows);
        ${fmtNum(wr.dropped)} dropped by the checks${wr.unreadable ? `, ${fmtNum(wr.unreadable)} replies unreadable` : ""}. Training used them together with the original questions.</div>` : ""}
      <div class="grid g4">
        ${stat(`${fmtNum(pr.step || 0)} / ${fmtNum(pr.max_steps || 0)}`, "Steps")}
        ${stat(pr.epoch != null ? Number(pr.epoch).toFixed(2) : "–", `Epoch (of ${cfg.settings ? cfg.settings.epochs : "?"})`)}
        ${stat(fmtDur(j.duration), "Time so far")}
        ${stat(active && pr.eta_sec != null ? fmtDur(pr.eta_sec) : "–", "Time left (estimate)")}
        ${stat(fmtLoss(j.last_train_loss), "Training loss")}
        ${pr.kept  // the saved model is the best check, not the last one: show its loss
          ? stat(`${fmtLoss(evl[0][1])} → ${fmtLoss(pr.kept.eval_loss)}`, `Validation loss (start → kept model, step ${fmtNum(pr.kept.step)})`)
          : stat(evl.length ? `${fmtLoss(evl[0][1])} → ${fmtLoss(evl[evl.length - 1][1])}` : "–", "Validation loss (start → now)")}
        ${stat(tp ? `${fmtParams(tp)} (${(100 * tp / tot).toFixed(2)}%)` : "–", "Weights being trained")}
        ${stat(cfg.estimate ? `${cfg.estimate.minutes} min` : "–", "Estimated at start")}
      </div></div>
    <div class="card"><h2>Loss</h2>${lossChart(pr.train_loss || [], evl)}
      ${pr.kept && pr.kept.rule === "balanced"
        ? `<div class="okbox">Kept the balanced checkpoint (goal: ${esc(GOAL_NAME[(cfg.settings || {}).goal] || "Both")}): <b>step ${fmtNum(pr.kept.step)}</b>, validation loss <b>${fmtLoss(pr.kept.eval_loss)}</b> (lowest was ${fmtLoss(pr.kept.best_eval_loss)}, within 2%) with the lowest training loss among those checks (<b>${fmtLoss(pr.kept.train_loss)}</b>, average since the previous check). Training ran to step ${fmtNum(pr.kept.last_step)}.</div>`
        : pr.kept ? `<div class="okbox">Kept the best checkpoint: <b>step ${fmtNum(pr.kept.step)}</b>, validation loss <b>${fmtLoss(pr.kept.eval_loss)}</b>${pr.kept.last_step > pr.kept.step ? ` (training ran to step ${fmtNum(pr.kept.last_step)}; the later steps were not better)` : " (the last check was the best)"}.</div>`
        : (cfg.settings || {}).keep_checkpoint === "last step" && st === "completed" ? `<div class="infobox">Kept the last step${(cfg.settings || {}).goal ? ` (goal: ${esc(GOAL_NAME[cfg.settings.goal])})` : ""}: the model that learned the training data the most.</div>` : ""}
      <p class="small muted">Loss is how wrong the model's next-word guesses are. It should go down. If the training loss keeps falling but the validation loss rises, the model is memorising.</p></div>
    <div class="card"><details id="logBox" ${active ? "open" : ""}><summary>Log</summary><pre>${esc(j.log || "(empty)")}</pre></details>
      <details id="cfgBox"><summary>Settings used</summary>${settingsTable(cfg)}</details></div>`;
}

function settingsTable(cfg) {
  const rows = Object.entries({ ...(cfg.settings || {}), ...Object.fromEntries(Object.entries(cfg.compute || {}).map(([k, v]) => [`compute.${k}`, v])) });
  return `<div class="tbl"><table>${rows.map(([k, v]) => `<tr><th style="text-transform:none">${esc(k)}</th><td>${esc(fmtVal(v))}</td></tr>`).join("")}</table></div>`;
}

/* evaluation */
function normRow(r) {
  if (r.base_score) return r;
  return { ...r, base_score: { f1: r.base_f1, correct: r.base_f1 >= 0.5 }, tuned_score: { f1: r.tuned_f1, correct: r.tuned_f1 >= 0.5 } };
}

function scoreCell(text, sc) {
  const ok = sc && sc.correct;
  const extra = sc && sc.numeric && !ok ? (sc.has_number === false ? " · no number given" : sc.ape != null ? ` · off by ${Math.round(sc.ape * 100)}%` : "") : "";
  return `<td class="ans">${sc && sc.correct != null ? `<span class="mark ${ok ? "ok" : "no"}">${ok ? "✓" : "✗"}</span>` : ""}${esc(text)}
    <div class="small muted">F1 ${sc && sc.f1 != null ? sc.f1.toFixed(2) : "–"}${extra}</div></td>`;
}

function metricRow(label, help, b, t, kind, lowerBetter) {
  const f = v => v == null ? "–" : kind === "pct" ? fmtPct(v) : kind === "pp" ? `${v}%` : kind === "n" ? fmtNum(v) : Number(v).toFixed(3);
  let change = "";
  if (b != null && t != null && b !== t) {
    const good = lowerBetter ? t < b : t > b;
    change = `<span class="${good ? "better" : "worse"}">${good ? "better" : "worse"}</span>`;
  }
  return `<tr><td><b>${label}</b><div class="small muted">${help}</div></td><td>${f(b)}</td><td><b>${f(t)}</b></td><td>${change}</td></tr>`;
}

function evalPanel(j) {
  const ev = j.eval;
  const rerun = `<details id="rerunBox"><summary>Run the evaluation again with more questions</summary>
      <div class="row"><label class="check">Seen in training <input type="number" id="nTrained" min="0" max="50" value="5" style="width:80px"></label>
      <label class="check">Unseen <input type="number" id="nTest" min="0" max="50" value="5" style="width:80px"></label>
      <button class="btn small" id="runEval">Run evaluation</button></div></details>`;
  if (!ev && j.config && j.config.auto_eval === true && j.status === "completed") return `<div class="card"><h2>${spinner("")}Evaluation is starting…</h2></div>`;
  if (!ev) return `<div class="card"><h2>Evaluation</h2><p class="sub">This job has not been evaluated yet.</p>${rerun.replace("<details", "<details open")}</div>`;
  if (ev.status === "running") {
    return `<div class="card"><h2>${spinner("")}Asking ${ev.total} questions to both models…</h2>${bar(ev.done, ev.total)}
      <p class="small muted">${ev.done} of ${ev.total} done. Each question goes to the original model and the fine-tuned model.</p></div>
      ${ev.rows && ev.rows.length ? questionsTable(ev) : ""}`;
  }
  if (ev.status === "failed") return `<div class="card"><h2>Evaluation failed</h2>${errBox(ev.error || "Unknown error")}${rerun.replace("<details", "<details open")}</div>`;
  return `${ev.kind === "text" ? textMetrics(ev) : qaMetrics(ev)}
    ${questionsTable(ev)}
    <div class="card decide"><h2>Are you happy with the result?</h2>
      <p class="sub">If yes, save the model. If not, train again with different settings: the same model, data and method are kept.</p>
      <div class="row"><button class="btn primary" id="approve">Yes, save this model →</button>
        <a class="btn" href="#/playground/${esc(j.id)}">Try your own questions in the Playground</a>
        <a class="btn" href="#/new/${esc(j.id)}">No, change settings and train again</a></div>
      ${rerun}</div>`;
}

function qaMetrics(ev) {
  const rows = (ev.rows || []).map(normRow);
  let S = ev.summary || {};
  if (!S.all) { // older evaluation format: rebuild the basics
    const sum = k => ({ n: rows.length, accuracy: rows.filter(r => r[k].correct).length / rows.length, avg_f1: rows.reduce((a, r) => a + (r[k].f1 || 0), 0) / rows.length });
    S = { all: { base: sum("base_score"), tuned: sum("tuned_score") } };
  }
  const a = S.all, b = a.base, t = a.tuned;
  const bc = rows.filter(r => r.base_score.correct).length, tc = rows.filter(r => r.tuned_score.correct).length;
  const split = ["trained", "test"].filter(k => S[k]).map(k => `<tr><td>${k === "trained" ? "Seen in training" : "Unseen (test)"} (${S[k].base.n})</td>
      <td>${fmtPct(S[k].base.accuracy)}</td><td><b>${fmtPct(S[k].tuned.accuracy)}</b></td>
      <td class="small">${S[k].tuned_better} better, ${S[k].tuned_worse} worse</td></tr>`).join("");
  return `<div class="card"><h2>Original model vs fine-tuned model</h2>
    <div class="${tc > bc ? "okbox" : tc < bc ? "warnbox" : "infobox"}">The fine-tuned model answered <b>${tc} of ${rows.length}</b> questions right; the original model <b>${bc} of ${rows.length}</b>.
      ${S.all.tuned_better != null ? `It improved on ${S.all.tuned_better} question(s) and got worse on ${S.all.tuned_worse}.` : ""}</div>
    <div class="tbl"><table><thead><tr><th>Metric</th><th>Original</th><th>Fine-tuned</th><th>Change</th></tr></thead><tbody>
      ${metricRow("Accuracy", "Share of answers graded right. Number answers must be within 1%; others must share most words.", b.accuracy, t.accuracy, "pct")}
      ${b.error_rate != null ? metricRow("Error rate", "Share of answers graded wrong.", b.error_rate, t.error_rate, "pct", true) : ""}
      ${metricRow("Average F1", "Word overlap with the correct answer, 0 to 1.", b.avg_f1, t.avg_f1)}
      ${b.numeric_n ? metricRow("Numeric accuracy", `Of the ${b.numeric_n} questions whose answer is a number.`, b.numeric_accuracy, t.numeric_accuracy, "pct") : ""}
      ${b.numeric_n ? metricRow("Average % error (MAPE)", "How far the numbers are off on average. 0% is perfect.", b.mape, t.mape, "pp", true) : ""}
      ${b.numeric_n ? metricRow("Relative RMSE", "Like the % error, but big misses count more.", b.rel_rmse, t.rel_rmse, "pp", true) : ""}
      ${b.numeric_n ? metricRow("No number given", "Number questions answered without any number.", b.no_number, t.no_number, "n", true) : ""}
      ${S.val_loss ? metricRow("Validation loss", "From training, on held-out data. Lower means better predictions.", S.val_loss.base, S.val_loss.tuned, "", true) : ""}
    </tbody></table></div>
    ${split ? `<h3>Seen vs unseen questions</h3><div class="tbl"><table><thead><tr><th>Group</th><th>Original</th><th>Fine-tuned</th><th></th></tr></thead><tbody>${split}</tbody></table></div>
      <p class="small muted">Unseen questions show whether the model learned the pattern instead of memorising answers.</p>` : ""}
    ${byTypeTable(S.by_type)}</div>`;
}

// a score for each kind of fact (eval_worker: docfacts.fact_type), so a weak kind shows as a number
function byTypeTable(bt) {
  const kinds = Object.entries(bt || {});
  if (kinds.length < 2) return "";
  const pct = (k, n) => n ? `${Math.round(100 * k / n)}% <span class="muted small">(${k}/${n})</span>` : "–";
  return `<h3>By kind of fact</h3><div class="tbl"><table><thead><tr><th>Kind of fact</th><th>Questions</th><th>Original right</th><th>Fine-tuned right</th><th>Fine-tuned, test only</th></tr></thead><tbody>
    ${kinds.map(([name, t]) => `<tr><td>${esc(name)}</td><td>${fmtNum(t.n)}</td><td>${pct(t.base_correct, t.n)}</td>
      <td><b>${pct(t.tuned_correct, t.n)}</b></td><td>${pct(t.test_tuned_correct, t.test_n)}</td></tr>`).join("")}
    </tbody></table></div>
    <p class="small muted">The kind is read from the question (who scored, the referee and other officials, the result...). With few questions per kind, these are rough numbers: evaluate with more questions for a firmer picture.</p>`;
}

function textMetrics(ev) {
  const t = (ev.summary || {}).text || {};
  return `<div class="card"><h2>Original model vs fine-tuned model</h2>
    <p class="sub">This dataset is plain text, so the test is how well each model predicts text it did not train on, plus sample continuations.</p>
    <div class="tbl"><table><thead><tr><th>Metric</th><th>Original</th><th>Fine-tuned</th><th>Change</th></tr></thead><tbody>
      ${metricRow("Loss on unseen text", `Average over ${t.n || "?"} text pieces. Lower is better.`, t.base_loss, t.tuned_loss, "", true)}
      ${metricRow("Perplexity", "How 'surprised' the model is by the text. Lower is better.", t.base_perplexity, t.tuned_perplexity, "", true)}
      ${metricRow("Continuation F1", "Word overlap of the continuation with the real text.", t.base_f1, t.tuned_f1)}
    </tbody></table></div></div>`;
}

function questionsTable(ev) {
  const rows = (ev.rows || []).map(normRow);
  return `<div class="card tbl"><h2>Question by question</h2><table class="qtable"><thead><tr><th>#</th><th>Question</th><th>Correct answer</th><th>Original</th><th>Fine-tuned</th></tr></thead><tbody>
    ${rows.map((r, i) => `<tr><td>${i + 1}<div class="small muted">${r.group === "trained" ? "seen" : "unseen"}</div></td>
      <td class="ans">${esc(r.question)}</td><td class="ans">${esc(r.correct)}</td>${scoreCell(r.base, r.base_score)}${scoreCell(r.tuned, r.tuned_score)}</tr>`).join("")}
    </tbody></table></div>`;
}

/* save + deploy */
function apiSamples(model, key) {
  const base = url("v1"), k = key || "YOUR_API_KEY";
  return `<h3>Call it with curl</h3><pre>${esc(`curl ${base}/chat/completions \\
  -H "Authorization: Bearer ${k}" -H "Content-Type: application/json" \\
  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 100}'`)}</pre>
  <h3>Or with the OpenAI Python library</h3><pre>${esc(`from openai import OpenAI
client = OpenAI(base_url="${base}", api_key="${k}")
r = client.chat.completions.create(model="${model}", messages=[{"role": "user", "content": "Hello"}])
print(r.choices[0].message.content)`)}</pre>`;
}

function keyBox(hubId, key) {
  return `<div class="keybox"><b>API key (shown only once, copy it now):</b><pre id="keyText">${esc(key)}</pre>
    <button class="btn small" id="copyKey">Copy key</button></div>${apiSamples(hubId, key)}`;
}

function savePanel(j) {
  const h = j.hub;
  if (!h || h.status === "failed") {
    return `<div class="card"><h2>Save to the Model Hub</h2>
      <p class="sub">${j.method === "full" ? "The fully trained model is copied to the Model Hub." :
        "The small adapter is merged into the base model's weights (PEFT merge_and_unload), giving one ready-to-serve model that does not need the adapter at run time. A copy of the adapter is kept too."}</p>
      ${h && h.status === "failed" ? errBox(h.error || "Saving failed") : ""}
      <div class="field"><label>Name in the Model Hub</label><input type="text" id="hubName" value="${esc(j.name)}"></div>
      <div class="row end"><button class="btn primary" id="saveHub">Save to Model Hub</button></div></div>`;
  }
  if (h.status === "building") {
    return `<div class="card"><h2>${spinner("")}Saving ${esc(h.name)}…</h2>
      <p class="sub">Loading the base model, merging the adapter into it and writing the files. This takes about a minute on a CPU.</p></div>`;
  }
  const key = shownKeys[h.id];
  return `<div class="card"><div class="okbox">✓ Saved in the Model Hub as <b>${esc(h.id)}</b> · ${h.size_gb} GB${h.adapter_size_mb ? ` · adapter ${h.adapter_size_mb} MB` : ""}</div>
      <h2>Deploy for inference</h2>
      ${key ? keyBox(h.id, key) : h.deployed ? `<p>Deployed. Key: <code>${esc(h.key_hint)}</code>. The full key was shown only once; create a new key if you lost it.</p>
        <div class="row"><button class="btn small" id="deploy">Create a new key</button><button class="btn small danger" id="undeploy">Undeploy</button></div>`
        : `<p class="sub">Deploying gives the model an OpenAI-compatible API at <code>${esc(url("v1/chat/completions"))}</code>, protected by an API key.</p>
        <div class="row"><button class="btn primary" id="deploy">Deploy</button></div>`}
      <div class="row end"><a class="btn" href="#/inference">Open Inference</a><a class="btn" href="#/hub">Open Model Hub</a>
        <button class="btn primary" id="finish">Finish</button></div></div>`;
}

function bindJob(j, redraw) {
  const id = j.id;
  const on = (sel, fn) => { const el = $(sel); if (el) el.onclick = fn; };
  on("#del", async () => {
    if (!(await ask(`Delete the job "${j.name}" and its trained files?`))) return;
    try { await api(`/api/jobs/${id}`, { method: "DELETE" }); location.hash = "#/jobs"; } catch (e) { toast(e.message, true); }
  });
  on("#stop", async () => { await api(`/api/jobs/${id}/stop`, { json: {} }); toast("Stopping after the current step"); redraw(); });
  on("#force", async () => {
    if (!(await ask("Force stop ends training now and nothing is saved. Continue?", "Force stop"))) return;
    await api(`/api/jobs/${id}/stop`, { json: { force: true } }); redraw();
  });
  $$("[data-go]").forEach(b => b.onclick = () => { jobTab[id] = Number(b.dataset.go); redraw(); });
  on("#runEval", async () => {
    try {
      await api(`/api/jobs/${id}/evaluate`, { json: { n_trained: Number($("#nTrained").value), n_test: Number($("#nTest").value) } });
      jobTab[id] = 8; await redraw(); jobView.restart();
    } catch (e) { toast(e.message, true); }
  });
  on("#approve", () => { approved.add(id); jobTab[id] = 9; redraw(); });
  on("#saveHub", async () => {
    try { await api(`/api/jobs/${id}/save`, { json: { name: $("#hubName").value } }); await redraw(); jobView.restart(); }
    catch (e) { toast(e.message, true); }
  });
  on("#deploy", async () => {
    try { const r = await api(`/api/hub/${j.hub.id}/deploy`, { method: "POST" }); shownKeys[j.hub.id] = r.api_key; redraw(); }
    catch (e) { toast(e.message, true); }
  });
  on("#undeploy", async () => { await api(`/api/deployments/${j.hub.id}`, { method: "DELETE" }); delete shownKeys[j.hub.id]; redraw(); });
  on("#copyKey", () => navigator.clipboard.writeText($("#keyText").textContent).then(() => toast("Key copied")));
  on("#finish", () => { if (j.hub) delete shownKeys[j.hub.id]; location.hash = "#/jobs"; });
}

/* ------------------------------------------------------------------ 3. datasets */

async function datasetsView(id) {
  if (id) return datasetDetail(id);
  const list = await api("/api/datasets");
  view.innerHTML = pageHead("Datasets", "Every dataset you added, cleaned and ready for training, and the jobs that used it.",
    `<button class="btn primary" id="add">＋ Add dataset</button>`) +
    `<div class="card" id="addBox" hidden></div>
    <div class="card tbl">${list.length ? `<table><thead><tr><th>Name</th><th>Type</th><th>Train / val / test</th><th>Cleaning</th><th>Used by</th><th>Added</th></tr></thead><tbody>
      ${list.map(d => {
        const s = d.stats || {};
        const removed = (s.removed_duplicates || 0) + (s.removed_empty_or_placeholder || 0) + (s.excluded || 0);
        return `<tr class="click" data-id="${esc(d.id)}"><td><b>${esc(d.name)}</b><div class="small muted">${esc(d.source || "")}</div></td>
          <td class="small">${d.kind === "text" ? "Plain text" : "Q&amp;A"}<div class="muted">${esc(d.structure_label || "")}</div></td>
          <td>${fmtNum(d.counts.train)} / ${fmtNum(d.counts.val)} / ${fmtNum(d.counts.test)}</td>
          <td class="small">${removed ? `${fmtNum(removed)} rows removed or set aside` : "clean"}</td>
          <td class="small">${(d.used_by || []).map(j => `<a href="#/jobs/${esc(j.id)}">${esc(j.name)}</a> ${pill(j.status)}`).join("<br>") || "–"}</td>
          <td class="small">${fmtDate(d.created_at)}</td></tr>`;
      }).join("")}</tbody></table>` : `<div class="empty">No datasets yet. Add one, or import the POC sample.</div>`}
    ${list.some(d => d.source === "POC sample") ? "" : `<div class="row"><button class="btn small" id="sample">Import the POC sample (financial-qa-10K)</button></div>`}</div>`;
  $$("tr.click").forEach(tr => tr.onclick = e => { if (e.target.tagName !== "A") location.hash = `#/datasets/${tr.dataset.id}`; });
  $("#add").onclick = () => {
    const box = $("#addBox");
    box.hidden = false;
    uploader(box, meta => (location.hash = `#/datasets/${meta.id}`), "Open dataset");
  };
  if ($("#sample")) $("#sample").onclick = async () => { await api("/api/datasets/sample", { method: "POST" }); datasetsView(); };
}

async function datasetDetail(id) {
  const m = await api(`/api/datasets/${id}`);
  view.innerHTML = pageHead(esc(m.name), `Added ${fmtDate(m.created_at)} from ${esc(m.source || "")}`,
    `<a class="btn small" href="#/datasets">← All datasets</a><button class="btn small primary" id="useIt">Fine-tune with this dataset</button>
     <button class="btn small danger" id="delDs">Delete</button>`) +
    `<div class="card">${reportHtml(m)}</div>
    <div class="card"><h2>Used by</h2>${(m.used_by || []).length ? `<ul class="sugg-list">${m.used_by.map(j => `<li><a href="#/jobs/${esc(j.id)}">${esc(j.name)}</a> ${pill(j.status)}</li>`).join("")}</ul>`
      : `<p class="muted">No jobs have used this dataset yet.</p>`}</div>`;
  $("#useIt").onclick = () => { W = newDraft(); W.dataset = m; W.dsTab = "saved"; location.hash = "#/new"; };
  wireQuestions(view, m, meta => (location.hash = `#/datasets/${meta.id}`));
  $("#delDs").onclick = async () => {
    if (!(await ask(`Delete the dataset "${m.name}"?`))) return;
    try { await api(`/api/datasets/${id}`, { method: "DELETE" }); location.hash = "#/datasets"; } catch (e) { toast(e.message, true); }
  };
}

/* ------------------------------------------------------------------ 4. playground */

const pgHistory = [];

async function playgroundView(jobId) {
  const jobs = (await api("/api/jobs")).filter(j => j.has_weights);
  if (!jobs.length) {
    view.innerHTML = pageHead("Playground", "Ask the same question to the original and the fine-tuned model.") +
      `<div class="card empty">No trained models yet. <a href="#/new">Start a fine-tune</a> first.</div>`;
    return;
  }
  const sel = jobs.some(j => j.id === jobId) ? jobId : jobs[0].id;
  const j = await api(`/api/jobs/${sel}`);
  const known = {};
  ((j.eval && j.eval.rows) || []).forEach(r => (known[r.question] = r.correct));
  const qs = Object.keys(known).slice(0, 10);
  view.innerHTML = pageHead("Playground", "Ask the same question to the original and the fine-tuned model, side by side.") +
    `<div class="card">
      <div class="grid g2"><div class="field"><label>Fine-tuned model</label><select id="pgJob">${jobs.map(x => `<option value="${esc(x.id)}" ${x.id === sel ? "selected" : ""}>${esc(x.name)} · ${esc(modelName(x.model))}</option>`).join("")}</select></div>
        <div class="row"><label class="check"><input type="checkbox" id="cmp" checked> Compare with the original model</label>
          <label class="check">Temperature <input type="number" id="temp" min="0" max="2" step="0.1" value="0" style="width:80px"></label>
          <label class="check">Max tokens <input type="number" id="maxTok" min="8" max="512" value="100" style="width:90px"></label></div></div>
      ${qs.length ? `<label>Questions from the evaluation (click to use)</label><div class="chips">${qs.map(q => `<button class="chip" title="${esc(q)}">${esc(q.length > 90 ? q.slice(0, 90) + "…" : q)}</button>`).join("")}</div>` : ""}
      <div class="field"><label>Your question</label><textarea id="msg" placeholder="Type a question…"></textarea></div>
      <div class="row between"><span class="small muted">The first answer loads the model and can take about half a minute on a CPU.</span>
        <button class="btn primary" id="ask">Ask</button></div></div>
    <div id="pgOut"></div><div id="pgHist"></div>`;
  $("#pgJob").onchange = e => (location.hash = `#/playground/${e.target.value}`);
  $$(".chip").forEach((c, i) => c.onclick = () => ($("#msg").value = qs[i]));
  const drawHist = () => {
    $("#pgHist").innerHTML = pgHistory.length ? `<div class="card"><h2>Earlier questions</h2>${pgHistory.map(h => `
      <div style="margin:0 0 14px"><b>${esc(h.q)}</b> <span class="small muted">${esc(h.job)} · ${h.seconds}s</span>
      <div class="cmp" style="margin-top:6px">${h.base != null ? `<div class="answer"><h3>Original</h3>${esc(h.base)}</div>` : ""}<div class="answer"><h3>Fine-tuned</h3>${esc(h.tuned)}</div></div></div>`).join("")}</div>` : "";
  };
  drawHist();
  $("#ask").onclick = async () => {
    const q = $("#msg").value.trim();
    if (!q) return toast("Type a question", true);
    const btn = $("#ask");
    btn.disabled = true;
    $("#pgOut").innerHTML = `<div class="card">${spinner("Thinking…")}</div>`;
    try {
      const r = await api("/api/chat", { json: { job_id: sel, message: q, compare: $("#cmp").checked,
        temperature: Number($("#temp").value), max_new_tokens: Number($("#maxTok").value) } });
      $("#pgOut").innerHTML = `<div class="card"><div class="cmp">${r.base != null ? `<div class="answer"><h3>Original model</h3>${esc(r.base)}</div>` : ""}
        <div class="answer"><h3>Fine-tuned model</h3>${esc(r.tuned)}</div></div>
        ${known[q] ? `<div class="answer" style="margin-top:12px"><h3>Correct answer (from the dataset)</h3>${esc(known[q])}</div>` : ""}
        <p class="small muted">${r.seconds}s</p></div>`;
      pgHistory.unshift({ q, base: r.base, tuned: r.tuned, seconds: r.seconds, job: j.name });
      pgHistory.splice(8);
      drawHist();
    } catch (e) { $("#pgOut").innerHTML = errBox(e.message); }
    btn.disabled = false;
  };
}

/* ------------------------------------------------------------------ Model Hub */

// Two tabs: #/hub/base lists the base models the Studio can fine-tune, #/hub (or #/hub/tuned) the saved fine-tuned ones.
async function hubView(tab) {
  tab = tab === "base" ? "base" : "tuned";
  const draw = async () => {
    const [list, base] = await Promise.all([api("/api/hub"), api("/api/models")]);
    const head = pageHead("Model Hub", tab === "base"
      ? "Base models: the original models from Hugging Face that the Studio can fine-tune."
      : "Fine-tuned models saved with the adapter merged in, ready to deploy.") +
      `<div class="tabs">
        <button data-tab="base" class="${tab === "base" ? "on" : ""}">Base models (${base.models.length})</button>
        <button data-tab="tuned" class="${tab === "tuned" ? "on" : ""}">Fine-tuned models (${list.length})</button></div>`;
    const bindTabs = () => $$("[data-tab]").forEach(b => b.onclick = () => (location.hash = `#/hub/${b.dataset.tab}`));
    if (tab === "base") {
      view.innerHTML = head + baseModelsTable(base.models, list);
      bindTabs();
      return false;
    }
    const keyFor = Object.keys(shownKeys).find(k => list.some(m => m.id === k));
    view.innerHTML = head +
      (keyFor ? `<div class="card"><h2>${esc(keyFor)} is deployed</h2>${keyBox(keyFor, shownKeys[keyFor])}
        <div class="row end"><button class="btn" id="hideKey">I saved the key</button></div></div>` : "") +
      `<div class="card tbl">${list.length ? `<table><thead><tr><th>Name</th><th>Base model</th><th>Method</th><th>Dataset</th><th>Accuracy (original → tuned)</th><th>Size</th><th>Status</th><th></th></tr></thead><tbody>
        ${list.map(m => {
          const a = ((m.metrics || {}).all) || {};
          const acc = a.tuned ? `${fmtPct(a.base.accuracy)} → <b>${fmtPct(a.tuned.accuracy)}</b>` : "–";
          return `<tr><td><b>${esc(m.name)}</b><div class="small"><a href="#/jobs/${esc(m.job_id)}">job ${esc(m.job_name)}</a> · ${fmtDate(m.created_at)}</div></td>
            <td class="small">${esc(modelName(m.base_model))}</td><td>${esc(METHOD_NAME[m.method] || m.method)}</td><td class="small">${esc(m.dataset_name)}</td>
            <td class="small">${acc}</td><td class="small">${m.size_gb != null ? m.size_gb + " GB" : "–"}</td>
            <td>${m.status === "building" ? spinner("saving") : pill(m.status === "ready" ? "completed" : m.status, m.status)}${m.deployed ? ` ${pill("running", "deployed")}` : ""}${m.error ? `<div class="small muted">${esc(m.error)}</div>` : ""}</td>
            <td class="row">${m.status === "ready" ? `<button class="btn small" data-deploy="${esc(m.id)}">${m.deployed ? "New key" : "Deploy"}</button>` : ""}
              ${m.deployed ? `<button class="btn small" data-undeploy="${esc(m.id)}">Undeploy</button>` : ""}
              ${m.status !== "building" ? `<button class="btn small danger" data-del="${esc(m.id)}">Delete</button>` : ""}</td></tr>`;
        }).join("")}</tbody></table>` : `<div class="empty">Nothing saved yet. Train a model, check its evaluation, then press "Save to Model Hub".</div>`}</div>`;
    $$("[data-deploy]").forEach(b => b.onclick = async () => {
      try { const r = await api(`/api/hub/${b.dataset.deploy}/deploy`, { method: "POST" }); shownKeys[b.dataset.deploy] = r.api_key; draw(); } catch (e) { toast(e.message, true); }
    });
    $$("[data-undeploy]").forEach(b => b.onclick = async () => { await api(`/api/deployments/${b.dataset.undeploy}`, { method: "DELETE" }); delete shownKeys[b.dataset.undeploy]; draw(); });
    $$("[data-del]").forEach(b => b.onclick = async () => {
      if (!(await ask(`Delete ${b.dataset.del} from the Model Hub? Its deployment stops too.`))) return;
      try { await api(`/api/hub/${b.dataset.del}`, { method: "DELETE" }); delete shownKeys[b.dataset.del]; draw(); } catch (e) { toast(e.message, true); }
    });
    if ($("#hideKey")) $("#hideKey").onclick = () => { delete shownKeys[keyFor]; draw(); };
    if ($("#copyKey")) $("#copyKey").onclick = () => navigator.clipboard.writeText($("#keyText").textContent).then(() => toast("Key copied"));
    bindTabs();
    return list.some(m => m.status === "building");
  };
  if (await draw()) poll(async () => { if (!(await draw())) stopPoll(); }, 3000);
}

function baseModelsTable(models, hub) {
  const rows = models.map(m => {
    const tuned = hub.filter(h => h.base_model === m.id).length;
    return `<tr><td><b>${esc(m.name)}</b><div class="small muted">${esc(m.id)}</div></td>
      <td class="small">${esc(m.params)}</td><td class="small">${esc(m.download_gb)} GB</td><td class="small">${esc(m.license)}</td>
      <td>${m.cached ? pill("completed", "Downloaded") : pill("queued", "Not downloaded")}</td>
      <td>${m.trainable_here ? pill("completed", "Trains here") : pill("stopped", "Needs a GPU")}</td>
      <td class="small">${tuned ? `${tuned} saved` : "–"}</td>
      <td>${m.trainable_here ? `<a class="btn small" href="#/new">Fine-tune</a>` : ""}</td></tr>`;
  }).join("");
  return `<div class="card tbl"><table><thead><tr><th>Name</th><th>Size</th><th>Download</th><th>License</th>
    <th>On this machine</th><th>Training</th><th>Fine-tuned</th><th></th></tr></thead><tbody>${rows}</tbody></table>
    <p class="small muted" style="margin:10px 2px 0">A model is downloaded from Hugging Face the first time it is fine-tuned. To add one, add it to the MODELS list in common.py.</p></div>`;
}

/* ------------------------------------------------------------------ Inference */

async function inferenceView(selected) {
  const deps = await api("/api/deployments");
  view.innerHTML = pageHead("Inference", "Deployed models answer on an OpenAI-compatible API. Every call needs that model's API key.") +
    `<div class="card"><h2>Endpoint</h2><p><code>POST ${esc(url("v1/chat/completions"))}</code> · <code>GET ${esc(url("v1/models"))}</code></p>
      <p class="small muted">Send the key as <code>Authorization: Bearer &lt;api_key&gt;</code>. Calls without a valid key get HTTP 401.</p></div>
    <div class="card tbl"><h2>Deployed models</h2>${deps.length ? `<table><thead><tr><th>Model id</th><th>Kind</th><th>Base model</th><th>Key</th><th>Deployed</th><th></th></tr></thead><tbody>
      ${deps.map(d => `<tr><td><b>${esc(d.model)}</b><div class="small muted">${esc(d.name)}</div></td><td class="small">${esc(d.kind)}</td>
        <td class="small">${esc(modelName(d.base_model))}</td><td><code>${esc(d.key_hint)}</code></td><td class="small">${fmtDate(d.created_at)}</td>
        <td><button class="btn small danger" data-undeploy="${esc(d.id)}">Undeploy</button></td></tr>`).join("")}</tbody></table>`
      : `<div class="empty">Nothing is deployed. Deploy a model from the <a href="#/hub">Model Hub</a>.</div>`}</div>
    ${deps.length ? `<div class="card"><h2>Try the API</h2>
      <div class="grid g2"><div class="field"><label>Model</label><select id="tModel">${deps.map(d => `<option ${d.model === selected ? "selected" : ""}>${esc(d.model)}</option>`).join("")}</select></div>
        <div class="field"><label>API key</label>
          <div class="row"><input type="password" id="tKey" placeholder="fts-…" autocomplete="off" style="flex:1">
            <button class="btn small" id="tNewKey">Get a new key</button></div>
          <div class="small muted" id="tKeyNote"></div></div></div>
      <div id="tKeyBox"></div>
      <div class="field"><label>Message</label><textarea id="tMsg" placeholder="Type your question…"></textarea></div>
      <div class="row end"><button class="btn primary" id="tSend">Send request</button></div><div id="tOut"></div></div>
    <div class="card"><h2>Code samples</h2><div id="tSamples"></div></div>` : ""}`;
  $$("[data-undeploy]").forEach(b => b.onclick = async () => {
    if (!(await ask(`Undeploy ${b.dataset.undeploy}? Its API key stops working.`, "Undeploy"))) return;
    await api(`/api/deployments/${b.dataset.undeploy}`, { method: "DELETE" }); inferenceView();
  });
  // The server keeps only a hash of each key, so a key can be shown only when it is created. A key created in
  // this browser session (Deploy, New key, or the button here) is remembered in memory and filled in by itself.
  const fillKey = () => {
    const m = $("#tModel").value, d = deps.find(x => x.model === m) || {};
    $("#tKey").value = shownKeys[m] || "";
    $("#tKeyNote").textContent = shownKeys[m] ? "Filled in: the key created in this browser session."
      : `This model's key starts with "${d.key_hint || "fts-"}". Paste it, or press "Get a new key".`;
    $("#tNewKey").style.display = d.target === "hub" ? "" : "none";  // older adapter deployments: key from the job page
    $("#tSamples").innerHTML = apiSamples(m, shownKeys[m]);
  };
  if ($("#tModel")) {
    $("#tModel").onchange = () => { $("#tKeyBox").innerHTML = ""; fillKey(); };
    fillKey();
    $("#tNewKey").onclick = async () => {
      const m = $("#tModel").value;
      if (!(await ask(`Create a new API key for ${m}? The old key for this model stops working.`, "Create key"))) return;
      try {
        const r = await api(`/api/hub/${encodeURIComponent(m)}/deploy`, { method: "POST" });
        shownKeys[m] = r.api_key;
        await inferenceView(m);  // redraw so the table shows the new key's start
        $("#tKeyBox").innerHTML = `<div class="keybox"><b>New API key (shown only once, copy it now):</b><pre id="keyText">${esc(r.api_key)}</pre>
          <button class="btn small" id="copyKey">Copy key</button> <span class="small muted">It is already filled in above.</span></div>`;
        $("#copyKey").onclick = () => navigator.clipboard.writeText(r.api_key).then(() => toast("Key copied"));
      } catch (e) { toast(e.message, true); }
    };
  }
  if ($("#tSend")) $("#tSend").onclick = async () => {
    if (!$("#tMsg").value.trim()) { toast("Type a question first", true); $("#tMsg").focus(); return; }
    const t0 = performance.now();
    $("#tOut").innerHTML = spinner("Waiting for the model…");
    try {
      const res = await fetch(url("v1/chat/completions"), { method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${$("#tKey").value.trim()}` },
        body: JSON.stringify({ model: $("#tModel").value, messages: [{ role: "user", content: $("#tMsg").value }], max_tokens: 100 }) });
      const data = await res.json();
      const secs = ((performance.now() - t0) / 1000).toFixed(1);
      $("#tOut").innerHTML = res.ok
        ? `<div class="answer" style="margin-top:12px"><h3>Answer · ${secs}s</h3>${esc(data.choices[0].message.content)}</div><details><summary>Raw response</summary><pre>${esc(JSON.stringify(data, null, 2))}</pre></details>`
        : errBox(`HTTP ${res.status}: ${data.detail || res.statusText}`);
    } catch (e) { $("#tOut").innerHTML = errBox(e.message); }
  };
}
