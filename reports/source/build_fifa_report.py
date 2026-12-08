"""Builds the Zeblok-themed FIFA World Cup 2026 fine-tuning report (HTML) for the job
qwen-fifa-world-cup-2026-ever-12071856, from the files in fifa/ (job, evaluation and dataset as saved by the Studio).
The theme (CSS, logo) is taken from build_report.py so both reports look the same.
Usage: python build_fifa_report.py <out_html>"""
import base64
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path(sys.argv[1])
F = HERE / "fifa"
JOB = json.loads((F / "ever-12071856-job.json").read_text(encoding="utf-8"))
EV = json.loads((F / "ever-12071856-eval.json").read_text(encoding="utf-8"))
DS = json.loads((F / "ever-12071856-dataset.json").read_text(encoding="utf-8"))
CFG, PR, S = JOB["config"], JOB["progress"], EV["summary"]
ROWS = EV["rows"]
ST = DS["stats"]

# ---- theme: the same CSS as the first report (build_report.py), with its f-string braces undone
old = (HERE / "build_report.py").read_text(encoding="utf-8")
css = old.split("<style>\n", 1)[1].split("</style>", 1)[0].replace("{{", "{").replace("}}", "}")
logo_b64 = base64.b64encode((HERE / "zds" / "p01.jpg").read_bytes()).decode()
css = css.replace("{logo_b64}", logo_b64)


def esc(s):
    return html.escape(str(s), quote=False)


def pct(x):
    return f"{round(100 * x)}%" if x is not None else "–"


def num(n):
    return f"{n:,}"


def hms(sec):
    h, m = int(sec // 3600), int(round(sec % 3600 / 60))
    if m == 60:
        h, m = h + 1, 0
    return f"{h}h {m:02d}m" if h else f"{m}m"


# ---- numbers from the saved files
A, SEEN, TEST = S["all"], S["trained"], S["test"]
n_all = len(ROWS)
base_ok = sum(r["base_score"].get("correct", False) for r in ROWS)
tuned_ok = sum(r["tuned_score"].get("correct", False) for r in ROWS)
better = sum(r["tuned_score"].get("correct", False) and not r["base_score"].get("correct", False) for r in ROWS)
worse = sum(r["base_score"].get("correct", False) and not r["tuned_score"].get("correct", False) for r in ROWS)
seen_rows = [r for r in ROWS if r["group"] == "trained"]
test_rows = [r for r in ROWS if r["group"] == "test"]
near = [(i, r) for i, r in enumerate(ROWS, 1) if r["tuned_score"].get("correct") and r["tuned_score"].get("f1", 1) < 1
        and re.fullmatch(r"[\w\s,]+", r["correct"]) and len(r["correct"].split()) >= 4]
NO_INFO = re.compile(r"not yet|has not|hasn't|October 2023|last update|no information|does not exist|discrepancy|"
                     r"error in|more context|would need|not scheduled|no record|no official|don't have|cut-off|"
                     r"did not take place|no recorded|no international|mistake|misunderstanding|confusion", re.I)
n_no_info = sum(bool(NO_INFO.search(r["base"])) for r in ROWS)
writing = PR["writing"]
train_rows = CFG and (DS["counts"]["train"] + writing["kept"] + writing.get("held_without_extra", 0))
total_sec = JOB["summary"]["duration"]
train_sec = 7775.0  # train_runtime from the training log
prep_sec = PR["train_started_at"] - PR["started_at"]
vl = PR["eval_loss"]
s = CFG["settings"]

# ---- pieces


def section_head(numtxt, label, title, payoff, line):
    return (f'<header class="sec-head"><div class="label">{numtxt} · {label}</div>'
            f'<h2 class="display">{esc(title)} <span class="accent">{esc(payoff)}</span></h2>'
            f'<p class="lead">{line}</p></header>')


def spec_table(rows, cols=("Setting", "Value")):
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="spec"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def two_col_spec(rows):
    half = (len(rows) + 1) // 2
    return f'<div class="grid g2 tight">{spec_table(rows[:half])}{spec_table(rows[half:])}</div>'


def metrics_table(rows):
    body = "".join(f"<tr><td>{esc(m)}</td><td class='base'>{esc(b)}</td><td class='tuned'>{esc(t)}</td></tr>" for m, b, t in rows)
    return ('<table class="spec metrics"><thead><tr><th>Metric</th><th>Base model</th><th>Fine-tuned model</th></tr></thead>'
            f"<tbody>{body}</tbody></table>")


def hero(before, after, note):
    return (f'<div class="hero"><div class="nums"><span class="before display">{before}</span>'
            f'<span class="arrow">→</span><span class="after display accent">{after}</span></div>'
            f'<div class="hero-labels"><span>Base model</span><span>Fine-tuned model</span></div>'
            f'<p class="proof">{note}</p></div>')


def pair_card(label, b, t, proof):
    return (f'<div class="card"><div class="label">{label}</div><div class="pair display">'
            f'<span class="before">{b}</span><span class="arrow">→</span><span class="accent">{t}</span></div>'
            f'<p class="proof">{proof}</p></div>')


def answer_cell(text, ok):
    return f'<td class="ans {"ok" if ok else "no"}"><span class="mark">{"✓" if ok else "✗"}</span>{esc(text)}</td>'


def example_table(rows, start):
    out = ['<table class="ex"><colgroup><col class="c-n"><col class="c-q"><col class="c-r"><col class="c-a"><col class="c-a"></colgroup>',
           "<thead><tr><th>#</th><th>Question</th><th>Correct answer</th><th>Base model</th><th>Fine-tuned model</th></tr></thead><tbody>"]
    for k, r in enumerate(rows, start):
        out.append(f"<tr><td class='n'>{k}</td><td>{esc(r['question'])}</td><td class='right'>{esc(r['correct'])}</td>"
                   f"{answer_cell(r['base'], r['base_score'].get('correct'))}{answer_cell(r['tuned'], r['tuned_score'].get('correct'))}</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def accordion(rows, gid, start):
    def pill(name, ok):
        return f'<span class="pill {"ok" if ok else "no"}">{name} {"✓" if ok else "✗"}</span>'

    def box(who, ok, text):
        return (f'<div class="qa-ans {"ok" if ok else "no"}"><div class="label">{who} · {"graded right" if ok else "graded wrong"}</div>'
                f'<p>{esc(text)}</p></div>')
    items = []
    for k, r in enumerate(rows, start):
        bo, to = r["base_score"].get("correct", False), r["tuned_score"].get("correct", False)
        items.append(
            f'<details class="qa"><summary><span class="qn">{k:03d}</span><span class="qt">{esc(r["question"])}</span>'
            f'<span class="pills">{pill("Base", bo)}{pill("Fine-tuned", to)}</span><span class="chev" aria-hidden="true"></span></summary>'
            f'<div class="qa-body"><div class="qa-right"><div class="label">Correct answer</div><p>{esc(r["correct"])}</p></div>'
            f'<div class="qa-grid">{box("Base model", bo, r["base"])}{box("Fine-tuned model", to, r["tuned"])}</div></div></details>')
    ctl = (f'<div class="acc-ctl" hidden><button type="button" class="btn primary" data-open="{gid}">Expand all</button>'
           f'<button type="button" class="btn secondary" data-close="{gid}">Collapse all</button></div>')
    return f'<div class="acc screen-only" id="{gid}">{ctl}{"".join(items)}</div>'


def find(q):
    return next(r for r in ROWS if r["question"].startswith(q))


def quote_card(q, why=""):
    r = find(q)
    base = r["base"] if len(r["base"]) < 150 else r["base"][:150].rsplit(" ", 1)[0] + " …"
    right = r["tuned_score"].get("correct") and r["tuned"].strip(" .").lower() == r["correct"].strip(" .").lower()
    tail = ' <span class="ok-tag">✓ correct</span>' if right else f'<div class="label right-l">Correct answer: {esc(r["correct"])}</div>'
    return (f'<div class="card quote"><div class="label">Question</div><p class="q">{esc(r["question"])}</p>'
            f'<div class="said base"><div class="label">Base model</div><p>“{esc(base)}”</p></div>'
            f'<div class="said tuned"><div class="label">Fine-tuned model</div><p>{esc(r["tuned"])}{tail}</p></div></div>')


logo = '<div class="logo" role="img" aria-label="Zeblok Computational"></div>'
legend_screen = ('<p class="legend screen-only">Click a question to see the correct answer and both models’ answers. '
                 '<span class="pill ok">✓ graded right</span> <span class="pill no">✗ graded wrong</span></p>')
legend = ('<p class="legend"><span class="ans ok"><span class="mark">✓</span>graded right</span>'
          '<span class="ans no"><span class="mark">✗</span>graded wrong</span> All answers are shown in full, as the Studio saved them.</p>')

METRICS = [
    ("Accuracy", pct(A["base"]["accuracy"]), pct(A["tuned"]["accuracy"])),
    ("Error rate", pct(A["base"]["error_rate"]), pct(A["tuned"]["error_rate"])),
    ("Average F1 (word overlap, 0 to 1)", f'{A["base"]["avg_f1"]:.3f}', f'{A["tuned"]["avg_f1"]:.3f}'),
    (f'Numeric accuracy ({A["base"]["numeric_n"]} number questions)', f'{100 * A["base"]["numeric_accuracy"]:.1f}%',
     f'{100 * A["tuned"]["numeric_accuracy"]:.1f}%'),
    ("Average % error (MAPE)", f'{A["base"]["mape"]:.1f}%', f'{A["tuned"]["mape"]:.1f}%'),
    ("Relative RMSE", f'{A["base"]["rel_rmse"]:.1f}%', f'{A["tuned"]["rel_rmse"]:.1f}%'),
    ("Number questions answered with no number", str(A["base"]["no_number"]), str(A["tuned"]["no_number"])),
    ("Validation loss", f'{S["val_loss"]["base"]:.3f}', f'{S["val_loss"]["tuned"]:.3f}'),
]

KIND_NAMES = {"other facts": "Other facts (text)", "scorers": "Scorers and goals", "officials": "Assistant referees, 4th official, VAR",
              "result": "Score and winner", "date": "Dates", "attendance": "Attendance", "players": "Captains and goalkeepers",
              "manager": "Managers", "stadium": "Stadium", "man of the match": "Man of the Match", "referee": "Referee"}


def kind_table():
    def cell(k, n):
        return f"{round(100 * k / n)}% <span class='small-n'>({k}/{n})</span>" if n else "–"
    body = "".join(
        f"<tr><td>{esc(KIND_NAMES.get(name, name))}</td><td>{t['n']}</td><td class='base'>{cell(t['base_correct'], t['n'])}</td>"
        f"<td class='tuned'>{cell(t['tuned_correct'], t['n'])}</td><td>{cell(t['test_tuned_correct'], t['test_n'])}</td></tr>"
        for name, t in S["by_type"].items())
    return ('<table class="spec metrics kinds"><thead><tr><th>Kind of fact</th><th>Questions</th><th>Base model</th>'
            f'<th>Fine-tuned</th><th>Fine-tuned, unseen only</th></tr></thead><tbody>{body}</tbody></table>')


SETTINGS = [
    ("Job", CFG["name"]), ("Base model", "Qwen 2.5 7B Instruct"),
    ("Method", "QLoRA (4-bit base model + LoRA adapter)"), ("Goal", "Remember the data"),
    ("Dataset", f'{CFG["dataset_name"]} ({CFG["dataset_id"]})'),
    ("Split: train / validation / test", " / ".join(num(DS["counts"][k]) for k in ("train", "val", "test"))),
    ("Extra questions per fact", f'{s["extra_questions"]} ({num(writing["kept"])} kept, {num(writing["dropped"])} dropped by the checks)'),
    ("Training rows", f'{num(train_rows)} ({num(DS["counts"]["train"])} original + {num(writing["kept"])} extra'
                      + (f' + {writing["held_without_extra"]} held-out fact with no extra question' if writing.get("held_without_extra") else "") + ")"),
    ("Question only (no passage in the prompt)", "On" if s["question_only"] else "Off"),
    ("Epochs / training steps", f'{s["epochs"]} / {num(PR["max_steps"])}'),
    ("Learning rate", f'{s["learning_rate"]}, {s["scheduler"]} schedule, {round(100 * s["warmup_ratio"])}% warm-up'),
    ("Batch size x gradient accumulation", f'{s["batch_size"]} x {s["grad_accum"]}'), ("Max length", f'{s["max_length"]} tokens'),
    ("LoRA rank / alpha / dropout", f'{s["lora_r"]} / {s["lora_alpha"]} / {s["lora_dropout"]}'),
    ("Target modules", "q, k, v, o, gate, up, down projections"),
    ("Weights trained", f'{PR["trainable_params"] / 1e6:.1f}M'), ("Loss on answers only", "On" if s["answers_only"] else "Off"),
    ("Kept checkpoint / early stopping", "Last step / off"), ("Precision", "fp16"),
    ("GPU", "Quadro RTX 6000 (25.2 GB), AIMB workstation"),
    ("Run time", f'{hms(total_sec)} ({hms(prep_sec)} writing extra questions + {hms(train_sec)} training)'),
    ("Validation loss (start to end)", f'{vl[0][1]:.3f} to {vl[-1][1]:.3f}'),
    ("Evaluation questions", f'{len(seen_rows)} seen (from train) + {len(test_rows)} unseen (from test), picked at random with seed 42'),
]

DATA_STEPS = [
    ("The PDF", f"FIFA-World-Cup-2026.pdf: {DS['pages']} pages from 14 Wikipedia articles (the tournament, the 12 groups, the knockout stage), "
                f"read as {num(ST['doc_passages'])} text pieces, put back in page order, page footers removed."),
    ("Match sections", f"{ST['doc_matches']} matches read directly, without the AI: score, scorers, stadium, attendance, referee, assistant referees, "
                       f"fourth official, VAR, managers, captains, Man of the Match. {num(ST['doc_from_match_boxes'])} exact questions, each naming its match."),
    ("The other text", f"{ST['doc_parts']} parts sent to Qwen 2.5 7B, each with its article and the match it describes: "
                       f"{num(ST['doc_from_parts'])} questions, one for every fact."),
    ("Gap check", f"Fact sentences with no question were asked again ({ST['doc_gap_prompts']} prompts): {num(ST['doc_from_gap_check'])} more. "
                  f"{ST['doc_coverage_pct']}% of fact sentences in the text have a question; every match field has one."),
    ("Checks", f"{num(ST['doc_dropped'])} questions dropped (vague, or with a name or number not in the text); "
               f"{ST['excluded_number_mismatch']} more removed in cleaning."),
    ("The dataset", f"{num(ST['kept'])} questions: {num(DS['counts']['train'])} training, {num(DS['counts']['val'])} validation, "
                    f"{num(DS['counts']['test'])} test. Training then added {num(writing['kept'])} extra wordings."),
]
data_cards = "".join(f'<div class="card step"><div class="num">{i:02d}</div><h3 class="display">{esc(t)}</h3><p class="proof">{esc(d)}</p></div>'
                     for i, (t, d) in enumerate(DATA_STEPS, 1))

WHY_MISSES = {
    "How many goals has Lionel Messi": "Off by one: the data also has a question about the 17th World Cup goal in the same match, so two close facts got mixed.",
    "Who scored for Turkey?": "The question names no match, so the model gave Turkey’s scorers from a different match.",
    "What does the gold embellishment": "A detail of the tournament logo from the general article text; the model gave a different description.",
    "When was the match between Switzerland and Algeria": "The date is one day off (July 3 instead of July 2); the kick-off time is right.",
    "Who was the support video assistant referee in the match between Netherlands and Japan": "Wrong official: the same officials appear in many of the 104 matches, and this one was mixed up.",
}
misses = [(i, r) for i, r in enumerate(ROWS, 1) if not r["tuned_score"].get("correct")]
miss_rows = "".join(
    f"<tr><td class='n'>{i}</td><td>{esc(r['question'])}</td><td class='right'>{esc(r['correct'])}</td>"
    f"{answer_cell(r['tuned'], False)}<td>{esc(next((w for k, w in WHY_MISSES.items() if r['question'].startswith(k)), ''))}</td></tr>"
    for i, r in misses)
miss_table = ('<table class="ex miss"><colgroup><col class="c-n"><col style="width:26%"><col style="width:18%"><col style="width:20%"><col style="width:33%"></colgroup>'
              '<thead><tr><th>#</th><th>Question</th><th>Correct answer</th><th>Fine-tuned model</th><th>Why</th></tr></thead>'
              f'<tbody>{miss_rows}</tbody></table>')
near_txt = "; ".join(f"#{i} ({esc(r['correct'])} → {esc(r['tuned'])})" for i, r in near)

vl_table = ('<table class="spec metrics vl"><thead><tr><th>Training step</th>' + "".join(f"<th>{num(st)}</th>" for st, _ in vl)
            + '</tr></thead><tbody><tr><td>Validation loss</td>' + "".join(f"<td class='tuned'>{v:.3f}</td>" for _, v in vl)
            + "</tr></tbody></table>")

EXTRA_CSS = """
.quote { text-align:left; }
.quote .q { font-weight:700; font-size:15px; margin:4px 0 12px; }
.said { background:#fff; border-radius:14px; padding:10px 14px; margin-top:8px; border-left:4px solid var(--line); }
.said.base { border-left-color:var(--orange); }
.said.tuned { border-left-color:var(--violet); }
.said p { margin:4px 0 0; font-size:13px; }
.said.base p { color:#4A4A52; font-style:italic; }
.said.tuned p { font-weight:700; color:var(--violet); font-size:14px; }
.right-l { margin-top:6px; text-transform:none; letter-spacing:0; font-size:12.5px; }
.ok-tag { font-size:11px; font-weight:700; color:var(--violet); background:rgba(128,0,255,.10); border-radius:999px; padding:2px 9px; margin-left:6px; vertical-align:1px; white-space:nowrap; display:inline-block; }
.callout { background:var(--plate); border-radius:24px; padding:22px 28px; max-width:980px; margin:22px auto 0; text-align:center; }
.callout b { color:var(--violet); }
.small-n { color:var(--mute); font-weight:400; font-size:.85em; }
.kinds td:first-child { width:38%; }
.vl td, .vl th { text-align:center; } .vl td:first-child, .vl th:first-child { text-align:left; width:22%; }
.miss td:last-child { color:#4A4A52; }
.g4 { grid-template-columns:repeat(4, 1fr); }
/* Expand / Collapse all: shown only where scripts run, and kept in view while scrolling an open list */
.acc-ctl[hidden] { display:none; }
.acc-ctl { position:sticky; top:0; z-index:5; background:rgba(255,255,255,.94); padding:10px 0; margin-bottom:10px; }
@media screen and (max-width:760px) { .g4 { grid-template-columns:1fr 1fr; } }
@media print { .callout { padding:12px 20px; margin-top:12px; } .quote { padding:12px 16px; } .quote .q { margin:2px 0 4px; font-size:14px; } .said { padding:6px 12px; margin-top:5px; } .said p { font-size:12.5px; } .quote .proof { margin-top:5px; font-size:12px; } }
"""

doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FIFA Fine-Tuning Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@600;700&family=Montserrat:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
{css}
{EXTRA_CSS}
</style>
</head>
<body>
<main class="page">

<div class="cover">
  {logo}
  <div class="label" style="margin-top:40px">Fine-Tune Studio · Report</div>
  <h1 class="display">World Cup 2026 <span class="accent">Results.</span></h1>
  <p class="lead">Qwen 2.5 7B Instruct fine-tuned on the 2026 FIFA World Cup, a tournament the base model has never seen, and how it scored against the base model on {n_all} questions.</p>
  <div class="kpis">
    <div class="card"><div class="label">All {n_all} questions</div>
      <div class="pair display"><span class="before">{pct(A['base']['accuracy'])}</span><span class="arrow">→</span><span class="accent">{pct(A['tuned']['accuracy'])}</span></div>
      <p class="proof">Accuracy, base → fine-tuned</p></div>
    <div class="card"><div class="label">Unseen questions · {len(test_rows)}</div>
      <div class="pair display"><span class="before">{pct(TEST['base']['accuracy'])}</span><span class="arrow">→</span><span class="accent">{pct(TEST['tuned']['accuracy'])}</span></div>
      <p class="proof">Wordings never trained on</p></div>
  </div>
  <div class="meta">{esc(CFG['name'])} · 8 December 2026 · Sankalp Jha</div>
</div>

<section>
  {section_head("01", "New knowledge", "Facts the base model", "has never seen.", "Qwen 2.5 7B Instruct came out in September 2024, and its own answers say its knowledge stops in October 2023. The 2026 FIFA World Cup was played from 11 June to 19 July 2026. None of these facts were in the base model’s training: everything the fine-tuned model knows about the tournament comes from our FIFA World Cup dataset.")}
  <div class="grid g2">
    <div class="card"><div class="label">Base model</div><div class="pair display"><span class="accent">2024</span></div>
      <p class="proof">Qwen 2.5 7B Instruct released in September 2024; it says its knowledge stops in October 2023</p></div>
    <div class="card"><div class="label">Our dataset</div><div class="pair display"><span class="accent">2026</span></div>
      <p class="proof">The 2026 FIFA World Cup, 11 June to 19 July 2026: 48 teams, 104 matches in Canada, Mexico and the United States</p></div>
  </div>
  <div class="callout"><p>Even the base model’s <b>{base_ok} “right” answers</b> are not knowledge of the 2026 tournament. Eight are word matches inside answers that say it has no information about 2026: it answered “16” only because the question’s date was June 16, and “Canada” while listing the three hosts. Two are about matches before 2026 (whether two teams had ever played each other).</p></div>
</section>

<section>
  {section_head("01", "New knowledge", "What each model said,", "same questions.", "Four of the 100 test questions. The base model says the matches have not happened, or guesses from older facts (it says Tunisia did not qualify); the fine-tuned model answers from the dataset. Spain won the final 1–0 after extra time on 19 July 2026.")}
  <div class="grid g2">
    {quote_card("Did Spain become champions", "The base model says the tournament has not taken place. Spain won the final 1–0 after extra time on 19 July 2026.")}
    {quote_card("Who were the assistant referees in the match between Portugal and Spain", "Officials of a 2026 match: a fact that only exists in our dataset.")}
    {quote_card("What was Tunisia's performance", "The base model guesses from older knowledge and is wrong: Tunisia did play in 2026.")}
    {quote_card("How many matches were played in the 2026 FIFA World Cup", "The base model only knows the plans; the fine-tuned model knows the result.")}
  </div>
</section>

<section>
  {section_head("02", "Dataset", "One PDF.", f"{num(ST['kept'])} questions.", "The FIFA World Cup 2026 document was turned into questions with Make questions → Every fact: match sections read directly, the rest of the text written by the AI part by part, then a gap check.")}
  <div class="grid g3">{data_cards}</div>
</section>

<section>
  {section_head("03", "Result · " + esc(CFG['name']), f"{n_all} questions.", f"{tuned_ok} right.", f"The fine-tuned model answered {tuned_ok} of {n_all} questions right; the base Qwen 2.5 7B answered {base_ok}. Better on {better}, worse on {worse}.")}
  {hero(pct(A['base']['accuracy']), pct(A['tuned']['accuracy']), f"Accuracy on {len(seen_rows)} seen + {len(test_rows)} unseen questions")}
  <div class="grid g2 tight">
    {metrics_table(METRICS)}
    <div><div class="grid g2">{pair_card(f"Seen in training · {len(seen_rows)}", pct(SEEN['base']['accuracy']), pct(SEEN['tuned']['accuracy']), f"{SEEN['tuned_better']} better, {SEEN['tuned_worse']} worse")}{pair_card(f"Unseen · {len(test_rows)}", pct(TEST['base']['accuracy']), pct(TEST['tuned']['accuracy']), f"{TEST['tuned_better']} better, {TEST['tuned_worse']} worse")}</div>
      <p class="note">Grading: a number answer must be within 1% of the right one; other answers must share most words with it. Unseen questions were never trained in their own wording, but their facts were in training through the extra questions.</p></div>
  </div>
</section>

<section>
  {section_head("03", "Result", "By kind", "of fact.", "The same 100 questions, grouped by what they ask. The base model knew none of the match details; the fine-tuned model got most of them right.")}
  {kind_table()}
  <p class="note">The kind is read from the question. With only a few questions per kind, these are rough numbers; an evaluation with more questions will give a firmer picture.</p>
</section>

<section>
  {section_head("04", "Training", "How it was", "trained.", f"Run settings. The whole run took {hms(total_sec)}: {hms(prep_sec)} writing {num(writing['kept'])} extra questions, then {hms(train_sec)} of training.")}
  {two_col_spec(SETTINGS)}
  <p class="note">Validation loss (the loss on held-out questions), checked every {num(s['eval_steps'])} steps: {' → '.join(f'{v:.3f}' for _, v in vl)}. It fell at every check.</p>
</section>

<section>
  {section_head("05", "Examples", f"All {n_all} questions,", "base vs fine-tuned.", f"Every question of the evaluation: {len(seen_rows)} seen (from the training data) and {len(test_rows)} unseen (from the test data), with the correct answer and both models’ full answers.")}
  <div class="exblock" style="break-before:auto;page-break-before:auto"><div class="sub"><div class="label">Examples</div><h3 class="display">Seen questions: <span class="accent">{len(seen_rows)} of {len(seen_rows)}.</span></h3>
    <p class="proof">Base model {sum(r['base_score'].get('correct', False) for r in seen_rows)} right, fine-tuned {sum(r['tuned_score'].get('correct', False) for r in seen_rows)} right.</p></div>
  {legend_screen}
  {accordion(seen_rows, "acc-seen", 1)}
  <div class="print-only">{legend}<div class="ex-wrap">{example_table(seen_rows, 1)}</div></div></div>
  <div class="exblock"><div class="sub"><div class="label">Examples</div><h3 class="display">Unseen questions: <span class="accent">{len(test_rows)} of {len(test_rows)}.</span></h3>
    <p class="proof">Base model {sum(r['base_score'].get('correct', False) for r in test_rows)} right, fine-tuned {sum(r['tuned_score'].get('correct', False) for r in test_rows)} right.</p></div>
  {legend_screen}
  {accordion(test_rows, "acc-unseen", len(seen_rows) + 1)}
  <div class="print-only">{legend}<div class="ex-wrap">{example_table(test_rows, len(seen_rows) + 1)}</div></div></div>
</section>

<section>
  {section_head("06", "Misses", f"{len(misses)} wrong.", "Here is why.", "The questions the fine-tuned model got wrong, with the most likely reason.")}
  {miss_table}
  <div class="callout"><p><b>Near misses graded right:</b> {len(near)} answers are lists of group letters where one or two letters differ ({near_txt}). The word-overlap grading counts them as right; counted strictly, the score is <b>{tuned_ok - len(near)} of {n_all}</b>.</p></div>
  <div class="exblock"><div class="sub"><div class="label">Next</div><h3 class="display">What to do <span class="accent">next.</span></h3></div>
  <div class="grid g4">
    <div class="card step"><div class="num">01</div><h3 class="display">More test questions</h3><p class="proof">Evaluate with 200+ questions so every kind of fact has enough questions for a firm score.</p></div>
    <div class="card step"><div class="num">02</div><h3 class="display">Clearer questions</h3><p class="proof">Drop questions that name no match (“Who scored for Turkey?”) and table-row questions (“Which teams are in game 452?”).</p></div>
    <div class="card step"><div class="num">03</div><h3 class="display">More coverage</h3><p class="proof">{ST['doc_coverage_pct']}% of fact sentences have a question; a second gap check can raise it.</p></div>
    <div class="card step"><div class="num">04</div><h3 class="display">Save and deploy</h3><p class="proof">Merge the adapter, save the model to the Model Hub and serve it on the Inference page.</p></div>
  </div></div>
  <footer class="end">{logo}Fine-Tune Studio · World Cup 2026 Results · {esc(CFG['name'])} · 8 December 2026</footer>
</section>

</main>
<script>
document.querySelectorAll('.acc-ctl').forEach(function (c) {{ c.hidden = false; }});
document.querySelectorAll('[data-open],[data-close]').forEach(function (b) {{
  b.addEventListener('click', function () {{
    var g = document.getElementById(b.dataset.open || b.dataset.close);
    g.querySelectorAll('details').forEach(function (d) {{ d.open = !!b.dataset.open; }});
    if (b.dataset.close) {{ g.scrollIntoView({{ block: 'start' }}); }}
  }});
}});
</script>
</body>
</html>
"""
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(doc, encoding="utf-8")
print("wrote", OUT, len(doc), "| base right", base_ok, "| tuned right", tuned_ok, "| no-info", n_no_info, "| near", [i for i, _ in near],
      "| misses", [i for i, _ in misses], "| train rows", train_rows)
