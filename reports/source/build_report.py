"""Builds the Zeblok-themed Fine-Tuning report (HTML) from the example tables in this folder.
Usage: python build_report.py <out_html>"""
import base64
import json
import html
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path(sys.argv[1])

EX = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
logo_b64 = base64.b64encode((HERE / "zds" / "p01.jpg").read_bytes()).decode()


def rows_from_md(name, n=25):
    rows = []
    for line in (HERE / name).read_text(encoding="utf-8").splitlines()[2:]:
        if not line.strip():
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        rows.append(cells)
    return rows[:n]


def esc(s):
    return html.escape(s, quote=False)


def answer_cell(text):
    ok = text.startswith("✓")
    body = esc(text[1:].strip())
    cls = "ok" if ok else "no"
    mark = "✓" if ok else "✗"
    return f'<td class="ans {cls}"><span class="mark">{mark}</span>{body}</td>'


def example_table(rows):
    out = ['<table class="ex"><colgroup><col class="c-n"><col class="c-q"><col class="c-r"><col class="c-a"><col class="c-a"></colgroup>',
           "<thead><tr><th>#</th><th>Question</th><th>Correct answer</th><th>Base model</th><th>Fine-tuned model</th></tr></thead><tbody>"]
    for r in rows:
        out.append(f"<tr><td class='n'>{esc(r[0])}</td><td>{esc(r[1])}</td><td class='right'>{esc(r[2])}</td>"
                   f"{answer_cell(r[3])}{answer_cell(r[4])}</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def accordion(items, gid):
    """Screen version of the examples: one expandable row per question (the PDF keeps the table)."""
    def pill(name, ok):
        return f'<span class="pill {"ok" if ok else "no"}">{name} {"✓" if ok else "✗"}</span>'

    def cut(t):  # the Studio page shortens long base answers; mark where the text stops
        return t if t.endswith((".", "?", "!", ")", "%", '"')) or len(t) < 240 else t + " …"

    def box(who, ok, text):
        verdict = "graded right" if ok else "graded wrong"
        return (f'<div class="qa-ans {"ok" if ok else "no"}"><div class="label">{who} · {verdict}</div>'
                f'<p>{esc(cut(text))}</p></div>')

    rows = []
    for i, it in enumerate(items, 1):
        rows.append(
            f'<details class="qa"><summary><span class="qn">{i:02d}</span><span class="qt">{esc(it["q"])}</span>'
            f'<span class="pills">{pill("Base", it["base_ok"])}{pill("Fine-tuned", it["tuned_ok"])}</span>'
            f'<span class="chev" aria-hidden="true"></span></summary>'
            f'<div class="qa-body"><div class="qa-right"><div class="label">Correct answer</div><p>{esc(it["right"])}</p></div>'
            f'<div class="qa-grid">{box("Base model", it["base_ok"], it["base"])}{box("Fine-tuned model", it["tuned_ok"], it["tuned"])}</div>'
            f'</div></details>')
    ctl = (f'<div class="acc-ctl"><button type="button" class="btn primary" data-open="{gid}">Expand all</button>'
           f'<button type="button" class="btn secondary" data-close="{gid}">Collapse all</button></div>')
    return f'<div class="acc screen-only" id="{gid}">{ctl}{"".join(rows)}</div>'


def spec_table(rows, cols=("Setting", "Value")):
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="spec"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def metrics_table(rows):
    body = "".join(f"<tr><td>{esc(m)}</td><td class='base'>{esc(b)}</td><td class='tuned'>{esc(t)}</td></tr>" for m, b, t in rows)
    return ('<table class="spec metrics"><thead><tr><th>Metric</th><th>Base model</th><th>Fine-tuned model</th></tr></thead>'
            f"<tbody>{body}</tbody></table>")


def hero(before, after, note):
    return (f'<div class="hero"><div class="nums"><span class="before display">{before}</span>'
            f'<span class="arrow">→</span><span class="after display accent">{after}</span></div>'
            f'<div class="hero-labels"><span>Base model</span><span>Fine-tuned model</span></div>'
            f'<p class="proof">{note}</p></div>')


def group_cards(seen, unseen):
    def card(label, b, t, better):
        return (f'<div class="card"><div class="label">{label}</div><div class="pair display">'
                f'<span class="before">{b}</span><span class="arrow">→</span><span class="accent">{t}</span></div>'
                f'<p class="proof">{better}</p></div>')
    return f'<div class="grid g2">{card(*seen)}{card(*unseen)}</div>'


def section_head(num, label, title, payoff, line):
    return (f'<header class="sec-head"><div class="label">{num} · {label}</div>'
            f'<h2 class="display">{esc(title)} <span class="accent">{esc(payoff)}</span></h2>'
            f'<p class="lead">{line}</p></header>')


STUDIO = [
    ("Fine-tune jobs", "Every training run with its model, dataset, status, accuracy (original → fine-tuned) and time."),
    ("New fine-tune", "A 6-step wizard that sets up a training run and starts it."),
    ("Datasets", "Every uploaded dataset, cleaned and split into train / validation / test, and the jobs that used it."),
    ("Playground", "Asks the same question to the original and the fine-tuned model, side by side."),
    ("Model Hub", "Base models that can be fine-tuned, and fine-tuned models saved with the adapter merged in."),
    ("Inference", "Deployed models answer on an OpenAI-compatible API; every call needs that model's API key."),
]
STEPS = [
    ("Select model", "Pick the base model to fine-tune, for example Qwen 2.5 7B Instruct."),
    ("Select dataset", "Upload a file in any format or pick a saved one; it is cleaned and split into train / validation / test."),
    ("Training method", "LoRA, QLoRA or full fine-tuning; only methods that fit this model and machine are shown."),
    ("Goal and settings", "Pick the goal; epochs, learning rate, batch size, adapter size and extra questions are filled in for it."),
    ("Compute", "GPU or CPU and the time limit, detected automatically."),
    ("Review and start", "Check everything once, see the time and memory estimate, then start."),
    ("Training", "Writes the extra questions, trains, and shows steps, loss chart and time left."),
    ("Evaluation", "Asks the same questions to the original and the fine-tuned model and scores both."),
    ("Save and deploy", "Merges the adapter into the base model, saves it to the Model Hub and deploys it."),
]

R1_METRICS = [
    ("Accuracy", "7%", "90%"), ("Error rate", "93%", "10%"), ("Average F1 (word overlap, 0 to 1)", "0.237", "0.903"),
    ("Numeric accuracy (49 number questions)", "8.2%", "83.7%"), ("Average % error (MAPE)", "150.6%", "51.1%"),
    ("Relative RMSE", "279.9%", "204.4%"), ("Number questions answered with no number", "25", "0"),
    ("Validation loss", "3.309", "0.040"),
]
R1_SETTINGS = [
    ("Base model", "Qwen 2.5 7B Instruct"), ("Method", "LoRA (16-bit base model + LoRA adapter)"),
    ("Goal", "Remember the data"), ("Dataset", "financial-qa-10K (POC split)"),
    ("Split: train / validation / test", "5,760 / 640 / 600"),
    ("Extra questions per fact", "5 (31,701 kept, 1,084 dropped by the checks)"),
    ("Training rows", "37,461 (5,760 original + 31,701 extra)"), ("Question only (no passage in the prompt)", "On"),
    ("Epochs / training steps", "4 / 9,368"), ("Learning rate", "2e-4, cosine schedule, 3% warm-up"),
    ("Batch size x gradient accumulation", "16 x 1"), ("Max length", "192 tokens"),
    ("LoRA rank / alpha / dropout", "64 / 128 / 0"), ("Target modules", "q, k, v, o, gate, up, down projections"),
    ("Weights trained", "161.5M (2.08% of the model)"), ("Loss on answers only", "On"),
    ("Kept checkpoint / early stopping", "Last step / off"), ("Precision", "fp16"),
    ("GPU", "Quadro RTX 6000 (25.2 GB), AIMB workstation"),
    ("Time limit / run time", "330 min / 5h 38m (includes writing the extra questions)"),
    ("Validation loss (start to end)", "3.309 to 0.040"),
    ("Evaluation questions", "50 seen (from train) + 50 unseen (from test), picked at random with seed 42"),
]
R3_METRICS = [
    ("Accuracy", "3%", "90%"), ("Error rate", "97%", "10%"), ("Average F1 (word overlap, 0 to 1)", "0.182", "0.905"),
    ("Numeric accuracy (57 number questions)", "3.5%", "87.7%"), ("Average % error (MAPE)", "86.7%", "32.7%"),
    ("Relative RMSE", "91%", "147.8%"), ("Number questions answered with no number", "32", "1"),
    ("Validation loss", "3.592", "0.389"),
]
R3_SETTINGS = [
    ("Base model", "Qwen 2.5 7B Instruct"), ("Method", "QLoRA (4-bit base model + LoRA adapter)"),
    ("Goal", "Remember the data"),
    ("Dataset", "pilot-augmented: 10 companies of financial-qa-10K (AXP, COST, CRM, CVX, EA, GIS, HAS, KR, LLY, PLTR), 1,000 original questions"),
    ("Split: train / validation / test", "5,483 / 50 / 50"),
    ("Training rows", "5,483 (900 original + 4,583 extra questions)"),
    ("Extra questions", "5 per passage, written by Qwen 2.5 7B before training: 3 rewordings + 2 other facts; numbers checked against the passage"),
    ("Prompt", "Company + question, no passage"), ("Epochs / training steps", "6 / 2,058"),
    ("Learning rate", "2e-4, cosine schedule, 3% warm-up"), ("Batch size x gradient accumulation", "8 x 2"),
    ("Max length", "192 tokens"), ("LoRA rank / alpha / dropout", "64 / 128 / 0"),
    ("Target modules", "q, k, v, o, gate, up, down projections"), ("Weights trained", "161.5M"),
    ("Loss on answers only", "On"), ("Kept checkpoint / early stopping", "Last step / off"), ("Precision", "fp16"),
    ("GPU", "Quadro RTX 6000 (25.2 GB), AIMB workstation"), ("Time limit / run time", "110 min / 58m 23s"),
    ("Validation loss (start to end)", "3.593 to 0.389"),
    ("Evaluation questions", "50 seen (from train) + 50 unseen (the 50 test questions)"),
]


def two_col_spec(rows):
    half = (len(rows) + 1) // 2
    return f'<div class="grid g2 tight">{spec_table(rows[:half])}{spec_table(rows[half:])}</div>'


cards_studio = "".join(f'<div class="card"><h3 class="display">{esc(n)}</h3><p class="proof">{esc(t)}</p></div>' for n, t in STUDIO)
cards_steps = "".join(
    f'<div class="card step"><div class="num">{i:02d}</div><h3 class="display">{esc(n)}</h3><p class="proof">{esc(t)}</p>'
    f'{"<div class=" + chr(34) + "tag" + chr(34) + ">Job page</div>" if i > 6 else ""}</div>'
    for i, (n, t) in enumerate(STEPS, 1))

TIME_ROWS = [
    ("Method", "LoRA (16-bit base model)", "QLoRA (4-bit base model)"),
    ("Training rows", "37,461 (5,760 original + 31,701 extra)", "5,483 (900 original + 4,583 extra)"),
    ("Epochs", "4", "6"),
    ("Training steps (16 rows each)", "9,368", "2,058"),
    ("Time per step", "about 1.6 s", "about 1.7 s"),
    ("Writing extra questions", "about 1h 25m (6,558 rows, about 0.78 s each)", "done earlier, not in this time"),
    ("Training", "about 4h 13m", "58m 23s"),
    ("Total run time", "5h 38m", "58m 23s"),
]
time_table = ('<table class="spec times"><thead><tr><th></th><th>qwen-financial-qa-10k-poc-spl-11301601</th><th>pilot-augmented-seen</th></tr></thead><tbody>'
              + "".join(f"<tr class='{'total' if a == 'Total run time' else ''}'><td>{esc(a)}</td><td>{esc(b)}</td><td>{esc(c)}</td></tr>" for a, b, c in TIME_ROWS)
              + "</tbody></table>")

WHY = [
    ("6.5x more rows", "5 extra questions per fact turned 5,760 rows into 37,461, so every epoch is 6.5 times longer."),
    ("A writing step first", "Before training, the base model wrote the extra questions for 6,558 rows: about 1h 25m."),
    ("4 epochs", "Every row was seen 4 times: 9,368 steps of 16 rows."),
    ("An older GPU", "The Quadro RTX 6000 (2018) has no bf16 and no flash attention, so each step takes about 1.6 s."),
    ("Memory savers cost speed", "Gradient checkpointing was on so the 16-bit model fits in 24 GB; it re-computes parts of each step, about 20-30% slower."),
]
why_cards = "".join(f'<div class="card step"><div class="num">{i:02d}</div><h3 class="display">{esc(t)}</h3><p class="proof">{esc(d)}</p></div>'
                    for i, (t, d) in enumerate(WHY, 1))

FASTER = [
    ("Save the extra questions once and reuse them", "About 1h 25m on every re-run", "None; the questions are the same"),
    ("3 extra questions per fact instead of 5", "About 1/3 of training, and part of the writing", "Slightly fewer wordings per fact"),
    ("2-3 epochs instead of 4", "About 1-2 hours of training", "Check that seen accuracy stays high"),
    ("Train on part of the data first (Training examples to use = 1,000-2,000)", "Most of the time, for a quick test", "Only for testing settings, not the final model"),
    ("Pack several short questions into one sequence", "Large, because most rows are far shorter than 192 tokens", "Needs a code change in the trainer"),
    ("Turn off gradient checkpointing when memory allows (e.g. with QLoRA)", "About 20-30% per step", "Needs more GPU memory"),
    ("A newer GPU (A100, L40S, H100) or more than one GPU", "Several times faster (bf16 + flash attention)", "Cost of the bigger machine"),
]
faster_table = ('<table class="spec metrics"><thead><tr><th>Change</th><th>Saves about</th><th>Trade-off</th></tr></thead><tbody>'
                + "".join(f"<tr><td>{esc(a)}</td><td class='tuned'>{esc(b)}</td><td class='base'>{esc(c)}</td></tr>" for a, b, c in FASTER)
                + "</tbody></table>")

legend_screen = ('<p class="legend screen-only">Click a question to see the correct answer and both models’ answers. '
                 '<span class="pill ok">✓ graded right</span> <span class="pill no">✗ graded wrong</span></p>')
logo = '<div class="logo" role="img" aria-label="Zeblok Computational"></div>'
legend = ('<p class="legend"><span class="ans ok"><span class="mark">✓</span>graded right</span>'
          '<span class="ans no"><span class="mark">✗</span>graded wrong</span> Long answers are shortened.</p>')

doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fine-Tuning Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@600;700&family=Montserrat:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {{
  --violet:#8000FF; --orange:#FF6F00; --yellow:#FBC80B; --ink:#0D0D10; --mute:#6B6B73; --plate:#F3F3F6; --white:#FFFFFF;
  --line:#E3E3E8; --grad:linear-gradient(90deg,#8000FF 0%,#3399BB 55%,#F8C600 100%);
}}
* {{ box-sizing:border-box; -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
html, body {{ background:var(--white); color:var(--ink); margin:0; }}
body {{ font-family:Montserrat, "Segoe UI", Arial, sans-serif; font-size:13px; line-height:1.5; }}
.page {{ max-width:1120px; margin:0 auto; padding:56px 40px; }}
.display {{ font-family:"Kelson Sans BG","Kelson Sans","Barlow Semi Condensed","Arial Narrow",sans-serif; font-weight:700; letter-spacing:-0.01em; line-height:1.05; }}
.accent {{ background:var(--grad); -webkit-background-clip:text; background-clip:text; color:transparent; }}
.label {{ font-size:11px; font-weight:600; letter-spacing:.12em; text-transform:uppercase; color:var(--mute); }}
.lead {{ color:#4A4A52; font-size:15px; max-width:760px; margin:10px auto 0; }}
.proof {{ color:var(--mute); font-size:13px; margin:6px 0 0; }}
.logo {{ width:126px; height:38px; margin:0 auto; background-image:url(data:image/jpeg;base64,{logo_b64});
  background-size:1000px 562.5px; background-position:-436px -32px; background-repeat:no-repeat; }}

/* cover */
.cover {{ text-align:center; min-height:640px; display:flex; flex-direction:column; justify-content:center; gap:14px; }}
.cover h1 {{ font-size:96px; margin:8px 0 0; }}
.cover .meta {{ font-size:12px; letter-spacing:.06em; color:var(--mute); font-weight:600; margin-top:18px; }}
.kpis {{ display:grid; grid-template-columns:repeat(2, 300px); gap:20px; justify-content:center; margin-top:34px; }}

/* sections */
section {{ break-before:page; page-break-before:always; }}
.sec-head {{ text-align:center; margin-bottom:30px; }}
.sec-head .label {{ font-size:17px; font-weight:700; letter-spacing:.1em; color:#4A4A52; }}
.sec-head h2 {{ font-size:52px; margin:10px 0 0; }}
h3.display {{ font-size:22px; margin:6px 0 0; }}
.sub {{ text-align:center; margin:40px 0 16px; }}
.sub h3 {{ font-size:28px; margin:6px 0 0; }}
.grid {{ display:grid; gap:18px; }}
.g2 {{ grid-template-columns:1fr 1fr; }}
.g3 {{ grid-template-columns:repeat(3, 1fr); }}
.tight {{ gap:28px; align-items:start; }}
.card {{ background:var(--plate); border-radius:24px; padding:26px 26px 24px; text-align:center; break-inside:avoid; }}
.card .num {{ color:var(--violet); font-weight:700; font-size:14px; }}
.card .tag {{ display:inline-block; margin-top:10px; font-size:10px; font-weight:700; letter-spacing:.1em; text-transform:uppercase;
  color:var(--violet); background:rgba(128,0,255,.10); border-radius:999px; padding:3px 10px; }}
.card .pair {{ font-size:54px; margin-top:6px; }}
.before {{ color:#A9A9B2; }}
.arrow {{ color:#A9A9B2; font-size:.5em; margin:0 .35em; vertical-align:.25em; font-family:Montserrat, sans-serif; font-weight:400; }}

/* hero number */
.hero {{ text-align:center; margin:0 auto 34px; }}
.hero .nums {{ font-size:120px; line-height:1; }}
.hero-labels {{ display:flex; justify-content:center; gap:150px; font-size:11px; font-weight:600; letter-spacing:.12em; text-transform:uppercase; color:var(--mute); margin-top:8px; }}

/* spec tables */
table {{ border-collapse:collapse; width:100%; }}
.spec th {{ text-align:left; font-size:11px; font-weight:600; letter-spacing:.12em; text-transform:uppercase; color:var(--mute);
  padding:0 12px 10px 0; border-bottom:1px solid var(--line); }}
.spec td {{ font-size:14.5px; padding:11px 12px 11px 0; border-bottom:1px solid var(--line); vertical-align:baseline; }}
.spec td:first-child {{ font-family:"Kelson Sans BG","Barlow Semi Condensed","Arial Narrow",sans-serif; font-weight:700; font-size:16px; width:42%; }}
.metrics td.base {{ color:var(--mute); }}
.metrics td.tuned {{ color:var(--violet); font-weight:700; }}
.metrics td:first-child {{ width:52%; }}
.note {{ text-align:center; color:var(--mute); max-width:820px; margin:22px auto 0; font-size:13.5px; }}

/* example tables */
.ex {{ font-size:12.5px; line-height:1.4; }}
.ex th {{ text-align:left; font-size:10px; font-weight:600; letter-spacing:.12em; text-transform:uppercase; color:var(--mute);
  padding:8px 8px; border-bottom:1px solid var(--line); background:var(--plate); }}
.ex th:first-child {{ border-radius:12px 0 0 12px; }}
.ex th:last-child {{ border-radius:0 12px 12px 0; }}
.ex td {{ padding:8px; border-bottom:1px solid var(--line); vertical-align:top; }}
.ex tr {{ break-inside:avoid; }}
.ex thead {{ display:table-header-group; }}
.ex td.n {{ color:var(--violet); font-weight:700; }}
.ex td.right {{ font-weight:500; }}
.c-n {{ width:3%; }} .c-q {{ width:23%; }} .c-r {{ width:22%; }} .c-a {{ width:26%; }}
.ans.ok {{ background:rgba(128,0,255,.07); }}
.ans.no {{ background:rgba(255,111,0,.10); }}
.mark {{ font-weight:700; margin-right:5px; }}
.ans.ok .mark {{ color:var(--violet); }}
.ans.no .mark {{ color:var(--orange); }}
.legend {{ text-align:center; color:var(--mute); font-size:12px; margin:0 0 14px; }}
.legend .ans {{ display:inline-block; border-radius:999px; padding:2px 12px; margin:0 6px; color:var(--ink); }}

.exblock {{ break-before:page; page-break-before:always; }}
.exblock .sub {{ margin-top:0; }}
/* bigger labels on the result pages: card labels, hero labels, 'Examples', table headers */
.card .label, .sub .label {{ font-size:15px; font-weight:700; letter-spacing:.1em; color:#4A4A52; }}
.hero-labels {{ font-size:15px !important; font-weight:700; color:#4A4A52; }}
.spec th, .ex th {{ font-size:13.5px !important; font-weight:700; color:#4A4A52; }}
.times td:first-child {{ width:26%; }}
.times td {{ font-size:14px; }}
.times tr.total td {{ color:var(--violet); font-weight:700; }}
.wrap3 {{ display:flex; flex-wrap:wrap; justify-content:center; }}
.wrap3 .card {{ flex:0 0 calc(33.333% - 12px); }}
/* expandable questions (screen only; the PDF shows the tables) */
@media screen {{ .print-only {{ display:none; }} }}
@media print {{ .screen-only {{ display:none !important; }} }}
.acc {{ max-width:1040px; margin:0 auto; }}
.acc-ctl {{ display:flex; justify-content:center; gap:10px; margin:0 0 16px; }}
.btn {{ font:600 13px Montserrat, sans-serif; border-radius:999px; padding:9px 22px; cursor:pointer; }}
.btn.primary {{ background:var(--violet); color:#fff; border:1.5px solid var(--violet); }}
.btn.secondary {{ background:#fff; color:var(--ink); border:1.5px solid var(--ink); }}
.btn:focus-visible, details.qa summary:focus-visible {{ outline:2px solid var(--violet); outline-offset:2px; }}
details.qa {{ background:var(--plate); border-radius:18px; margin:0 0 10px; }}
details.qa summary {{ list-style:none; display:flex; align-items:center; gap:14px; padding:14px 20px; cursor:pointer; }}
details.qa summary::-webkit-details-marker {{ display:none; }}
details.qa summary:hover .qt {{ color:var(--violet); }}
.qn {{ color:var(--violet); font-weight:700; font-size:14px; flex:0 0 auto; }}
.qt {{ flex:1 1 auto; font-weight:600; font-size:14.5px; }}
.pills {{ display:flex; gap:6px; flex:0 0 auto; }}
.pill {{ display:inline-block; font-size:12px; font-weight:700; border-radius:999px; padding:4px 11px; white-space:nowrap; }}
.pill.ok {{ background:rgba(128,0,255,.10); color:var(--violet); }}
.pill.no {{ background:rgba(255,111,0,.14); color:#B84F00; }}
.chev {{ width:9px; height:9px; border-right:2px solid var(--mute); border-bottom:2px solid var(--mute); transform:rotate(45deg); transition:transform .2s; flex:0 0 auto; margin:0 4px 4px 6px; }}
details[open] .chev {{ transform:rotate(-135deg); margin-bottom:-4px; }}
.qa-body {{ padding:0 20px 18px 56px; }}
.qa-right p {{ margin:4px 0 12px; font-weight:600; font-size:14px; }}
.qa-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
.qa-ans {{ background:#fff; border-radius:14px; padding:12px 14px; border-left:4px solid var(--line); }}
.qa-ans.ok {{ border-left-color:var(--violet); }}
.qa-ans.no {{ border-left-color:var(--orange); }}
.qa-ans p {{ margin:4px 0 0; font-size:13.5px; }}
.legend.screen-only .pill {{ margin:0 3px; }}
@media screen and (max-width:760px) {{
  details.qa summary {{ flex-wrap:wrap; padding:12px 14px; }}
  .qt {{ flex-basis:calc(100% - 60px); }}
  .pills {{ margin-left:36px; }}
  .qa-body {{ padding:0 14px 14px; }}
  .qa-grid {{ grid-template-columns:1fr; }}
}}
footer.end {{ text-align:center; margin-top:56px; color:var(--mute); font-size:11px; }}
footer.end .logo {{ margin-bottom:8px; }}

@page {{ size:A4 landscape; margin:12mm 14mm; }}
@media print {{
  body {{ font-size:12px; }}
  .page {{ max-width:none; padding:0; }}
  .cover {{ min-height:660px; gap:10px; }}
  .cover h1 {{ font-size:80px; }}
  .sec-head {{ margin-bottom:14px; }}
  .sec-head .label {{ font-size:17px; }}
  .sec-head h2 {{ font-size:40px; margin-top:6px; }}
  .lead {{ font-size:14px; margin-top:6px; }}
  .grid {{ gap:12px; }}
  .tight {{ gap:22px; }}
  .card {{ padding:14px 18px; border-radius:18px; }}
  h3.display {{ font-size:18px; margin-top:4px; }}
  .proof {{ font-size:13px; margin-top:4px; }}
  .card .tag {{ margin-top:6px; }}
  .card .pair {{ font-size:48px; margin-top:2px; }}
  .hero {{ margin-bottom:14px; }}
  .hero .nums {{ font-size:84px; }}
  .hero-labels {{ margin-top:4px; font-size:12px; }}
  .spec th {{ padding-bottom:6px; font-size:12px; }}
  .spec td {{ padding:5px 10px 5px 0; font-size:14px; line-height:1.35; }}
  .spec td:first-child {{ font-size:15.5px; width:40%; }}
  .metrics td {{ padding:7px 10px 7px 0; font-size:15px; }}
  .metrics td:first-child {{ font-size:16.5px; width:52%; }}
  .note {{ margin-top:8px; font-size:13px; }}
  .sub {{ margin:22px 0 10px; }}
  .sub h3 {{ font-size:28px; }}
  .legend {{ margin-bottom:8px; font-size:13px; }}
  .ex {{ font-size:12px; line-height:1.35; }}
  .ex th {{ font-size:11px; }}
  .ex td, .ex th {{ padding:6px 8px; }}
}}
@media screen and (max-width:760px) {{
  .page {{ padding:32px 16px; }}
  .g2, .g3 {{ grid-template-columns:1fr; }}
  .cover h1 {{ font-size:60px; }} .sec-head h2 {{ font-size:36px; }}
  .hero .nums {{ font-size:72px; }} .hero-labels {{ gap:60px; }}
  .kpis {{ grid-template-columns:1fr; }}
  .ex-wrap {{ overflow-x:auto; }}
}}
</style>
</head>
<body>
<main class="page">

<div class="cover">
  {logo}
  <div class="label" style="margin-top:40px">Fine-Tune Studio · Report</div>
  <h1 class="display">Fine-Tuning <span class="accent">Results.</span></h1>
  <p class="lead">What Fine-Tune Studio does, how a run is set up, and how two fine-tuned Qwen 2.5 7B models scored against the base model on 100 questions each.</p>
  <div class="kpis">
    <div class="card"><div class="label">qwen-financial-qa-10k-poc-spl-11301601</div>
      <div class="pair display"><span class="before">7%</span><span class="arrow">→</span><span class="accent">90%</span></div>
      <p class="proof">Accuracy on 100 questions, base → fine-tuned</p></div>
    <div class="card"><div class="label">pilot-augmented-seen</div>
      <div class="pair display"><span class="before">3%</span><span class="arrow">→</span><span class="accent">90%</span></div>
      <p class="proof">Accuracy on 100 questions, base → fine-tuned</p></div>
  </div>
  <div class="meta">30 November 2026 · Sankalp Jha</div>
</div>

<section>
  {section_head("01", "Studio", "Six sections.", "One studio.", "Each item in the Fine-Tune Studio menu, in one line.")}
  <div class="grid g3">{cards_studio}</div>
</section>

<section>
  {section_head("02", "New fine-tune", "Nine steps.", "Model to deploy.", "Steps 1 to 6 are the New fine-tune wizard; steps 7 to 9 run on the job page.")}
  <div class="grid g3">{cards_steps}</div>
</section>

<section>
  {section_head("03", "Result 1 · qwen-financial-qa-10k-poc-spl-11301601", "100 questions.", "90 right.", "The fine-tuned model answered 90 of 100 questions right; the base Qwen 2.5 7B answered 7. Better on 83, worse on none.")}
  {hero("7%", "90%", "Accuracy on 50 seen + 50 unseen questions")}
  <div class="grid g2 tight">
    {metrics_table(R1_METRICS)}
    <div>{group_cards(("Seen in training · 50", "8%", "100%", "46 better, 0 worse"), ("Unseen · 50", "6%", "80%", "37 better, 0 worse"))}
      <p class="note">Grading: a number answer must be within 1% of the right one; other answers must share most words with it. Unseen questions were never trained in their own wording, but their facts were in training through the extra questions. Two of the 10 unseen misses are grading misses.</p></div>
  </div>
</section>

<section>
  {section_head("04", "Result 2 · qwen-financial-qa-10k-poc-spl-11301601", "Base vs fine-tuned,", "question by question.", "The same 100 questions went to the base model and the fine-tuned model: 7 right vs 90 right. Below are only some examples, 25 seen and 25 unseen.")}
  {two_col_spec(R1_SETTINGS)}
  <p class="note">Extra questions were also written for the validation and test rows, with their own wording kept out. So the unseen questions are new wordings of facts the model trained on.</p>
  <div class="exblock"><div class="sub"><div class="label">Examples</div><h3 class="display">Seen questions: <span class="accent">25 examples.</span></h3>
    <p class="proof">On all 50 seen: base model 4 right, fine-tuned 50 right.</p></div>
  {legend_screen}
  {accordion(EX["r2"]["seen"], "acc-r2-seen")}
  <div class="print-only">{legend}
  <div class="ex-wrap">{example_table(rows_from_md("seen.md"))}</div></div></div>
  <div class="exblock"><div class="sub"><div class="label">Examples</div><h3 class="display">Unseen questions: <span class="accent">25 examples.</span></h3>
    <p class="proof">On all 50 unseen: base model 3 right, fine-tuned 40 right.</p></div>
  {legend_screen}
  {accordion(EX["r2"]["unseen"], "acc-r2-unseen")}
  <div class="print-only">{legend}
  <div class="ex-wrap">{example_table(rows_from_md("unseen.md"))}</div></div></div>
</section>

<section>
  {section_head("05", "Result 3 · pilot-augmented-seen", "Ten companies.", "90 right.", "The fine-tuned model answered 90 of 100 questions right; the base Qwen 2.5 7B answered 3. Better on 87, worse on none.")}
  {hero("3%", "90%", "Accuracy on 50 seen + 50 unseen questions")}
  <div class="grid g2 tight">
    {metrics_table(R3_METRICS)}
    <div>{group_cards(("Seen in training · 50", "4%", "98%", "47 better, 0 worse"), ("Unseen · 50", "2%", "82%", "40 better, 0 worse"))}
      <p class="note">Relative RMSE rose from 91% to 147.8% because of a few large number misses. The 50 test questions were left out of training, but extra questions were written for their passages too, so the unseen questions are new wordings of facts the model trained on.</p></div>
  </div>
</section>

<section>
  {section_head("05", "Result 3 · pilot-augmented-seen", "How it was", "trained.", "Run settings, then 25 seen and 25 unseen example questions.")}
  {two_col_spec(R3_SETTINGS)}
  <div class="exblock"><div class="sub"><div class="label">Examples</div><h3 class="display">Seen questions: <span class="accent">25 examples.</span></h3>
    <p class="proof">On all 50 seen: base model 2 right, fine-tuned 49 right.</p></div>
  {legend_screen}
  {accordion(EX["r3"]["seen"], "acc-r3-seen")}
  <div class="print-only">{legend}
  <div class="ex-wrap">{example_table(rows_from_md("pilot-seen.md"))}</div></div></div>
  <div class="exblock"><div class="sub"><div class="label">Examples</div><h3 class="display">Unseen questions: <span class="accent">25 examples.</span></h3>
    <p class="proof">On all 50 unseen: base model 1 right, fine-tuned 41 right.</p></div>
  {legend_screen}
  {accordion(EX["r3"]["unseen"], "acc-r3-unseen")}
  <div class="print-only">{legend}
  <div class="ex-wrap">{example_table(rows_from_md("pilot-unseen.md"))}</div></div></div>
</section>

<section>
  {section_head("06", "Training time", "Hours, not minutes.", "Here is why.", "How long each model took to train and what the time went into. The writing / training split of the 5h 38m run comes from progress readings during the run and is approximate.")}
  <div class="grid g2">
    <div class="card"><div class="label">qwen-financial-qa-10k-poc-spl-11301601</div>
      <div class="pair display"><span class="accent">5h 38m</span></div>
      <p class="proof">About 1h 25m writing extra questions + about 4h 13m training</p></div>
    <div class="card"><div class="label">pilot-augmented-seen</div>
      <div class="pair display"><span class="accent">58m</span></div>
      <p class="proof">Training only; its extra questions were written earlier by a separate script</p></div>
  </div>
  <div style="height:12px"></div>
  {time_table}
</section>

<section>
  {section_head("06", "Training time", "Why it took", "so long.", "Five things made the 11301601 run take 5h 38m.")}
  <div class="grid wrap3">{why_cards}</div>
</section>

<section>
  {section_head("06", "Training time", "How to make it", "faster.", "Savings are rough estimates for the 11301601 run; check accuracy on a small run before changing the defaults.")}
  {faster_table}
  <footer class="end">{logo}Fine-Tune Studio · Fine-Tuning Results · 30 November 2026</footer>
</section>

</main>
<script>
document.querySelectorAll('[data-open],[data-close]').forEach(function (b) {{
  b.addEventListener('click', function () {{
    var g = document.getElementById(b.dataset.open || b.dataset.close);
    g.querySelectorAll('details').forEach(function (d) {{ d.open = !!b.dataset.open; }});
  }});
}});
</script>
</body>
</html>
"""
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(doc, encoding="utf-8")
print("wrote", OUT, len(doc))
