"""Memory dataset (no context, no RAG) from the SEC Financial Statement Data Sets.

The 2026q3 model reads each answer from a table given with the question. This dataset is for the other way:
the model has to remember the figures, so every question names the company and the period and has NO table.

  - a small set of companies (memorising tens of thousands of figures does not work, see exp-memory-idk)
  - up to 15 figures per company, each asked in 5 different wordings (so the model learns the fact, not a sentence)
  - "I don't know" answers for companies that are NOT in the set, so it does not guess for them

The Studio splits the rows into train / validation / test by itself, so validation and test are mostly
other wordings of facts that are in training: that checks memory, which is the goal here.

Run from the studio folder:
  python experiments/build_sec_memory.py "<path to 2026q3.zip>" [out.jsonl] [companies] [unknown companies]
Upload the output file in Datasets.
"""
import json
import random
import re
import shutil
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qa_generate as G  # noqa: E402

FACTS_PER_COMPANY = 15
IDK = "I don't have reliable figures for {company}, so I won't guess."
WORDINGS = [
    "What was {company}'s {label} {when}?",
    "How much was {company}'s {label} {when}?",
    "{company}: what was the {label} {when}?",
    "Tell me the {label} of {company} {when}.",
    "According to its Form {form}, what was {company}'s {label} {when}?",
]


def statement_facts(company, form, period, stmt, rows, values, adsh):
    """The figures of one statement: [(label, when, answer)], the same values the 2026q3 dataset uses."""
    options = ([4] if form == "10-K" else [1, 2, 3]) if stmt == "IS" else [0]
    cur = next(((period.strftime("%Y%m%d"), q) for q in options
                if sum(1 for *_, t, v, _ in rows if (period.strftime("%Y%m%d"), q) in values.get((adsh, t, v), {})) >= 4), None)
    if cur is None:
        return []
    items, seen = [], set()
    for _, _, tag, ver, label in rows:
        vals = values.get((adsh, tag, ver), {})
        if cur not in vals or not label or label.lower() in seen:
            continue
        seen.add(label.lower())
        v, uom = vals[cur]
        items.append({"label": label, "v": v, "eps": G._per_share(tag, label, uom, v)})
    money = [i for i in items if not i["eps"]]
    if len(money) < 4:
        return []
    biggest = max(abs(i["v"]) for i in money)
    div, unit = (1e6, "million") if biggest >= 1e7 else (1e3, "thousand") if biggest >= 1e4 else (1, "")
    when = ("for the " + G._period(cur[1], G._date(cur[0]))) if stmt == "IS" else ("as of " + G._day(G._date(cur[0])))
    out = []
    for i in items:
        if i["eps"]:
            if round(abs(i["v"]), 2) == 0:
                continue
            answer = f"{'-' if i['v'] < 0 else ''}${abs(i['v']):.2f} per share"
        else:
            if i["v"] != 0 and G._fmt(i["v"], div) == "0":  # shows as 0 at this scale: not a fair question
                continue
            answer = G._money(i["v"], div, unit)
        out.append((G._lower(i["label"]), when, answer))
    return out


def load_companies(folder, max_filings=300, seed=42):
    """company -> (form, [(label, when, answer)]) for a random sample of 10-K / 10-Q filings, one per company
    (a sample keeps memory low: num.txt is large and only a few dozen companies are needed)."""
    files = {p.name.lower(): p for p in Path(folder).iterdir() if p.is_file()}
    subs, ciks = {}, set()
    for r in G._rows(files["sub.txt"]):
        if r.get("form") in ("10-K", "10-Q") and G._date(r.get("period", "")) and r.get("cik") not in ciks:
            ciks.add(r.get("cik"))
            subs[r["adsh"]] = r
    keep = sorted(subs)
    random.Random(seed).shuffle(keep)
    subs = {a: subs[a] for a in keep[:max_filings]}
    lines = defaultdict(lambda: defaultdict(list))
    for r in G._rows(files["pre.txt"]):
        if r["adsh"] in subs and r.get("stmt") in G.STATEMENT_TITLE and r.get("inpth") == "0" and r.get("negating") != "1":
            try:
                lines[r["adsh"]][r["stmt"]].append((int(r["report"]), int(r["line"]), r["tag"], r["version"], r["plabel"].strip()))
            except ValueError:
                continue
    needed = {(a, t, v) for a, st in lines.items() for rows in st.values() for _, _, t, v, _ in rows}
    values = defaultdict(dict)
    for r in G._rows(files["num.txt"]):
        k = (r["adsh"], r["tag"], r["version"])
        if k in needed and not r.get("segments") and not r.get("coreg") and r.get("uom") in ("USD", "USD/shares"):
            try:
                values[k][(r["ddate"], int(r["qtrs"]))] = (float(r["value"]), r["uom"])
            except ValueError:
                continue
    out = {}
    for adsh, sub in subs.items():
        name = re.sub(r"\s*/\s*[A-Z]{2,3}\s*/?\s*$", "", sub["name"].strip())  # "IONETIX CORP / DE /" -> "IONETIX CORP"
        company, form, period = G._company(name), sub["form"], G._date(sub["period"])
        facts = []
        for stmt in ("IS", "BS"):
            rows = lines[adsh].get(stmt)
            if rows:
                first = min(r[0] for r in rows)
                facts += statement_facts(company, form, period, stmt, sorted(r for r in rows if r[0] == first), values, adsh)
        if facts:
            out[company] = (form, facts)
    return out


def build(zip_path, out_path, n_companies=30, n_unknown=30, seed=42):
    tmp = Path(tempfile.mkdtemp())
    try:
        with zipfile.ZipFile(zip_path) as z:
            for name in ("sub.txt", "pre.txt", "num.txt"):
                z.extract(name, tmp)
        companies = load_companies(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rng = random.Random(seed)
    # companies with enough figures; well-known names are not needed, any company works the same way
    good = sorted(c for c, (_, f) in companies.items() if len(f) >= FACTS_PER_COMPANY)
    rng.shuffle(good)
    known, unknown = good[:n_companies], good[n_companies:n_companies + n_unknown]
    rows, facts_total = [], 0
    for company in sorted(known):
        form, facts = companies[company]
        for label, when, answer in facts[:FACTS_PER_COMPANY]:
            facts_total += 1
            for w in WORDINGS:
                rows.append({"question": w.format(company=company, label=label, when=when, form=form), "answer": answer})
    for company in sorted(unknown):
        form, facts = companies[company]
        for (label, when, _), w in zip(rng.sample(facts, 5), WORDINGS):
            rows.append({"question": w.format(company=company, label=label, when=when, form=form),
                         "answer": IDK.format(company=company)})
    rng.shuffle(rows)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"known_companies": known, "unknown_companies": unknown, "facts": facts_total, "rows": len(rows)}


if __name__ == "__main__":
    zp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "sec_memory_2026q3.jsonl"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    u = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    info = build(zp, out, n, u)
    print(f"{info['rows']} rows: {info['facts']} facts x {len(WORDINGS)} wordings for {len(info['known_companies'])} companies, "
          f"+ {len(info['unknown_companies']) * 5} 'I don't know' rows for {len(info['unknown_companies'])} other companies -> {out}")
    print("Known companies:", ", ".join(info["known_companies"]))
