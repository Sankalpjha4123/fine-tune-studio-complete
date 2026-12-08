"""Generate question-answer training data from data that has no questions in it.

sec_qa(folder)  SEC "Financial Statement Data Sets" (sub.txt, num.txt, pre.txt, from sec.gov): for a sample of
                10-K and 10-Q filings, each company's income statement and balance sheet become the context,
                and the questions are answered from them:
                  direct lookups        "What was X's net revenue for the quarter ended June 27, 2026?"
                  changes (calculated)  "By how much did ... change from ... to ...?"
                  not reported          a common item the statement does not contain -> "does not report"
                Every answer comes from the data; nothing is guessed. num.txt can be ~1 GB, so it is streamed
                line by line and only the rows of the chosen filings are kept.
table_qa(rows)  any table without question/answer columns: blocks of rows become the context, and each row
                gets a lookup question ("What is the <column> of <row>?") answered by its cell.
"""
import datetime as dt
import random
import re
from collections import defaultdict
from pathlib import Path

SEC_FILES = {"sub.txt", "num.txt", "pre.txt"}
SEC_MAX_FILINGS = 1000  # one filing per company, sampled with a fixed seed
MAX_LINES = 45          # statement lines shown in the context
STATEMENT_TITLE = {"IS": "Income statement", "BS": "Balance sheet"}

# Asked as "not reported" only when neither the tags nor any label mentions the item (a company may use its own tag).
NOT_REPORTED = {
    "IS": [("research and development expense", {"ResearchAndDevelopmentExpense",
            "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"}, ("research", "r&d", "development")),
           ("interest expense", {"InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt",
            "InterestAndDebtExpense", "InterestExpenseOperating"}, ("interest",)),
           ("advertising expense", {"AdvertisingExpense", "MarketingAndAdvertisingExpense"}, ("advertis", "marketing")),
           ("goodwill impairment", {"GoodwillImpairmentLoss"}, ("goodwill", "impairment"))],
    "BS": [("goodwill", {"Goodwill"}, ("goodwill",)),
           ("inventory", {"InventoryNet", "InventoryGross"}, ("inventor", "stock")),
           ("long-term debt", {"LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtNoncurrentExcludingCurrentMaturities",
            "LongTermDebtAndCapitalLeaseObligations"}, ("debt", "borrowing", "notes payable", "loan"))],
}


# Per-share amounts (EPS, dividends per share). The SEC files often give them the unit "USD", not "USD/shares",
# so they are also recognised by tag or label; otherwise they would be scaled to thousands and shown as "$0".
PER_SHARE_TAG = re.compile(r"PerShare|PerBasicShare|PerDilutedShare|PerUnit|PerOutstanding", re.I)
PER_SHARE_LABEL = re.compile(r"\bper (basic |diluted )?(common |ordinary |class [a-z] )?(share|unit)\b|per[- ]share", re.I)


def _per_share(tag, label, uom, value):
    if uom == "USD/shares" or PER_SHARE_TAG.search(tag):
        return True
    low = label.lower()
    return (bool(PER_SHARE_LABEL.search(label)) and abs(value) < 1000
            and "par value" not in low and "authorized" not in low)


def is_sec_folder(folder):
    return SEC_FILES <= {p.name.lower() for p in Path(folder).iterdir() if p.is_file()}


def _rows(path):
    """Tab-separated SEC file -> dict per line (no quoting in these files), streamed."""
    with open(path, encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) == len(header):
                yield dict(zip(header, parts))


def _date(s):
    try:
        return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    except (ValueError, TypeError):
        return None


def _day(d):
    return f"{d:%B} {d.day}, {d.year}"


def _company(name):
    name = re.sub(r"\s*/[A-Z]{2,3}/?\s*$", "", name.strip())  # SEC adds state codes such as "/DE/"
    return " ".join(w if (len(w) <= 3 and w.isalpha() and w not in ("INC", "THE", "AND", "OF", "CO"))
                    else w.capitalize() for w in name.split())


def _fmt(v, div):
    x = v / div
    s = f"{abs(x):,.1f}".rstrip("0").rstrip(".")
    return "0" if s == "0" else ("-" if x < 0 else "") + s  # never "-0"


def _money(v, div, unit):
    s = _fmt(v, div)
    if s in ("0", "-0"):
        return "$0"
    s = ("-$" + s[1:]) if s.startswith("-") else ("$" + s)
    return f"{s} {unit}".strip()


def _period(qtrs, d):
    return {1: "quarter ended", 2: "six months ended", 3: "nine months ended", 4: "fiscal year ended"}.get(qtrs, "period ended") + " " + _day(d)


def sec_qa(folder, max_filings=SEC_MAX_FILINGS, seed=42):
    folder = Path(folder)
    files = {p.name.lower(): p for p in folder.iterdir() if p.is_file()}
    rng = random.Random(seed)

    # 1. filings: 10-K and 10-Q, one per company
    subs, ciks = {}, set()
    for r in _rows(files["sub.txt"]):
        if r.get("form") in ("10-K", "10-Q") and _date(r.get("period", "")) and r.get("cik") not in ciks:
            ciks.add(r.get("cik"))
            subs[r["adsh"]] = r
    chosen = sorted(subs)
    rng.shuffle(chosen)
    chosen = set(chosen[:max_filings])

    # 2. statement lines (income statement, balance sheet; not the parenthetical ones)
    lines = defaultdict(lambda: defaultdict(list))  # adsh -> stmt -> [(report, line, tag, version, label)]
    for r in _rows(files["pre.txt"]):
        if r["adsh"] in chosen and r.get("stmt") in STATEMENT_TITLE and r.get("inpth") == "0" and r.get("negating") != "1":
            try:
                lines[r["adsh"]][r["stmt"]].append((int(r["report"]), int(r["line"]), r["tag"], r["version"], r["plabel"].strip()))
            except ValueError:
                continue
    needed = {(a, t, v) for a, st in lines.items() for rows in st.values() for _, _, t, v, _ in rows}

    # 3. values (whole company only: no segments, no co-registrants), streamed from the big num.txt
    values = defaultdict(dict)  # (adsh, tag, version) -> {(ddate, qtrs): (value, uom)}
    for r in _rows(files["num.txt"]):
        k = (r["adsh"], r["tag"], r["version"])
        if k in needed and not r.get("segments") and not r.get("coreg") and r.get("uom") in ("USD", "USD/shares"):
            try:
                values[k][(r["ddate"], int(r["qtrs"]))] = (float(r["value"]), r["uom"])
            except ValueError:
                continue

    out = []
    for adsh in sorted(chosen):
        sub = subs[adsh]
        company, form, period = _company(sub["name"]), sub["form"], _date(sub["period"])
        for stmt, rows in lines[adsh].items():
            first_report = min(r[0] for r in rows)  # the main statement when a filing has several
            rows = sorted(r for r in rows if r[0] == first_report)
            out += _statement_qa(adsh, stmt, rows, values, company, form, period, rng)
    return out


def _statement_qa(adsh, stmt, rows, values, company, form, period, rng):
    if stmt == "IS":
        options = [4] if form == "10-K" else [1, 2, 3]
    else:
        options = [0]
    cur = None
    for q in options:  # the period with values on most lines
        hits = sum(1 for *_, t, v, _ in rows if (period.strftime("%Y%m%d"), q) in values.get((adsh, t, v), {}))
        if hits >= 4:
            cur = (period.strftime("%Y%m%d"), q)
            break
    if cur is None:
        return []
    qtrs = cur[1]
    # prior column: the same length a year earlier (income statement) or an earlier balance-sheet date; of the
    # candidates, the date with values on the most lines (a stray value on an in-between date must not win)
    coverage = defaultdict(int)
    for *_, t, v, _ in rows:
        for (d, q) in values.get((adsh, t, v), {}):
            if q == qtrs and d < cur[0] and _date(d) and (stmt != "IS" or 330 <= (period - _date(d)).days <= 400):
                coverage[d] += 1
    best = max(coverage, key=lambda d: (coverage[d], d), default=None)
    prior = (best, qtrs) if best and coverage[best] >= 3 else None

    items, seen = [], set()
    for _, _, tag, ver, label in rows:
        vals = values.get((adsh, tag, ver), {})
        if cur not in vals or not label or label.lower() in seen:
            continue
        seen.add(label.lower())
        v, uom = vals[cur]
        pv = vals.get(prior, (None, None))[0] if prior else None
        items.append({"tag": tag, "label": label, "v": v, "pv": pv, "eps": _per_share(tag, label, uom, v)})
    items = items[:MAX_LINES]
    money = [i for i in items if not i["eps"]]
    if len(money) < 4:
        return []
    biggest = max(abs(i["v"]) for i in money)
    div, unit_plural, unit = (1e6, "USD millions", "million") if biggest >= 1e7 else \
        (1e3, "USD thousands", "thousand") if biggest >= 1e4 else (1, "USD", "")

    cur_d, prior_d = _date(cur[0]), _date(prior[0]) if prior else None
    if stmt == "IS":
        cap = lambda s: s[:1].upper() + s[1:]  # noqa: E731  (str.capitalize would lowercase the month)
        cur_head, prior_head = cap(_period(qtrs, cur_d)), cap(_period(qtrs, prior_d)) if prior else ""
        when, when_prior = "for the " + _period(qtrs, cur_d), "the " + _period(qtrs, prior_d) if prior else ""
    else:
        cur_head, prior_head = _day(cur_d), _day(prior_d) if prior else ""
        when, when_prior = "as of " + _day(cur_d), _day(prior_d) if prior else ""

    def cell(value, eps):
        if value is None:
            return ""
        return f"{value:.2f}" if eps else _fmt(value, div)

    title = STATEMENT_TITLE[stmt]
    eps_note = " except per-share amounts" if any(i["eps"] for i in items) else ""
    head = [f"{company}: {title.lower()} (Form {form}), in {unit_plural}{eps_note}",
            " | ".join(["Line item", cur_head] + ([prior_head] if prior else []))]
    body = [" | ".join([i["label"], cell(i["v"], i["eps"])] + ([cell(i["pv"], i["eps"])] if prior else [])) for i in items]
    context = "\n".join(head + body)

    def answer_of(i):
        if i["eps"]:
            return f"{'-' if i['v'] < 0 else ''}${abs(i['v']):.2f} per share"
        return _money(i["v"], div, unit)

    def rounds_to_zero(v, eps):
        """A value that is not 0 but shows as 0 at this scale (e.g. $12 thousand in a table in millions):
        "$0" would be a wrong answer, so such lines are kept in the table but not asked about."""
        return v != 0 and (round(abs(v), 2) == 0 if eps else _fmt(v, div) == "0")

    askable = [i for i in items if not rounds_to_zero(i["v"], i["eps"])]
    qa = []
    for i in rng.sample(askable, min(3 if stmt == "IS" else 2, len(askable))):  # direct lookups
        qa.append((f"What was {company}'s {_lower(i['label'])} {when}?", answer_of(i), False))
    changes = [i for i in money if i["pv"] is not None and _fmt(i["v"] - i["pv"], div) != "0"
               and not rounds_to_zero(i["v"], False) and not rounds_to_zero(i["pv"], False)]
    if changes:  # one calculated question
        i = rng.choice(changes)
        diff = i["v"] - i["pv"]
        qa.append((f"By how much did {company}'s {_lower(i['label'])} change from {when_prior} to "
                   f"{when.replace('for the ', 'the ').replace('as of ', '')}?",
                   f"It {'increased' if diff > 0 else 'decreased'} by {_money(abs(diff), div, unit)}, "
                   f"from {_money(i['pv'], div, unit)} to {_money(i['v'], div, unit)}.", True))
    labels = " ".join(i["label"].lower() for i in items)
    tags = {i["tag"] for i in items}
    absent = [c for c, ctags, words in NOT_REPORTED[stmt] if not (ctags & tags) and not any(w in labels for w in words)]
    if absent and rng.random() < 0.6:  # some "not reported" questions, so the model learns to say so
        concept = rng.choice(absent)
        qa.append((f"What was {company}'s {concept} {when}?", f"The {title.lower()} does not report {concept}.", False))
    return [{"question": q, "answer": a, "context": context, "group": company, "_calculated": calc} for q, a, calc in qa]


def _lower(label):
    return label if label[:2].isupper() else label[:1].lower() + label[1:]


# ------------------------------------------------------------------ any table

def _is_number(v):
    return bool(re.fullmatch(r"[-+(]?[$€£₹]?\s?[\d,]+(\.\d+)?\)?%?", str(v).strip()))


def table_qa(rows, max_questions=5000, block=8, seed=42):
    """Rows of a table (dicts) -> lookup questions, with a block of rows as the context of each question."""
    rows = [r for r in rows if isinstance(r, dict)]
    if len(rows) < 2:
        return []
    cols = [c for c in rows[0].keys() if not str(c).startswith("_")]
    filled = lambda r, c: str(r.get(c, "")).strip() not in ("", "nan", "None", "NaN")  # noqa: E731
    # the row name: the column with the most different text (not number) values, leftmost on a tie
    def score(c):
        vals = [str(r.get(c, "")).strip() for r in rows if filled(r, c)]
        text = [v for v in vals if not _is_number(v)]
        return (len(text) >= 0.5 * max(len(vals), 1), len(set(text)), -cols.index(c))
    key = max(cols, key=score)
    others = [c for c in cols if c != key]
    if not others:
        return []
    rng = random.Random(seed)
    cell = lambda v: str(v).replace("\n", " ").strip()[:100]  # noqa: E731
    out = []
    for i in range(0, len(rows), block):
        chunk, names = [], set()
        for r in rows[i:i + block]:
            name = str(r.get(key, "")).strip()
            if filled(r, key) and name.lower() not in names:  # a name must be unique within its block
                names.add(name.lower())
                chunk.append(r)
        if not chunk:
            continue
        context = "\n".join([" | ".join(str(c) for c in cols)] + [" | ".join(cell(r.get(c, "")) for c in cols) for r in chunk])
        varied = [c for c in others if len({cell(r.get(c, "")) for r in chunk}) > 1]  # a column that is the same on every row is a trivial question
        for r in chunk:
            options = [c for c in varied if filled(r, c)] or [c for c in others if filled(r, c)]
            if options:
                c = rng.choice(options)
                out.append({"question": f"What is the {c} of {str(r[key]).strip()}?", "answer": cell(r[c]),
                            "context": context})
                if len(out) >= max_questions:
                    return out
    return out
