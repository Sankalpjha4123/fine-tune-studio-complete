"""Tests for generated questions (qa_generate.py) and table text files.
Run from the studio folder:  python tests/test_generate.py   (exit code 0 = all passed)"""
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import dataprep  # noqa: E402
import qa_generate  # noqa: E402

T = Path(tempfile.mkdtemp(prefix="gen_"))
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))


def tsv(path, header, rows):
    path.write_text("\t".join(header) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")


# ---- 1. tables saved as .txt, and the row limit
d = T / "txt"
d.mkdir()
tsv(d / "prices.txt", ["product", "price", "stock"], [[f"Item {i}", f"{10 + i}.50", i * 3] for i in range(50)])
info = dataprep.inspect(d / "prices.txt")
check("Tab-separated .txt is read as a table", info["kind"] == "records" and info["rows"] == 50 and info["columns"] == ["product", "price", "stock"], str(info.get("columns")))
(d / "notes.txt").write_text("This is an ordinary note, with commas, and sentences.\nIt talks about revenue, growth, and margins.\n"
                             "Nothing here is a table; the lines are just prose, of different lengths, with some commas.\n" * 3, encoding="utf-8")
check("Ordinary prose .txt stays a document", dataprep.inspect(d / "notes.txt")["kind"] == "document")
old = dataprep.MAX_TABLE_ROWS
dataprep.MAX_TABLE_ROWS = 20
src = dataprep.load(d / "prices.txt")
dataprep.MAX_TABLE_ROWS = old
check("Big tables are cut at the row limit, and the notes say so", len(src["records"]) == 20 and src["notes"].get("rows_read_limit") == 20)

# ---- 2. any table without questions -> generated lookup questions
info = dataprep.inspect(d / "prices.txt")
check("A table without Q&A columns offers generation", info["can_generate"] and not info["confident"])
fields, report = dataprep.prepare(d / "prices.txt", T / "gen_out", generate=True)
rows = [json.loads(l) for l in (T / "gen_out" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
user, ans = rows[0]["messages"][0]["content"], rows[0]["messages"][1]["content"]
check("Generated: question about a row, answer is its cell, the block of rows is the context",
      user.startswith("Context: product | price | stock") and "What is the" in user and " of Item " in user and ans in user,
      user[:200] + " => " + ans)
check("Generated: all rows kept, report counts them", report.get("questions_generated") == 50 and report["kept"] == 50, json.dumps(report))

# ---- 3. SEC Financial Statement Data Sets (same columns as sec.gov)
sec = T / "sec"
sec.mkdir()
SUB_H = ["adsh", "cik", "name", "sic", "form", "period", "fy", "fp", "filed"]
tsv(sec / "sub.txt", SUB_H, [["0001-26-01", "11", "ADVANCED WIDGETS INC /DE/", "3674", "10-Q", "20260630", "2026", "Q2", "20260801"],
                              ["0002-26-01", "22", "BIG BANK CORP", "6022", "10-K", "20251231", "2025", "FY", "20260220"],
                              ["0003-26-01", "11", "ADVANCED WIDGETS INC /DE/", "3674", "10-Q", "20260331", "2026", "Q1", "20260501"],  # same company: skipped
                              ["0004-26-01", "33", "TINY SHELL CO", "6770", "8-K", "20260630", "2026", "Q2", "20260701"]])  # not 10-K/10-Q
PRE_H = ["adsh", "report", "line", "stmt", "inpth", "rfile", "tag", "version", "plabel", "negating"]
pre, num = [], []
NUM_H = ["adsh", "tag", "version", "ddate", "qtrs", "uom", "segments", "coreg", "value", "footnote"]
is_lines = [("Revenues", "Net revenue", 7685e6, 5835e6), ("CostOfRevenue", "Cost of sales", 4120e6, 3300e6),
            ("GrossProfit", "Gross profit", 3565e6, 2535e6), ("ResearchAndDevelopmentExpense", "Research and development", 1600e6, 1500e6),
            ("OperatingIncomeLoss", "Operating income", 900e6, 500e6), ("NetIncomeLoss", "Net income (loss)", -120e6, 300e6)]
for n, (tag, label, cur, prior) in enumerate(is_lines, 1):
    pre.append(["0001-26-01", "2", n, "IS", "0", "H", tag, "us-gaap/2026", label, "0"])
    num.append(["0001-26-01", tag, "us-gaap/2026", "20260630", "1", "USD", "", "", f"{cur:.4f}", ""])
    num.append(["0001-26-01", tag, "us-gaap/2026", "20250630", "1", "USD", "", "", f"{prior:.4f}", ""])
    num.append(["0001-26-01", tag, "us-gaap/2026", "20260630", "2", "USD", "", "", f"{cur * 2:.4f}", ""])  # six months: not used
    num.append(["0001-26-01", tag, "us-gaap/2026", "20260630", "1", "USD", "Product=Chips;", "", "1.0", ""])  # a segment: ignored
pre.append(["0001-26-01", "2", 7, "IS", "0", "H", "EarningsPerShareDiluted", "us-gaap/2026", "Diluted earnings per share", "0"])
num.append(["0001-26-01", "EarningsPerShareDiluted", "us-gaap/2026", "20260630", "1", "USD/shares", "", "", "-0.07", ""])
pre.append(["0001-26-01", "3", 1, "IS", "1", "H", "Revenues", "us-gaap/2026", "Parenthetical revenue", "0"])  # parenthetical: ignored
bs_lines = [("CashAndCashEquivalentsAtCarryingValue", "Cash and cash equivalents", 5e9, 4e9), ("Goodwill", "Goodwill", 2e9, 2e9),
            ("Assets", "Total assets", 70e9, 67e9), ("Liabilities", "Total liabilities", 30e9, 31e9),
            ("StockholdersEquity", "Total stockholders' equity", 40e9, 36e9)]
for n, (tag, label, cur, prior) in enumerate(bs_lines, 1):
    pre.append(["0001-26-01", "4", n, "BS", "0", "H", tag, "us-gaap/2026", label, "0"])
    num.append(["0001-26-01", tag, "us-gaap/2026", "20260630", "0", "USD", "", "", f"{cur:.4f}", ""])
    num.append(["0001-26-01", tag, "us-gaap/2026", "20251231", "0", "USD", "", "", f"{prior:.4f}", ""])
for n, (tag, label, cur) in enumerate([("InterestIncome", "Interest income", 9100e6), ("InterestExpense", "Interest expense", 2100e6),
                                         ("NoninterestExpense", "Noninterest expense", 3000e6), ("NetIncomeLoss", "Net income", 2500e6)], 1):
    pre.append(["0002-26-01", "2", n, "IS", "0", "H", tag, "us-gaap/2025", label, "0"])
    num.append(["0002-26-01", tag, "us-gaap/2025", "20251231", "4", "USD", "", "", f"{cur:.4f}", ""])
tsv(sec / "sub.txt", SUB_H, [r for r in [["0001-26-01", "11", "ADVANCED WIDGETS INC /DE/", "3674", "10-Q", "20260630", "2026", "Q2", "20260801"],
                                          ["0002-26-01", "22", "BIG BANK CORP", "6022", "10-K", "20251231", "2025", "FY", "20260220"],
                                          ["0003-26-01", "11", "ADVANCED WIDGETS INC /DE/", "3674", "10-Q", "20260331", "2026", "Q1", "20260501"],
                                          ["0004-26-01", "33", "TINY SHELL CO", "6770", "8-K", "20260630", "2026", "Q2", "20260701"]]])
tsv(sec / "pre.txt", PRE_H, pre)
tsv(sec / "num.txt", NUM_H, num)
tsv(sec / "tag.txt", ["tag", "version", "tlabel"], [["Revenues", "us-gaap/2026", "Revenues"]])
(sec / "readme.htm").write_text("<table>" + "".join(f"<tr><td>f{i}</td><td>description {i}</td></tr>" for i in range(10)) + "</table>", encoding="utf-8")
with zipfile.ZipFile(T / "2026q2.zip", "w") as z:
    for f in sec.iterdir():
        z.write(f, f.name)
up = T / "upload"
up.mkdir()
shutil.copy(T / "2026q2.zip", up / "2026q2.zip")
info = dataprep.inspect(up / "2026q2.zip")
check("SEC data recognised, no column matching needed", info["structure_label"].startswith("SEC financial statement data") and info["confident"]
      and info.get("sec_companies") == 2, f"{info['structure_label']} {info.get('sec_companies')}")
recs = dataprep.load(up / "2026q2.zip")["records"]
by_q = {r["question"]: r for r in recs}
aw = [r for r in recs if r["group"] == "Advanced Widgets Inc"]
check("Company name tidied (no /DE/), 8-K and the second filing of a company left out",
      aw and not any("TINY" in r["group"].upper() for r in recs) and all("/DE/" not in r["question"] for r in recs), str({r["group"] for r in recs}))
ctx_is = next(r["context"] for r in aw if "income statement" in r["context"])
check("Income statement context: quarter columns, millions, segment and 6-month values ignored",
      "Quarter ended June 30, 2026 | Quarter ended June 30, 2025" in ctx_is and "Net revenue | 7,685 | 5,835" in ctx_is
      and "Net income (loss) | -120 | 300" in ctx_is and "Diluted earnings per share | -0.07" in ctx_is
      and "15,370" not in ctx_is and "Parenthetical" not in ctx_is, ctx_is)
direct = [r for r in aw if r["question"].startswith("What was") and "does not report" not in r["answer"]]
ok = True
for r in direct:  # every direct answer must be in its context
    ok &= not (dataprep.numbers(r["answer"]) - dataprep.numbers(r["context"]))
check("Direct answers come from the context (e.g. $7,685 million)", direct and ok, json.dumps([(r["question"], r["answer"]) for r in direct])[:400])
change = [r for r in aw if r["question"].startswith("By how much")]
check("Change questions are calculated and marked so",
      change and all(r["_calculated"] for r in change) and all(("increased by" in r["answer"]) or ("decreased by" in r["answer"]) for r in change),
      json.dumps([(r["question"], r["answer"]) for r in change]))
ctx_bs = next(r["context"] for r in aw if "balance sheet" in r["context"])
check("Balance sheet context: date columns, USD millions", "Line item | June 30, 2026 | December 31, 2025" in ctx_bs and "Total assets | 70,000 | 67,000" in ctx_bs, ctx_bs)
nr = [r for r in recs if "does not report" in r["answer"]]
check("'Not reported' only for items really missing (never goodwill for a company that reports it)",
      all(not ("goodwill" in r["question"] and r["group"] == "Advanced Widgets Inc" and "balance sheet" in r["context"]) for r in nr)
      and all(not ("research" in r["question"] and r["group"] == "Advanced Widgets Inc") for r in nr), json.dumps([(r["group"], r["question"]) for r in nr]))
check("The generated questions are saved, so the big files are read once", (up / "_unpacked" / ".sec_qa.jsonl").exists())
fields, report = dataprep.prepare(up / "2026q2.zip", T / "sec_out")
check("SEC prepare: calculated answers kept, nothing wrongly excluded",
      report.get("excluded_number_mismatch", 0) == 0 and report["kept"] == len(recs) and fields["structure"] == "sec", json.dumps(report))
row = json.loads((T / "sec_out" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])["messages"][0]["content"]
check("SEC prompt: Company + Context + Question", row.startswith("Company: ") and "\nContext: " in row and "\nQuestion: " in row, row[:160])

# Per-share lines with the unit "USD" (as in the real 2026q3 files), found by tag or by label, and a line too small
# to show at the table's scale ($12 thousand in a table in millions): never answered as "$0".
import datetime as _dt
import random as _random
import qa_generate
lines = [("Revenues", "Revenue", 5e9, 4e9), ("CostOfRevenue", "Cost of revenue", 3e9, 2.5e9),
         ("OperatingIncomeLoss", "Operating income", 1e9, 0.8e9), ("NetIncomeLoss", "Net income", 0.6e9, 0.5e9),
         ("OtherNonoperatingIncomeExpense", "Other income", 12e3, -8e3),
         ("EarningsPerShareDiluted", "Diluted (in dollars per share)", 0.34, 0.41),
         ("NetLossBasicCustom", "Net loss per share, basic", -0.05, -0.12)]
rows = [(2, n, tag, "v1", label) for n, (tag, label, _, _) in enumerate(lines, 1)]
vals = {("A1", tag, "v1"): {("20260630", 1): (cur, "USD"), ("20250630", 1): (prior, "USD")} for tag, _, cur, prior in lines}
qas = [r for seed in range(60) for r in qa_generate._statement_qa("A1", "IS", rows, vals, "Acme Corp", "10-Q",
                                                                  _dt.date(2026, 6, 30), _random.Random(seed))]
ctx = qas[0]["context"]
check("Per-share lines in USD stay per share (by tag and by label), in a table in millions",
      "Diluted (in dollars per share) | 0.34 | 0.41" in ctx and "Net loss per share, basic | -0.05 | -0.12" in ctx
      and "except per-share amounts" in ctx and "Other income | 0 | 0" in ctx and "-0 " not in ctx, ctx)
answers = {q["question"]: q["answer"] for q in qas}
eps_answers = {a for q, a in answers.items() if "per share" in q}
check("Per-share answers read like $0.34 per share; nothing is answered $0 or asked about a line shown as 0",
      eps_answers <= {"$0.34 per share", "-$0.05 per share"} and eps_answers
      and not any(a == "$0" or "by $0," in a for a in answers.values())
      and not any("other income" in q for q in answers), json.dumps(sorted(answers.items()))[:600])

passed = sum(ok for _, ok in results)
print(f"\n{passed}/{len(results)} passed")
shutil.rmtree(T, ignore_errors=True)
sys.exit(0 if passed == len(results) else 1)
