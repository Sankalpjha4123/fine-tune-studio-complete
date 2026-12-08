"""Tests for the file formats dataprep.py reads (Phase 1: archives, nested JSON, XML/HTML/YAML/Arrow, SQLite, encodings).
Run from the studio folder:  python tests/test_formats.py   (exit code 0 = all passed)"""
import gzip
import io
import json
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import dataprep  # noqa: E402

T = Path(tempfile.mkdtemp(prefix="fmt_"))
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))


def fresh(name):
    d = T / name
    d.mkdir()
    return d


QA = [{"question": f"What was revenue in year {2010 + i}?", "answer": f"${100 + i} million",
       "context": f"Revenue in year {2010 + i} was ${100 + i} million, up from the year before."} for i in range(30)]

# 1. CSV, and the same CSV in other encodings
d = fresh("csv")
csv_text = "Question,Answer,Source Text\n" + "".join(f"\"{r['question']}\",\"{r['answer']}\",\"{r['context']}\"\n" for r in QA) + "\"Café question é?\",\"Résumé answer\",\"\"\n"
for enc in ("utf-8", "utf-16", "utf-16-le", "cp1252"):
    p = d / f"data_{enc}.csv"
    p.write_bytes(csv_text.encode(enc))
    info = dataprep.inspect(p)
    ok = info["rows"] == 31 and info["mapping"].get("context") == "Source Text"
    rec = dataprep.load(p)["records"][-1]
    check(f"CSV in {enc}: rows, mapping, accents", ok and rec["Question"] == "Café question é?",
          f"{info.get('encoding')} {info['rows']} {info['mapping']} {rec['Question']!r}")

# 2. NDJSON, JSON-Lines saved as .json, YAML
d = fresh("lines")
(d / "a.ndjson").write_text("\n".join(json.dumps(r) for r in QA), encoding="utf-8")
check("NDJSON", dataprep.inspect(d / "a.ndjson")["rows"] == 30)
(d / "b.json").write_text("\n".join(json.dumps(r) for r in QA), encoding="utf-8")
check("JSON Lines saved as .json", dataprep.inspect(d / "b.json")["rows"] == 30)
import yaml  # noqa: E402
(d / "c.yaml").write_text(yaml.safe_dump(QA), encoding="utf-8")
check("YAML", dataprep.inspect(d / "c.yaml")["rows"] == 30)
(d / "evil.yaml").write_text("!!python/object/apply:os.system ['echo hacked']\n", encoding="utf-8")
try:
    dataprep.inspect(d / "evil.yaml")
    check("YAML with code is refused", False)
except Exception as exc:
    check("YAML with code is refused (safe_load)", "constructor" in str(exc).lower() or "could not" in str(exc).lower(), str(exc))

# 3. XML, Feather, Arrow stream, Excel
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.ipc as ipc  # noqa: E402
d = fresh("frames")
df = pd.DataFrame(QA)
df.to_xml(d / "a.xml", index=False, parser="etree")
check("XML", dataprep.inspect(d / "a.xml")["rows"] == 30)
(d / "xxe.xml").write_text('<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
                           '<data><row><question>q?</question><answer>&x;</answer></row></data>', encoding="utf-8")
try:
    recs = dataprep.load(d / "xxe.xml")["records"]
    check("XML external entity is not fetched", "root:" not in json.dumps(recs), json.dumps(recs)[:100])
except Exception as exc:
    check("XML external entity is refused", True, str(exc))
df.to_feather(d / "a.feather")
check("Feather", dataprep.inspect(d / "a.feather")["rows"] == 30)
with open(d / "s.arrow", "wb") as f:
    table = pa.Table.from_pandas(df)
    with ipc.new_stream(f, table.schema) as w:
        w.write_table(table)
check("Arrow stream format", dataprep.inspect(d / "s.arrow")["rows"] == 30)
df.to_excel(d / "a.xlsx", index=False)
check("Excel (unchanged)", dataprep.inspect(d / "a.xlsx")["rows"] == 30)

# 4. SQLite: the question/answer table is chosen over a small one
d = fresh("db")
con = sqlite3.connect(d / "a.db")
con.execute("CREATE TABLE meta (k TEXT)")
con.execute("INSERT INTO meta VALUES ('x')")
con.execute('CREATE TABLE "faq table" (question TEXT, answer TEXT, context TEXT)')
con.executemany('INSERT INTO "faq table" VALUES (?,?,?)', [(r["question"], r["answer"], r["context"]) for r in QA])
con.commit()
con.close()
info = dataprep.inspect(d / "a.db")
check("SQLite picks the Q&A table", info["rows"] == 30 and info.get("table_used") == "faq table", str(info.get("table_used")))
check("SQLite file is not modified (read-only)", sqlite3.connect(d / "a.db").execute('SELECT COUNT(*) FROM "faq table"').fetchone()[0] == 30)

# 5. HTML: a big table is data, an article is a document
d = fresh("html")
(d / "t.html").write_text("<html><body><p>Intro</p>" + df.to_html(index=False) + "<script>alert(1)</script></body></html>", encoding="utf-8")
info = dataprep.inspect(d / "t.html")
check("HTML table -> records", info["kind"] == "records" and info["rows"] == 30, info["kind"])
(d / "a.html").write_text("<html><head><style>p{}</style><script>var secret=1</script></head><body>"
                          + "".join(f"<p>Paragraph {i}: the company grew revenue and margins in many regions.</p>" for i in range(20))
                          + "</body></html>", encoding="utf-8")
info = dataprep.inspect(d / "a.html")
src = dataprep.load(d / "a.html")
check("HTML article -> document text, scripts removed", info["kind"] == "document" and "secret" not in src["text"], info["kind"])

# 6. Nested JSON: TAT-QA layout
TATQA = [{
    "table": {"uid": "3ffd9053-a45d-491c-957a-1b2fa0af0570",
              "table": [["", "", "Years Ended September 30,", ""], ["", "2019", "2018", "2017"],
                        ["Fixed Price", "$ 1,452.4", "$ 1,146.2", "$ 1,036.9"], ["Other", "44.1", "56.7", "70.8"],
                        ["Total sales", "$1,496.5", "$1,202.9", "$1,107.7"]]},
    "paragraphs": [{"uid": "f4ac7069-10a2-47e9-995c-3903293b3d47", "order": 1,
                    "text": "Sales by Contract Type: Substantially all of our contracts are fixed-price type contracts."},
                   {"uid": "79e37805-6558-4a8c-b033-32be6bffef48", "order": 2,
                    "text": "On a cost-plus type contract, we are paid our allowable incurred costs plus a profit."}],
    "questions": [
        {"uid": "q1", "order": 1, "question": "What is the company paid on a cost-plus type contract?",
         "answer": ["our allowable incurred costs plus a profit"], "derivation": "", "answer_type": "span",
         "answer_from": "text", "rel_paragraphs": ["2"], "req_comparison": False, "scale": ""},
        {"uid": "q2", "order": 2, "question": "What is the amount of total sales in 2019?", "answer": ["$1,496.5"],
         "derivation": "", "answer_type": "span", "answer_from": "table-text", "rel_paragraphs": ["2"],
         "req_comparison": False, "scale": "million"},
        {"uid": "q3", "order": 3, "question": "What is the change in Other in 2019 from 2018?", "answer": -12.6,
         "derivation": "44.1-56.7", "answer_type": "arithmetic", "answer_from": "table-text", "rel_paragraphs": ["2"],
         "req_comparison": False, "scale": "million"},
        {"uid": "q4", "order": 4, "question": "What is the percentage change in Other in 2019 from 2018?", "answer": -22.22,
         "derivation": "(44.1-56.7)/56.7", "answer_type": "arithmetic", "answer_from": "table-text",
         "rel_paragraphs": ["2"], "req_comparison": False, "scale": "percent"},
        {"uid": "q5", "order": 5, "question": "What are the contract types?", "answer": ["fixed-price type", "cost-plus type"],
         "derivation": "", "answer_type": "multi-span", "answer_from": "text", "rel_paragraphs": ["1", "2"],
         "req_comparison": False, "scale": ""}]}]
# a second report where the same question has a different answer: must NOT be a conflict
second = json.loads(json.dumps(TATQA[0]))
second["table"]["table"][4] = ["Total sales", "$2,000.0", "$1,900.0", "$1,800.0"]
second["paragraphs"][0]["text"] = "A different company: all of its contracts are fixed-price type contracts too."
second["questions"] = [dict(second["questions"][1], uid="q6", answer=["$2,000.0"])]
d = fresh("tatqa")
(d / "tatqa_dataset_dev.json").write_text(json.dumps(TATQA + [second]), encoding="utf-8")
info = dataprep.inspect(d / "tatqa_dataset_dev.json")
recs = dataprep.load(d / "tatqa_dataset_dev.json")["records"]
A = lambda pre: next(r["answer"] for r in recs if r["question"].startswith(pre))  # noqa: E731
ctx = recs[0]["context"]
check("TAT-QA: nested questions found", info["rows"] == 6 and "Nested JSON" in info["structure_label"], f"{info['rows']} {info['structure_label']}")
check("TAT-QA: answers (list, scale, percent, multi-span)",
      A("What is the amount of total sales") == "$1,496.5 million"
      and A("What is the change in Other") == "-12.6 million"
      and A("What is the percentage change") == "-22.22%"
      and A("What are the contract types") == "fixed-price type, cost-plus type", json.dumps([r["answer"] for r in recs]))
check("TAT-QA: context has table + paragraphs, no ids",
      "Total sales | $1,496.5" in ctx and "cost-plus type contract" in ctx and "3ffd9053" not in ctx and "f4ac7069" not in ctx, ctx[:300])
check("TAT-QA: context has no other questions or answers", "What is the" not in ctx and "-12.6" not in ctx)
out = T / "tatqa_out"
fields, report = dataprep.prepare(d / "tatqa_dataset_dev.json", out)
check("TAT-QA prepare: all 6 kept (calculated answers kept, same question on another report is not a conflict)",
      report["kept"] == 6 and report.get("excluded_conflicts", 0) == 0 and report.get("number_check_off_calculated_answers", 0) >= 1,
      json.dumps(report))
row = json.loads((out / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
check("TAT-QA prepare: prompt has Context + Question", row["messages"][0]["content"].startswith("Context: ") and "\nQuestion: " in row["messages"][0]["content"])
check("TAT-QA prepare: structure saved as nested", fields["structure"] == "nested", fields["structure"])

# 7. Nested JSON: FinQA layout (two copies of the table, metadata lists, qa block with metadata)
FINQA = [{"pre_text": ["entergy corporation and subsidiaries management financial discussion and analysis of results .",
                       "net revenue utility following is an analysis of the change in net revenue comparing 2015 to 2014 ."],
          "post_text": ["the retail electric price variance is primarily due to formula rate plan increases ."],
          "filename": "ETR/2016/page_23.pdf",
          "table_ori": [["", "Amount (In Millions)"], ["2014 net revenue", "$5,735"], ["Retail electric price", "187"], ["2015 net revenue", "$5,829"]],
          "table": [["", "amount ( in millions )"], ["2014 net revenue", "$ 5735"], ["retail electric price", "187"], ["2015 net revenue", "$ 5829"]],
          "qa": {"question": "what is the net change in net revenue during 2015 for entergy corporation?", "answer": "94",
                 "explanation": "", "ann_table_rows": [1, 8], "steps": [{"op": "minus2-1", "arg1": "5829", "arg2": "5735", "res": "94"}],
                 "program": "subtract(5829, 5735)", "gold_inds": {"table_1": "the 2014 net revenue of amount ( in millions ) is $ 5735 ;"},
                 "exe_ans": 94.0, "model_input": [["table_1", "the 2014 net revenue of amount ( in millions ) is $ 5735 ;"]]},
          "id": "ETR/2016/page_23.pdf-2",
          "table_retrieved": [{"score": 3.04, "ind": "table_8"}], "text_retrieved_all": [{"score": 0.39, "ind": "text_10"}]}]
d = fresh("finqa")
(d / "test.json").write_text(json.dumps(FINQA * 3), encoding="utf-8")
recs = dataprep.load(d / "test.json")["records"]
c = recs[0]["context"]
check("FinQA: question + answer", recs[0]["question"].startswith("what is the net change") and recs[0]["answer"] == "94", recs[0]["answer"])
check("FinQA: context = text + ONE table, no metadata or program",
      "entergy corporation" in c and c.count("2014 net revenue") == 1 and "subtract(" not in c and "table_8" not in c
      and "gold" not in c and "ETR/2016" not in c, c[:400])

# 8. SQuAD layout and ConvFinQA-style qa_0 / qa_1 in one item
SQUAD = {"version": "1.1", "data": [{"title": "Revenue", "paragraphs": [{
    "context": "The company reported revenue of $12.9 billion in 2023, an increase of 5 percent.",
    "qas": [{"id": "a1", "question": "What was revenue in 2023?", "answers": [{"text": "$12.9 billion", "answer_start": 31}, {"text": "$12.9 billion", "answer_start": 31}]}]}]}]}
d = fresh("squad")
(d / "squad.json").write_text(json.dumps(SQUAD), encoding="utf-8")
r = dataprep.load(d / "squad.json")["records"]
check("SQuAD: answer text + paragraph context", r and r[0]["answer"] == "$12.9 billion" and "reported revenue" in r[0]["context"], json.dumps(r)[:200])
CONV = [{"pre_text": ["the company had revenue growth in both years and paid dividends to shareholders ."],
         "table": [["", "2019", "2018"], ["revenue", "100", "80"]],
         "qa_0": {"question": "what was revenue in 2019?", "answer": "100"},
         "qa_1": {"question": "what was the change from 2018?", "answer": "20"}}]
d = fresh("conv")
(d / "train.json").write_text(json.dumps(CONV), encoding="utf-8")
r = dataprep.load(d / "train.json")["records"]
check("ConvFinQA-style: both questions, neither sees the other", len(r) == 2 and all("what was" not in x["context"] for x in r), json.dumps(r)[:300])

# 9. Archives
d = fresh("arch")
src_dir = fresh("arch_src")
(src_dir / "train.csv").write_text(csv_text, encoding="utf-8")
(src_dir / "dev.csv").write_text(csv_text, encoding="utf-8")
(src_dir / "readme.md").write_text("# About\nThis archive holds a question answering dataset used for testing the tool.", encoding="utf-8")
inner = io.BytesIO()
with zipfile.ZipFile(inner, "w") as z:
    z.writestr("more.ndjson", "\n".join(json.dumps(r) for r in QA))
with zipfile.ZipFile(d / "data.zip", "w") as z:
    z.write(src_dir / "train.csv", "data/train.csv")
    z.write(src_dir / "dev.csv", "data/dev.csv")
    z.write(src_dir / "readme.md", "readme.md")
    z.writestr("__MACOSX/data/._train.csv", "junk")
    z.writestr(".hidden.csv", "a,b\n1,2\n")
    z.writestr("inner.zip", inner.getvalue())
info = dataprep.inspect(d / "data.zip")
check("ZIP: two CSVs with the same layout combined, others listed as skipped",
      info["rows"] == 62 and info.get("archive_files_used") == ["data/dev.csv", "data/train.csv"]
      and any("readme.md" in s for s in info.get("archive_files_skipped", []))
      and any("more.ndjson" in s for s in info.get("archive_files_skipped", [])), json.dumps(info)[:400])
check("ZIP: Mac metadata and hidden files not unpacked",
      not any("__MACOSX" in str(p) or p.name == ".hidden.csv" for p in (d / "_unpacked").rglob("*")))
fields, report = dataprep.prepare(d / "data.zip", T / "zip_out")
check("ZIP prepare works and reuses the unpacked files", report.get("archive_files_used") == 2 and report["kept"] >= 30, json.dumps(report))

d = fresh("tgz")
with tarfile.open(d / "data.tar.gz", "w:gz") as tar:
    data = "\n".join(json.dumps(r) for r in QA).encode()
    ti = tarfile.TarInfo("set/train.jsonl"); ti.size = len(data); tar.addfile(ti, io.BytesIO(data))
    link = tarfile.TarInfo("set/link.jsonl"); link.type = tarfile.SYMTYPE; link.linkname = "/etc/passwd"; tar.addfile(link)
check("TAR.GZ: data read, symlink skipped", dataprep.inspect(d / "data.tar.gz")["rows"] == 30
      and not (d / "_unpacked" / "set" / "link.jsonl").exists())

d = fresh("gz")
with gzip.open(d / "data.csv.gz", "wb") as g:
    g.write(csv_text.encode())
check("Single .csv.gz", dataprep.inspect(d / "data.csv.gz")["rows"] == 31)

d = fresh("slip")
with zipfile.ZipFile(d / "evil.zip", "w") as z:
    z.writestr("../../escaped.csv", csv_text)
    z.writestr("/abs/escaped2.csv", csv_text)
    z.writestr("C:/escaped3.csv", csv_text)
    z.writestr("ok/good.csv", csv_text)
info = dataprep.inspect(d / "evil.zip")
escaped = [p for p in T.rglob("escaped*")]
check("ZIP slip: '..', absolute and drive paths never written", info["rows"] == 31 and not escaped, str(escaped))

d = fresh("bomb")
with zipfile.ZipFile(d / "bomb.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("big.csv", b"a,b\n" + b"0" * (5 * 1024 * 1024))
old = dataprep.MAX_UNPACKED_BYTES
dataprep.MAX_UNPACKED_BYTES = 1024 * 1024  # 1 MB for the test
try:
    dataprep.inspect(d / "bomb.zip")
    check("Zip bomb is stopped", False)
except dataprep.UnpackError as exc:
    check("Zip bomb is stopped, partial files removed", "zip bomb" in str(exc) and not (d / "_unpacked").exists(), str(exc))
finally:
    dataprep.MAX_UNPACKED_BYTES = old

# 10. Unsupported, and the old formats still behave the same
check("Unsupported .exe is refused", not dataprep.is_supported("tool.exe") and dataprep.is_supported("x.tar.gz"))
poc = Path(dataprep.__file__).resolve().parent.parent / "train.jsonl"
if poc.exists():
    info = dataprep.inspect(poc)
    check("POC chat JSONL (unchanged)", info["structure"] == "chat" and info["rows"] == 5760, f"{info['structure']} {info['rows']}")

passed = sum(ok for _, ok in results)
print(f"\n{passed}/{len(results)} passed")
shutil.rmtree(T, ignore_errors=True)
sys.exit(0 if passed == len(results) else 1)
