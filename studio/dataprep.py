"""Automatic dataset preparation.

inspect(path) -> what the file is and how its columns map
prepare(path, out_dir, mapping) -> cleans, converts to chat JSONL, splits, and writes a report

Supported:
  records   JSONL / NDJSON, JSON, YAML, CSV, TSV, Excel (.xlsx), Parquet, Feather / Arrow, XML, SQLite
            with any Q&A or chat structure (columns, chat "messages", multi-turn, ShareGPT, Alpaca,
            prompt/completion), including nested JSON such as TAT-QA, FinQA or SQuAD: the questions are
            found inside and the tables and text next to them become the context
  documents PDF, Word (.docx), TXT, Markdown, HTML (its biggest table is read as data; otherwise its text):
            FAQ pairs are read as Q&A, other documents become raw text for domain-language training
  archives  .zip, .tar, .tar.gz / .tgz, .tar.bz2, .tar.xz, .gz, .bz2, .xz: unpacked safely, and the data
            files inside are read (files with the same layout are combined)
Text files in any common encoding (UTF-8, UTF-16 with or without a BOM, UTF-32, Windows-1252) are read.
"""
import csv
import io
import json
import random
import re
import shutil
import unicodedata
from collections import defaultdict
from pathlib import Path

TABLE_EXT = {".csv", ".tsv"}
LINES_EXT = {".jsonl", ".ndjson"}
TREE_EXT = {".json", ".yaml", ".yml"}  # may hold questions deep inside (nested JSON)
FRAME_EXT = {".xlsx", ".parquet", ".feather", ".arrow", ".xml"}
DB_EXT = {".sqlite", ".sqlite3", ".db"}
RECORD_EXT = TABLE_EXT | LINES_EXT | TREE_EXT | FRAME_EXT | DB_EXT
DOC_EXT = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}
ARCHIVE_EXT = (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tbz2", ".txz", ".zip", ".tar", ".gz", ".bz2", ".xz")
TAR_EXT = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")
SUPPORTED = RECORD_EXT | DOC_EXT | {".zip", ".tar", ".gz", ".tgz", ".bz2", ".tbz2", ".xz", ".txz"}
SUPPORTED_TEXT = ("JSONL, JSON, YAML, CSV, TSV, Excel (.xlsx), Parquet, Feather/Arrow, XML, SQLite, PDF, Word (.docx), "
                  "TXT, Markdown, HTML, or a .zip / .tar / .gz archive of these")

# archive safety: nothing is written outside the unpack folder, links are skipped, and size and file count are capped
MAX_UNPACKED_BYTES = 2 * 1024 ** 3
MAX_UNPACKED_FILES = 2000
MAX_DB_ROWS = 500_000

SYNONYMS = {
    "question": ["question", "questions", "query", "prompt", "input", "instruction", "q", "ques", "user", "sawaal", "sawal"],
    "answer": ["answer", "answers", "response", "output", "completion", "reply", "a", "ans", "assistant", "jawab", "jawaab"],
    "context": ["context", "passage", "source", "document", "evidence", "reference"],
    "group": ["ticker", "company", "group", "category", "client", "customer", "organisation", "organization"],
    "system": ["system", "system_prompt"],
}
PLACEHOLDERS = {"n/a", "na", "none", "null", "nan", "-", "--", "?", "tbd", "todo", "#n/a", "#value!", "#ref!",
                "undefined", "lorem ipsum", "nil"}
PII_PATTERNS = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "PHONE": re.compile(r"(?<![\d.,$])(?:\+\d{1,3}[\s-]?)?\d{5}[\s-]?\d{5}(?!\d|[.,]\d)"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
}
NUM = re.compile(r"\d[\d,]*\.?\d*")
MAX_CHARS = 8000


# ------------------------------------------------------------------ reading

_BOMS = ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe\x00\x00", "utf-32"), (b"\x00\x00\xfe\xff", "utf-32"),
         (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16"))
_CODEC_NAME = {"utf-8-sig": "utf-8", "cp1252": "windows-1252"}


def _guess_codec(head, whole=True):
    """Codec to read bytes with: byte-order marks first, then UTF-16 without a mark, UTF-8, Windows-1252 last.
    whole=False: head is only the start of a file, so a character cut at its end does not count against UTF-8."""
    for bom, codec in _BOMS:
        if head.startswith(bom):
            return codec
    sample = head[:4000]
    if len(sample) >= 8:  # UTF-16 without a mark: every other byte is zero for Latin text
        odd, even, half = sample[1::2].count(0), sample[0::2].count(0), len(sample) / 2
        if odd > half * 0.6 and even < half * 0.1:
            return "utf-16-le"
        if even > half * 0.6 and odd < half * 0.1:
            return "utf-16-be"
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as e:
        if whole or e.start < len(head) - 4:
            return "cp1252"
    return "utf-8"


def decode_bytes(raw):
    """(text, encoding name) for a whole file's bytes."""
    codec = _guess_codec(raw)
    return raw.decode(codec, errors="replace"), _CODEC_NAME.get(codec, codec)


def read_text(path):
    return decode_bytes(Path(path).read_bytes())[0]


MAX_TABLE_ROWS = 200_000  # rows read from one table file; bigger files are cut and the report says so
csv.field_size_limit(16 * 1024 * 1024)


def _sniff_delimiter(sample):
    """The delimiter of a table saved as .txt (tab, | or ;), or None when the text is not a table.
    Commas are not tried: ordinary sentences have them too."""
    lines = [l for l in sample.splitlines() if l.strip()][:40]
    if len(lines) < 3:
        return None
    lines = lines[:-1]  # the last line of a sample may be cut
    for d in ("\t", "|", ";"):
        counts = [l.count(d) for l in lines]
        header = [c.strip() for c in lines[0].split(d)]
        if (counts[0] >= 1 and sum(c == counts[0] for c in counts) >= 0.9 * len(counts)
                and all(len(c) <= 60 for c in header)):  # column names are short
            return d
    return None


def _read_delimited(path, delimiter=None):
    """A CSV / TSV / delimited .txt file, streamed: only the first MAX_TABLE_ROWS rows are kept in memory."""
    import itertools
    with open(path, "rb") as f:
        codec = _guess_codec(f.read(65536), whole=False)
    with open(path, encoding=codec, errors="replace", newline="") as f:
        sample = f.read(20000)
        f.seek(0)
        if delimiter is None:
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = "\t" if Path(path).suffix.lower() == ".tsv" else ","
        reader = csv.DictReader(f, delimiter=delimiter)
        rows = list(itertools.islice(reader, MAX_TABLE_ROWS))
        cut = next(reader, None) is not None
    notes = {"encoding": _CODEC_NAME.get(codec, codec)}
    if cut:
        notes["rows_read_limit"] = MAX_TABLE_ROWS
    return rows, notes


def archive_suffix(path):
    name = Path(path).name.lower()
    return next((s for s in ARCHIVE_EXT if name.endswith(s)), None)


def is_supported(name):
    return archive_suffix(name) is not None or Path(name).suffix.lower() in SUPPORTED


# ---- archives

class UnpackError(ValueError):
    pass


def _safe_rel(name):
    """Archive member name -> a safe relative path, or None to skip it (absolute paths, '..', drive letters,
    hidden files and Mac metadata folders are never written)."""
    if not name or name.startswith(("/", "\\")):
        return None
    parts = [p for p in re.split(r"[\\/]+", name) if p not in ("", ".")]
    if not parts or ".." in parts or re.match(r"^[A-Za-z]:", parts[0]):
        return None
    if parts[0] == "__MACOSX" or any(p.startswith(".") for p in parts):
        return None
    return Path(*[re.sub(r"[^\w.\- ]", "_", p) for p in parts])


def _copy_capped(src, dst, budget):
    """Stream one member to disk, counting the real bytes (the sizes an archive declares can lie: 'zip bombs')."""
    budget["files"] -= 1
    if budget["files"] < 0:
        raise UnpackError(f"The archive has more than {MAX_UNPACKED_FILES} files.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(dst, "wb") as out:
        while chunk := src.read(1 << 20):
            written += len(chunk)
            if written > budget["bytes"]:
                raise UnpackError(f"The archive unpacks to more than {MAX_UNPACKED_BYTES // 1024 ** 3} GB. "
                                  "It is too large, or it is a 'zip bomb'.")
            out.write(chunk)
    budget["bytes"] -= written


def unpack(path, dest, depth=0, budget=None):
    """Safely unpack an archive into dest and return the data files inside (an archive inside is unpacked once more)."""
    import tarfile
    path, dest = Path(path), Path(dest)
    budget = budget if budget is not None else {"bytes": MAX_UNPACKED_BYTES, "files": MAX_UNPACKED_FILES}
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    kind = archive_suffix(path)

    def target(rel):
        t = (dest / rel).resolve() if rel else None
        return t if t is not None and root in t.parents else None  # never outside dest ("zip slip")

    written = []
    if kind == ".zip":
        import zipfile
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                is_link = (info.external_attr >> 16) & 0o170000 == 0o120000
                t = None if info.is_dir() or is_link else target(_safe_rel(info.filename))
                if t is not None:
                    with z.open(info) as src:
                        _copy_capped(src, t, budget)
                    written.append(t)
    elif kind in TAR_EXT or (kind in (".gz", ".bz2", ".xz") and tarfile.is_tarfile(path)):
        with tarfile.open(path, "r:*") as tar:
            for m in tar:  # read member by member: only regular files, no links or devices
                t = target(_safe_rel(m.name)) if m.isfile() else None
                src = tar.extractfile(m) if t is not None else None
                if src is not None:
                    with src:
                        _copy_capped(src, t, budget)
                    written.append(t)
    elif kind in (".gz", ".bz2", ".xz"):  # one compressed file, e.g. data.csv.gz
        import bz2
        import gzip
        import lzma
        opener = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}[kind]
        t = target(_safe_rel(path.name[: -len(kind)]) or Path("data"))
        with opener(path, "rb") as src:
            _copy_capped(src, t, budget)
        written.append(t)
    else:
        raise UnpackError(f"{path.name} is not an archive this tool can open.")

    files = []
    for f in written:
        if archive_suffix(f):
            if depth < 1:
                files += unpack(f, f.with_name(f.name + "_unpacked"), depth + 1, budget)
        elif f.suffix.lower() in RECORD_EXT | DOC_EXT:
            files.append(f)
    return sorted(files)


# ---- nested JSON: find the questions inside and use the text and tables next to them as context

QKEYS = ("question", "query", "ques", "q")
AKEYS = ("answer", "answers", "exe_ans", "ans", "a", "response", "output", "label", "target")
META_TOKENS = {"id", "uid", "uuid", "idx", "index", "order", "filename", "file", "path", "url", "link", "program",
               "derivation", "gold", "step", "steps", "rel", "req", "scale", "ann", "annotation", "explanation",
               "version", "score", "ind", "retrieved", "tfidftopn", "hash", "checksum"}
META_KEYS = {"model_input", "answer_type", "answer_from", "answer_start"}


def _is_meta(k):
    k = str(k).lower()
    return k in META_KEYS or bool(set(re.split(r"[^a-z0-9]+", k)) & META_TOKENS)


def _qa_keys(d):
    q = next((k for k in QKEYS if isinstance(d.get(k), str) and d[k].strip()), None)
    a = next((k for k in AKEYS if k in d and d[k] not in (None, "", [], {})), None)
    return q, a


def _find_qa(node, ancestors, out):
    """Collect (qa_dict, question_key, answer_key, ancestors); ancestors = [(dict, key followed to get here)]."""
    if isinstance(node, dict):
        q, a = _qa_keys(node)
        if q and a:
            out.append((node, q, a, ancestors))
            return
        for k, v in node.items():
            if isinstance(v, (dict, list)):
                _find_qa(v, ancestors + [(node, k)], out)
    elif isinstance(node, list):
        for x in node:
            if isinstance(x, (dict, list)):
                _find_qa(x, ancestors, out)


def _has_qa(node, depth=0):
    if depth > 6:
        return False
    if isinstance(node, dict):
        q, a = _qa_keys(node)
        return bool(q and a) or any(_has_qa(v, depth + 1) for v in node.values() if isinstance(v, (dict, list)))
    if isinstance(node, list):
        return any(_has_qa(x, depth + 1) for x in node if isinstance(x, (dict, list)))
    return False


def _is_table(v):
    return (isinstance(v, list) and len(v) >= 2 and all(isinstance(r, list) for r in v)
            and all(not isinstance(c, (dict, list)) for r in v for c in r))


def _parts(v, depth=0):
    """Readable content of one value -> [("table" | "text", text)]; ids, scores and other metadata are left out."""
    if isinstance(v, str):
        s = v.strip()
        return [("text", s)] if len(s) >= 20 else []  # short strings are labels or ids
    if _is_table(v):
        return [("table", "\n".join(" | ".join(str(c).strip() for c in row) for row in v))]
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
        s = "\n".join(x.strip() for x in v if x.strip())
        return [("text", s)] if len(s) >= 20 else []
    out = []
    if depth < 3:
        if isinstance(v, list):
            for x in v:
                out += _parts(x, depth + 1)
        elif isinstance(v, dict):
            for k, x in v.items():
                if not _is_meta(k):
                    out += _parts(x, depth + 1)
    return out


def _context(ancestors):
    blocks = []
    for anc, taken in reversed(ancestors):  # the nearest level first
        has_table = False
        for k, v in anc.items():
            if k == taken or _is_meta(k) or str(k).lower() in QKEYS + AKEYS:
                continue
            if isinstance(v, (dict, list)) and _has_qa(v):  # other questions and answers are not context
                continue
            for kind, text in _parts(v):
                if kind == "table":
                    if has_table:  # e.g. FinQA keeps the same table twice (original and tokenised)
                        continue
                    has_table = True
                blocks.append(text)
    return "\n\n".join(blocks)


def _fmt_value(x):
    if isinstance(x, float):
        return format(x, ".10g")
    return str(x).strip()


def _answer_text(node, akey):
    v = node[akey]
    if isinstance(v, list):
        if v and all(isinstance(x, dict) for x in v):  # SQuAD-style [{"text": ...}]: alternatives, take the first
            v = next((str(x.get("text") or x.get("answer") or "").strip() for x in v if x.get("text") or x.get("answer")), "")
        else:  # several spans together form the answer
            v = ", ".join(_fmt_value(x) for x in v if str(x).strip())
    elif isinstance(v, dict):
        v = str(v.get("text") or v.get("answer") or "").strip()
    else:
        v = _fmt_value(v)
    scale = str(node.get("scale") or node.get("unit") or "").strip()
    if scale and v and re.search(r"\d", v) and scale.lower() not in v.lower():
        v = f"{v}%" if scale.lower() in ("percent", "percentage", "%") else f"{v} {scale}"
    return v


def records_from_tree(data):
    """JSON / YAML data -> (records, structure_hint). Questions found nested inside become
    {question, answer, context} records; otherwise the list of records itself is returned."""
    found = []
    _find_qa(data, [], found)
    if found and any(anc for *_, anc in found):
        cache, records = {}, []
        for node, q, a, anc in found:
            ck = tuple((id(d), k) for d, k in anc)
            if ck not in cache:
                cache[ck] = _context(anc)
            records.append({"question": node[q].strip(), "answer": _answer_text(node, a), "context": cache[ck]})
        return records, "nested"
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    return (data if isinstance(data, list) else [data]), None


# ---- one file

def _frame_records(df):
    import pandas as pd
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join(str(p) for p in c if str(p) != "nan").strip() for c in df.columns]
    df.columns = [str(c) for c in df.columns]
    return [{k: ("" if v is None else v) for k, v in r.items()} for r in df.fillna("").to_dict("records")]


def _read_sqlite(path):
    import sqlite3
    import pandas as pd
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)  # read-only
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        if not tables:
            raise ValueError("The database has no tables.")
        quote = lambda t: '"' + t.replace('"', '""') + '"'  # noqa: E731
        rank = {t: (len(con.execute(f"SELECT * FROM {quote(t)} LIMIT 0").description or []) >= 2,
                    con.execute(f"SELECT COUNT(*) FROM {quote(t)}").fetchone()[0]) for t in tables}
        best = max(tables, key=lambda t: rank[t])  # tables with 2+ columns first, then the most rows
        df = pd.read_sql_query(f"SELECT * FROM {quote(best)} LIMIT {MAX_DB_ROWS}", con)
    finally:
        con.close()
    return _frame_records(df), {"table_used": best, "other_tables": [t for t in tables if t != best]}


def _html(path):
    """HTML: its biggest table (5+ rows) is data; otherwise the page text is a document."""
    import pandas as pd
    text, enc = decode_bytes(Path(path).read_bytes())
    try:
        tables = [t for t in pd.read_html(io.StringIO(text)) if t.shape[1] >= 2 and len(t) >= 5]
    except (ValueError, ImportError):
        tables = []
    if tables:
        df = max(tables, key=lambda t: t.shape[0] * t.shape[1])
        return {"kind": "records", "records": _frame_records(df), "structure": "html_table",
                "notes": {"encoding": enc, "html_tables": len(tables)}}
    from lxml import html as lxml_html
    doc = lxml_html.document_fromstring(text)
    for bad in doc.xpath("//script|//style|//noscript"):
        bad.drop_tree()
    return {"kind": "document", "text": doc.text_content(), "pages": None, "notes": {"encoding": enc}}


def _load_one(path):
    """One data file -> {"kind": "records", "records", "structure"?, "notes"} or {"kind": "document", "text", "pages", "notes"}."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".html", ".htm"):
        return _html(path)
    if ext in DOC_EXT:
        if ext in (".pdf", ".docx"):
            text, pages = extract_document(path)
            return {"kind": "document", "text": text, "pages": pages, "notes": {}}
        with open(path, "rb") as f:
            head = f.read(65536)
        head_text = head.decode(_guess_codec(head, whole=False), errors="replace")
        first = head_text.lstrip().split("\n", 1)[0]
        if ext == ".txt" and first.startswith("{"):  # JSON Lines saved as .txt
            try:
                json.loads(first)
                text, enc = decode_bytes(path.read_bytes())
                records, hint = records_from_tree([json.loads(l) for l in text.splitlines() if l.strip()])
                return {"kind": "records", "records": records, "structure": hint, "notes": {"encoding": enc}}
            except json.JSONDecodeError:
                pass
        delimiter = _sniff_delimiter(head_text) if ext == ".txt" else None
        if delimiter:  # a table saved as .txt (e.g. tab-separated exports)
            records, notes = _read_delimited(path, delimiter)
            return {"kind": "records", "records": records, "notes": notes}
        text, enc = decode_bytes(path.read_bytes())
        return {"kind": "document", "text": text, "pages": None, "notes": {"encoding": enc}}

    import pandas as pd
    notes = {}
    if ext in DB_EXT:
        records, notes = _read_sqlite(path)
        return {"kind": "records", "records": records, "structure": "sqlite", "notes": notes}
    if ext in FRAME_EXT:
        if ext == ".xlsx":
            df = pd.read_excel(path)
        elif ext == ".parquet":
            df = pd.read_parquet(path)
        elif ext == ".xml":
            df = pd.read_xml(path, parser="etree")  # the standard-library parser: no external entities are fetched
        else:  # .feather / .arrow: Arrow file format, or the Arrow stream format
            try:
                df = pd.read_feather(path)
            except Exception:
                import pyarrow.ipc as ipc
                with open(path, "rb") as f:
                    df = ipc.open_stream(f).read_all().to_pandas()
        return {"kind": "records", "records": _frame_records(df), "notes": notes}

    if ext in TABLE_EXT:
        records, notes = _read_delimited(path)
        return {"kind": "records", "records": records, "notes": notes}
    text, enc = decode_bytes(path.read_bytes())
    notes["encoding"] = enc
    if ext in LINES_EXT:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif ext == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:  # JSON Lines saved as .json
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:  # .yaml / .yml
        import yaml
        data = yaml.safe_load(text)  # safe_load: plain data only, never code
    records, hint = records_from_tree(data)
    return {"kind": "records", "records": records, "structure": hint, "notes": notes}


def load(path):
    """Any supported file or archive -> records or a document, with notes on what was read."""
    path = Path(path)
    if not archive_suffix(path):
        return _load_one(path)
    cache = path.parent / "_unpacked"
    done = cache / ".complete"
    if not done.exists():  # unpack once; prepare() reuses it
        shutil.rmtree(cache, ignore_errors=True)
        try:
            unpack(path, cache)
        except Exception:
            shutil.rmtree(cache, ignore_errors=True)
            raise
        done.write_text("ok", encoding="utf-8")
    files = sorted(p for p in cache.rglob("*") if p.is_file() and not p.name.startswith(".")
                   and not archive_suffix(p) and p.suffix.lower() in RECORD_EXT | DOC_EXT)
    if not files:
        raise ValueError("The archive has no data files inside (" + SUPPORTED_TEXT + ").")
    rel = lambda p: p.relative_to(cache).as_posix()  # noqa: E731

    # SEC Financial Statement Data Sets (sub.txt + num.txt + pre.txt): no questions inside, so they are
    # generated from each company's statements. num.txt is large, so the result is kept for the next call.
    import qa_generate
    sec_dir = next((f.parent for f in files if f.name.lower() == "num.txt" and qa_generate.is_sec_folder(f.parent)), None)
    if sec_dir is not None:
        saved = cache / ".sec_qa.jsonl"
        if saved.exists():
            records = [json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            records = qa_generate.sec_qa(sec_dir)
            _write(saved, records)
        if not records:
            raise ValueError("SEC data was recognised, but no income statement or balance sheet could be built from it.")
        used = {"sub.txt", "num.txt", "pre.txt"}
        return {"kind": "records", "records": records, "structure": "sec",
                "notes": {"sec_companies": len({r["group"] for r in records}),
                          "archive_files_used": sorted(rel(f) for f in files if f.parent == sec_dir and f.name.lower() in used),
                          "archive_files_skipped": [f"{rel(f)} (not needed)" for f in files
                                                    if not (f.parent == sec_dir and f.name.lower() in used)]}}
    loaded, skipped = [], []
    for f in files:
        try:
            loaded.append((f, _load_one(f)))
        except Exception as exc:
            skipped.append(f"{rel(f)} (could not be read: {str(exc)[:120]})")
    recs = [(f, d) for f, d in loaded if d["kind"] == "records" and d["records"]]
    if recs:  # combine the files that share the most common layout
        groups = defaultdict(list)
        for f, d in recs:
            first = d["records"][0]
            sig = (detect_structure(first), tuple(sorted(flatten(first).keys())) if isinstance(first, dict) else ())
            groups[sig].append((f, d))
        best = max(groups.values(), key=lambda g: sum(len(d["records"]) for _, d in g))
        skipped += [f"{rel(f)} (a different layout)" for g in groups.values() if g is not best for f, _ in g]
        skipped += [f"{rel(f)} (a document, not data)" for f, d in loaded if d["kind"] == "document"]
        notes = {"archive_files_used": [rel(f) for f, _ in best], "archive_files_skipped": skipped}
        return {"kind": "records", "records": [r for _, d in best for r in d["records"]],
                "structure": best[0][1].get("structure"), "notes": notes}
    docs = [(f, d) for f, d in loaded if d["kind"] == "document"]
    if not docs:
        raise ValueError("No data could be read from the archive. " + "; ".join(skipped)[:300])
    return {"kind": "document", "text": "\n\n".join(d["text"] for _, d in docs),
            "pages": sum(d["pages"] or 0 for _, d in docs) or None,
            "notes": {"archive_files_used": [rel(f) for f, _ in docs], "archive_files_skipped": skipped}}


def read_records(path):
    """Records of a data file (kept for compatibility)."""
    src = load(path)
    return src["records"] if src["kind"] == "records" else []


def extract_document(path):
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages), len(reader.pages)
    if ext == ".docx":
        import docx
        doc = docx.Document(str(path))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts), None
    return read_text(path), None


# ------------------------------------------------------------------ structure detection

def flatten(rec, prefix=""):
    out = {}
    for k, v in (rec or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def detect_structure(rec):
    if not isinstance(rec, dict):
        return "unknown"
    if isinstance(rec.get("messages"), list):
        return "chat"
    if isinstance(rec.get("conversations"), list):
        return "sharegpt"
    if "chosen" in rec and "rejected" in rec:
        return "preference"
    if "instruction" in rec and "output" in rec:
        return "alpaca"
    if "prompt" in rec and "completion" in rec:
        return "prompt_completion"
    if "text" in rec and len(rec) == 1:
        return "text"
    return "columns"


STRUCTURE_LABELS = {
    "chat": "Chat format (messages)", "sharegpt": "ShareGPT conversations", "alpaca": "Alpaca (instruction / input / output)",
    "prompt_completion": "Prompt / completion", "preference": "Preference data (prompt / chosen / rejected)",
    "text": "Plain text records", "columns": "Table with columns", "faq": "Document with questions and answers (FAQ)",
    "document": "Document (plain text)", "unknown": "Unknown",
    "nested": "Nested JSON: questions found inside, with the text and tables next to them as context",
    "sqlite": "SQLite database table", "html_table": "Table from a web page (HTML)",
    "sec": "SEC financial statement data: questions generated from each company's income statement and balance sheet",
    "generated": "Questions generated from the table (each row is asked about, with nearby rows as context)",
}


def guess_mapping(columns):
    def norm(c):
        return c.lower().strip().replace(" ", "_")
    mapping = {}
    for exact in (True, False):  # first exact names, then any word inside the name ("source_text" -> context)
        for field, names in SYNONYMS.items():
            if field in mapping:
                continue
            for c in columns:
                last = norm(c).split(".")[-1]
                tokens = set(re.split(r"[^a-z0-9]+", last)) - {""}
                hit = (norm(c) in names or last in names) if exact else bool(tokens & {n for n in names if len(n) > 2})
                if hit and c not in mapping.values():
                    mapping[field] = c
                    break
    confident = bool(mapping.get("question") and mapping.get("answer"))
    return mapping, confident


def get_path(rec, path):
    if not path:
        return ""
    if path in rec:
        return rec[path]
    cur = rec
    for part in path.split("."):
        cur = cur.get(part, "") if isinstance(cur, dict) else ""
    return cur


ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
        "model": "assistant", "system": "system"}


def to_item(rec, structure, mapping):
    """One input record -> {question, answer, context, group, system, messages?}."""
    item = {"question": "", "answer": "", "context": "", "group": "", "system": "", "messages": None}
    if structure in ("chat", "sharegpt"):
        if structure == "chat":
            msgs = [{"role": ROLE.get(m.get("role"), "user"), "content": str(m.get("content", ""))} for m in rec["messages"]]
        else:
            msgs = [{"role": ROLE.get(t.get("from"), "user"), "content": str(t.get("value", ""))} for t in rec["conversations"]]
        item["system"] = next((m["content"] for m in msgs if m["role"] == "system"), "")
        item["question"] = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
        item["answer"] = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
        turns = [m for m in msgs if m["role"] != "system"]
        if len(turns) > 2:
            item["messages"] = turns  # keep multi-turn conversations whole
    elif structure == "alpaca":
        extra = str(rec.get("input") or "").strip()
        item["question"] = str(rec["instruction"]) + (("\n\n" + extra) if extra else "")
        item["answer"] = str(rec["output"])
    elif structure == "prompt_completion":
        item["question"], item["answer"] = str(rec["prompt"]), str(rec["completion"])
    elif structure == "preference":
        item["question"], item["answer"] = str(rec["prompt"]), str(rec["chosen"])
    else:
        item["question"] = get_path(rec, mapping.get("question"))
        item["answer"] = get_path(rec, mapping.get("answer"))
    for field in ("context", "group", "system"):
        if mapping.get(field) and not item[field]:
            item[field] = get_path(rec, mapping[field])
    return item


# ------------------------------------------------------------------ cleaning helpers

def fix_text(s):
    s = "" if s is None else str(s)
    if any(m in s for m in ("â€", "Ã", "Â")):
        try:
            s = s.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = "".join(c for c in s if c in "\n\t" or unicodedata.category(c)[0] != "C")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def key(s):
    return re.sub(r"[^a-z0-9%$.ऀ-ॿ]+", " ", (s or "").lower()).strip()


def qkey(it):
    """What counts as 'the same question': the whole conversation before the last answer, for multi-turn data."""
    if it.get("messages"):
        return key(" | ".join(m["content"] for m in it["messages"][:-1]))
    return key(it["question"])


def numbers(s):
    return {n.replace(",", "").rstrip(".") for n in NUM.findall(s or "")}


def mask_pii(text, counts):
    for label, pat in PII_PATTERNS.items():
        text, n = pat.subn(f"[{label}]", text)
        counts[f"masked_{label.lower()}"] += n
    return text


def p95(values):
    if not values:
        return 0
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * 0.95))]


# ------------------------------------------------------------------ documents

FAQ_BLOCK = re.compile(
    r"(?:^|\n)\s*(?:Q|Ques|Question|प्रश्न)\s*[\d]*\s*[:.)\-]\s*(.+?)\s*\n+\s*(?:A|Ans|Answer|उत्तर)\s*[:.)\-]\s*(.+?)"
    r"(?=\n\s*(?:Q|Ques|Question|प्रश्न)\s*[\d]*\s*[:.)\-]|\Z)", re.S | re.I)


def find_faq_pairs(text):
    pairs = [(q.strip(), a.strip()) for q, a in FAQ_BLOCK.findall(text)]
    if len(pairs) >= 2:
        return pairs
    pairs, q, ans = [], None, []
    for line in text.splitlines():
        s = line.strip()
        if s.endswith("?") and 8 <= len(s) <= 250:
            if q and ans:
                pairs.append((q, " ".join(ans)))
            q, ans = s, []
        elif s and q:
            ans.append(s)
    if q and ans:
        pairs.append((q, " ".join(ans)))
    return pairs if len(pairs) >= 2 else []


def chunk_text(text, max_chars=1500):
    """Split into pieces of up to max_chars, cutting only between paragraphs or sentences."""
    pieces = []
    for p in (p.strip() for p in re.split(r"\n+", text)):
        if not p:
            continue
        if len(p) <= max_chars:
            pieces.append(p)
            continue
        for s in re.split(r"(?<=[.!?।])\s+", p):  # long paragraph: cut at sentence ends
            while len(s) > max_chars:
                pieces.append(s[:max_chars])
                s = s[max_chars:]
            if s:
                pieces.append(s)
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) + 1 > max_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = (cur + "\n" + p).strip()
    if cur:
        chunks.append(cur)
    return [c for c in chunks if len(c) >= 40]


# ------------------------------------------------------------------ inspect

def inspect(path):
    path = Path(path)
    if not is_supported(path.name):
        raise ValueError(f"Unsupported file type {path.suffix or path.name}. Use {SUPPORTED_TEXT}.")
    src = load(path)
    if src["kind"] == "document":
        text = fix_text(src["text"])
        if len(text) < 50:
            raise ValueError("No readable text was found. If this is a scanned PDF, it needs OCR, which is not supported yet.")
        pairs = find_faq_pairs(text)
        return {"kind": "document", "structure": "faq" if pairs else "document",
                "structure_label": STRUCTURE_LABELS["faq" if pairs else "document"],
                "pages": src["pages"], "chars": len(text), "faq_pairs": len(pairs), "chunks": len(chunk_text(text)),
                "columns": [], "mapping": {}, "confident": True,
                "preview": [{"question": q, "answer": a} for q, a in pairs[:3]] or [{"text": text[:400]}],
                **src["notes"]}
    info = dict(_inspect_records(src["records"], src.get("structure")), **src["notes"])
    # a table without question/answer columns can have its questions generated (prepare(..., generate=True))
    info["can_generate"] = not info["confident"] and info["structure"] == "columns" and len(info["columns"]) >= 2
    return info


def _inspect_records(records, hint=None):
    records = [r for r in records if isinstance(r, dict)]
    if not records:
        raise ValueError("The file has no rows.")
    structure = detect_structure(records[0])
    columns = list(flatten(records[0]).keys())
    mapping, confident = guess_mapping(columns)
    if structure != "columns":
        confident = structure != "text"
        mapping = {k: v for k, v in mapping.items() if k in ("context", "group", "system")}
    preview = []
    for r in records[:3]:
        flat = flatten(r)
        preview.append({k: (str(v)[:200]) for k, v in list(flat.items())[:8]})
    label = STRUCTURE_LABELS.get(hint) if hint and structure == "columns" else None
    return {"kind": "records", "structure": structure,
            "structure_label": label or STRUCTURE_LABELS.get(structure, structure),
            "rows": len(records), "columns": columns, "mapping": mapping, "confident": confident, "preview": preview}


# ------------------------------------------------------------------ prepare

def prepare(path, out_dir, mapping=None, val_pct=10, test_pct=10, seed=42, generate=False):
    """Clean + convert + split. Returns (meta_fields, report). Writes train/val/test.jsonl and excluded.jsonl.
    generate=True: the table has no questions, so lookup questions are generated from its rows first."""
    path, out_dir = Path(path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = defaultdict(int)
    src = load(path)
    hint = src.get("structure")

    # ---- documents
    if src["kind"] == "document":
        text, pages = fix_text(src["text"]), src["pages"]
        pairs = find_faq_pairs(text)
        if not pairs:
            chunks = [mask_pii(c, report) for c in chunk_text(text)]
            if len(chunks) < 2:
                raise ValueError("The document is too short to train on.")
            rng = random.Random(seed)
            placed = list(enumerate(chunks))  # 'i' keeps each piece's place in the document (docfacts.ordered)
            rng.shuffle(placed)
            n_val = max(1, round(len(placed) * val_pct / 100))
            val, train = placed[:n_val], placed[n_val:]
            for name, part in (("train", train), ("val", val), ("test", [])):
                _write(out_dir / f"{name}.jsonl", [{"text": c, "i": i} for i, c in part])
            _write(out_dir / "excluded.jsonl", [])
            report.update(rows_in=len(chunks), kept=len(chunks), pages=pages or 0, chars=len(text))
            lengths = [len(c) for c in chunks]
            return {"kind": "text", "structure": "document", "counts": {"train": len(train), "val": len(val), "test": 0},
                    "avg_chars": round(sum(lengths) / len(lengths)), "p95_chars": p95(lengths),
                    "has_context": False, "has_group": False}, dict(report)
        records = [{"question": q, "answer": a} for q, a in pairs]
        structure, mapping = "faq", {"question": "question", "answer": "answer"}
    else:
        records = [r for r in src["records"] if isinstance(r, dict)]
        if generate:
            import qa_generate
            records = qa_generate.table_qa(records)
            if not records:
                raise ValueError("No questions could be generated: the table needs a name column and at least one other column.")
            hint, mapping = "generated", {"question": "question", "answer": "answer", "context": "context"}
        structure = detect_structure(records[0]) if records else "unknown"
        if mapping is None:
            mapping, _ = guess_mapping(list(flatten(records[0]).keys())) if records else ({}, False)
        if structure == "text":
            raise ValueError("These records only have plain text. Upload question-answer data, or a document.")

    mapping = mapping or {}
    report["rows_in"] = len(records)
    kept, excluded, seen = [], [], set()

    for i, rec in enumerate(records, 1):
        it = to_item(rec, structure if structure != "faq" else "columns", mapping)
        for f in ("question", "answer", "context", "group", "system"):
            it[f] = fix_text(it[f])
        if it["messages"]:
            it["messages"] = [{"role": m["role"], "content": fix_text(m["content"])} for m in it["messages"]]
        q, a, ctx, grp = it["question"], it["answer"], it["context"], it["group"]
        row = {"row": i, "question": q[:300], "answer": a[:300]}

        if len(q) < 3 or not a or q.lower() in PLACEHOLDERS or a.lower() in PLACEHOLDERS:
            report["removed_empty_or_placeholder"] += 1
            continue
        if key(a) == key(q):
            report["removed_answer_equals_question"] += 1
            continue
        if len(q) + len(a) + len(ctx) > MAX_CHARS:
            excluded.append(dict(row, reason="Too long"))
            report["excluded_too_long"] += 1
            continue
        for f in ("question", "answer", "context"):
            it[f] = mask_pii(it[f], report)
        if it["messages"]:
            for m in it["messages"]:
                m["content"] = mask_pii(m["content"], report)
        # the same question about a different passage is a different example, so the context is part of the key
        it["qkey"] = (qkey(it), grp.lower(), key(it["context"])[:500])
        k = it["qkey"] + (key(it["answer"]),)
        if k in seen:
            report["removed_duplicates"] += 1
            continue
        seen.add(k)
        it["row"] = row
        calculated = isinstance(rec, dict) and bool(rec.get("_calculated"))  # generated answers say so explicitly
        it["num_mismatch"] = bool(it["context"] and not calculated and numbers(it["answer"]) - numbers(it["context"]))
        kept.append(it)

    # Answers copied from the context should only contain numbers that are in it. When most answers are
    # calculated from the context instead (FinQA, TAT-QA: 5829 - 5735 = 94), that check would remove them all,
    # so it is switched off and the report says so.
    with_ctx = [it for it in kept if it["context"]]
    mismatched = [it for it in with_ctx if it["num_mismatch"]]
    if with_ctx and len(mismatched) > 0.3 * len(with_ctx):
        report["number_check_off_calculated_answers"] = len(mismatched)
    else:
        for it in mismatched:
            excluded.append(dict(it["row"], reason="A number in the answer is not in the context"))
            report["excluded_number_mismatch"] += 1
        kept = [it for it in kept if not it["num_mismatch"]]

    answers_by_q = defaultdict(set)
    for it in kept:
        answers_by_q[it["qkey"]].add(key(it["answer"]))
    conflicts = {qk for qk, ans in answers_by_q.items() if len(ans) > 1}
    final = []
    for it in kept:
        if it["qkey"] in conflicts:
            excluded.append({"question": it["question"][:300], "answer": it["answer"][:300],
                             "reason": "The same question has different answers"})
            report["excluded_conflicts"] += 1
        else:
            final.append(it)
    if not final:
        raise ValueError("No usable rows were left after cleaning. Check that the file has questions and answers.")

    has_context = any(it["context"] for it in final)
    has_group = any(it["group"] for it in final)

    def to_chat(it):
        if it["messages"]:
            msgs = it["messages"]
        else:
            parts = []
            if it["group"]:
                parts.append(f"Company: {it['group']}")
            if it["context"]:
                parts.append(f"Context: {it['context']}")
            user = "\n".join(parts + [f"Question: {it['question']}"]) if parts else it["question"]
            msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": it["answer"]}]
        if it["system"]:
            msgs = [{"role": "system", "content": it["system"]}] + msgs
        return {"messages": msgs}

    rng = random.Random(seed)
    rng.shuffle(final)
    n_test = round(len(final) * test_pct / 100)
    n_val = round(len(final) * val_pct / 100)
    if len(final) >= 3:
        n_test, n_val = max(1, n_test), max(1, n_val)
    test, val, train = final[:n_test], final[n_test:n_test + n_val], final[n_test + n_val:]
    if not train:
        train, val, test = final, [], []
    for name, part in (("train", train), ("val", val), ("test", test)):
        _write(out_dir / f"{name}.jsonl", [to_chat(x) for x in part])
    _write(out_dir / "excluded.jsonl", excluded)

    lengths = [sum(len(m["content"]) for m in to_chat(x)["messages"]) for x in final]
    report["kept"] = len(final)
    report["excluded"] = len(excluded)
    report.update({k: v for k, v in src["notes"].items() if k in ("encoding", "table_used", "sec_companies", "rows_read_limit")})
    if generate:
        report["questions_generated"] = len(records)
    if src["notes"].get("archive_files_used"):
        report["archive_files_used"] = len(src["notes"]["archive_files_used"])
    return {"kind": "qa", "structure": hint if hint and structure == "columns" else structure,
            "counts": {"train": len(train), "val": len(val), "test": len(test)},
            "avg_chars": round(sum(lengths) / len(lengths)), "p95_chars": p95(lengths),
            "has_context": has_context, "has_group": has_group, "mapping": mapping}, dict(report)


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
