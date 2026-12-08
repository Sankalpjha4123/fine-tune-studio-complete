"""Extra questions per fact ("Remember the data" goal): before training, the base model writes more questions for
every row, so the fine-tuned model learns each fact in several wordings and answers it however it is asked.

Proven in the 30 Nov pilot (Qwen 2.5 7B, 10 companies of financial-qa-10K, fine-tuning only): questions asked in
new words were answered right 22% of the time with the original questions only, 82% with 5 extra questions per fact.

Per row (its question, answer, and the passage it comes from when the dataset has one):
  rewordings  the same question in other words; their answer is the row's own answer, so no new answer is written
  new facts   (only with a passage) questions about other facts in the passage, with answers taken from it
Checks: a new answer with a number that is not in the passage (or the row's answer) is dropped, and so are repeats
of a question already asked, so a made-up number never reaches the training data.

Prompts in the Studio's datasets look like "Company: X\nContext: ...\nQuestion: ..." (each part optional);
question_only() removes the context, so the model is trained (and tested) the way users ask: just the question.
"""
import json
import math
import re
import time

import dataprep

PART = re.compile(r"^(Company|Context|Question):\s?", re.M)


def split_prompt(text):
    """'Company: X\nContext: ...\nQuestion: ...' -> {'company', 'context', 'question'}; plain text is the question."""
    marks = list(PART.finditer(text or ""))
    if not marks or marks[0].start() != 0:
        return {"company": "", "context": "", "question": (text or "").strip()}
    parts = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        parts[m.group(1).lower()] = text[m.end():end].strip()
    return {"company": parts.get("company", ""), "context": parts.get("context", ""), "question": parts.get("question", "")}


def join_prompt(company, question):
    return f"Company: {company}\nQuestion: {question}" if company else question


def question_only(messages):
    """The same conversation with the context left out of the last user message."""
    out = [dict(m) for m in messages]
    for m in reversed(out[:-1]):
        if m["role"] == "user":
            p = split_prompt(m["content"])
            if p["context"]:
                m["content"] = join_prompt(p["company"], p["question"])
            break
    return out


def rows_from_chat(records):
    """Chat records -> rows the writer can use (question, answer, company, passage). Multi-turn chats are skipped."""
    rows = []
    for r in records:
        msgs = r.get("messages") or []
        users = [m for m in msgs if m["role"] == "user"]
        if len(users) != 1 or msgs[-1]["role"] != "assistant":
            continue
        p = split_prompt(users[0]["content"])
        if p["question"] and msgs[-1]["content"].strip():
            rows.append(dict(p, answer=msgs[-1]["content"].strip(),
                             system=next((m["content"] for m in msgs if m["role"] == "system"), "")))
    return rows


def split_count(n, has_passage):
    """n extra questions -> (rewordings, new facts): with a passage about 60/40 (5 -> 3 + 2), without one all rewordings."""
    if not has_passage:
        return n, 0
    rew = max(1, math.ceil(n * 0.6))
    return rew, n - rew


def build_prompt(row, n):
    rew, new = split_count(n, bool(row["context"]))
    lines = [f"Company: {row['company']}" if row["company"] else ""]
    if row["context"]:
        lines += ["Passage:", row["context"], ""]
    lines += [f"Question: {row['question']}", f"Answer: {row['answer']}", ""]
    task = [f"Write {rew} different ways to ask the same question (the answer stays the same)."]
    if new:
        task.append(f"Then write {new} new questions about other facts stated in the passage, each with its answer "
                    "taken only from the passage.")
    form = '{"rewordings": ["..."], "new": [{"q": "...", "a": "..."}]}' if new else '{"rewordings": ["..."]}'
    task.append("Each question must make sense on its own. Reply with JSON only, in this form: " + form)
    return "\n".join(l for l in lines if l is not None) + "\n" + " ".join(task)


LISTED = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*(.+\?)\s*$", re.M)


def json_values(text):
    """Every JSON list or object in a reply, in order. A reply can hold several: models often write one small list
    per line ('[{"q": ...}]\\n[{"q": ...}]'), which a single json.loads of the whole reply cannot read."""
    dec, out, i = json.JSONDecoder(), [], 0
    while True:
        starts = [p for p in (text.find("[", i), text.find("{", i)) if p >= 0]
        if not starts:
            return out
        s = min(starts)
        try:
            val, i = dec.raw_decode(text, s)
            out.append(val)
        except json.JSONDecodeError:
            i = s + 1


def _items(v):
    if isinstance(v, list):
        return v
    if isinstance(v, dict):
        if any(k in v for k in ("q", "question")):
            return [v]
        return list(v.get("rewordings", [])) + list(v.get("new", []))
    return []


def parse(text):
    """The reply -> (rewordings, [(question, answer)]). Asked for {"rewordings": [...], "new": [{"q", "a"}]}; also
    accepts JSON lists (strings = rewordings, {"q", "a"} or {"question", "answer"} = new), several JSON values in one
    reply, or, failing JSON, a numbered list of questions."""
    rew, new = [], []
    for v in json_values(text or ""):
        for i in _items(v):
            if isinstance(i, str) and i.strip():
                rew.append(i.strip())
            elif isinstance(i, dict):
                q = str(i.get("q") or i.get("question") or "").strip()
                if q:
                    new.append((q, str(i.get("a") or i.get("answer") or "").strip()))
    if rew or new:
        return rew, new
    return [m.group(1).strip() for m in LISTED.finditer(text or "")], []


def pairs_for(row, raw, asked):
    """Checked (question, answer) pairs from one reply. `asked` holds the questions already used (per company)."""
    rew, new = parse(raw)
    allowed = dataprep.numbers(row["context"]) | dataprep.numbers(row["answer"])
    kept, dropped = [], 0
    for q, a in [(q, row["answer"]) for q in rew] + new:
        k = (row["company"].lower(), dataprep.key(q))
        bad = (len(q) < 10 or not q.rstrip().endswith("?") or not a or len(a) > 800 or k in asked
               or dataprep.key(q) == dataprep.key(a) or (dataprep.numbers(a) - allowed))
        if bad:
            dropped += 1
            continue
        asked.add(k)
        kept.append((q, a))
    return kept, dropped


def to_chat(row, q, a):
    msgs = [{"role": "user", "content": join_prompt(row["company"], q)}, {"role": "assistant", "content": a}]
    return {"messages": ([{"role": "system", "content": row["system"]}] if row.get("system") else []) + msgs}


def write_extra(model, tokenizer, rows, n, out_path, on_progress=None, batch=8, protect=()):
    """Writes n extra questions per row with the model; resumes from out_path (one JSON line per row).
    protect: questions that must not be generated as-is (e.g. the held-out test questions).
    Returns (chat records, stats)."""
    import torch
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                g = json.loads(line)
                done[g["i"]] = g["raw"]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    todo = [i for i in range(len(rows)) if i not in done]
    t0, max_new = time.time(), min(1000, 120 + 90 * n)
    for b in range(0, len(todo), batch):
        idx = todo[b:b + batch]
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": build_prompt(rows[i], n)}], tokenize=False,
                                               add_generation_prompt=True) for i in idx]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        with open(out_path, "a", encoding="utf-8") as f:
            for i, ids in zip(idx, out):
                raw = tokenizer.decode(ids[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                done[i] = raw
                f.write(json.dumps({"i": i, "raw": raw}, ensure_ascii=False) + "\n")
        if on_progress:
            n_done = b + len(idx)
            on_progress(len(rows) - len(todo) + n_done, len(rows), (time.time() - t0) / n_done * (len(todo) - n_done))
    asked = {(c.lower(), dataprep.key(q)) for c, q in protect}
    asked |= {(r["company"].lower(), dataprep.key(r["question"])) for r in rows}  # never repeat an original question
    records, kept, dropped, unread, without = [], 0, 0, 0, []
    for i, row in enumerate(rows):
        pairs, d = pairs_for(row, done.get(i, ""), asked)
        if not pairs and d == 0:
            unread += 1
        if not pairs:
            without.append(i)
        kept, dropped = kept + len(pairs), dropped + d
        records += [to_chat(row, q, a) for q, a in pairs]
    return records, {"rows": len(rows), "kept": kept, "dropped": dropped, "unreadable": unread, "without_extra": without}


# ---------------------------------------------------------------- questions from a document
# A document (PDF, Word, text) is saved as plain-text passages. To teach question answering, the model writes
# question-answer pairs about the facts in each passage; they then become a normal Q&A dataset (the passage is the
# context), so the "Remember the data" goal can add its extra questions per fact on top.

BOILERPLATE = re.compile(r"(Retrieved|Archived from the original|ISBN|doi:|https?://|\bpp?\. \d)", re.I)
VAGUE = re.compile(r"\b(the|this|above|given) (passage|text|document|article|excerpt|paragraph)\b", re.I)


def useful_passage(text):
    """False for passages that are mostly references, links or table-of-contents noise."""
    words = len(text.split())
    return words >= 25 and len(BOILERPLATE.findall(text)) < 3


def doc_prompt(passage, n, doc_name=""):
    head = f"Document: {doc_name}\n" if doc_name else ""
    return (f"{head}Passage:\n{passage}\n\n"
            f"Write {n} question-answer pairs about different facts stated in this passage. "
            "Each question must make sense on its own: name who or what it is about (the event, team, company, "
            "person or place), never 'the passage' or 'this text', and end with a question mark. "
            "Each answer must be short and use only facts from the passage. "
            'Reply with JSON only, in this form: [{"q": "...", "a": "..."}]')


QA_LINES = re.compile(r"^\s*(?:\d+[.)]\s*)?Q(?:uestion)?\s*\d*\s*[:.]\s*(.+?\?)\s*\n\s*A(?:nswer)?\s*\d*\s*[:.]\s*(.+?)\s*$",
                      re.M | re.I)


SCORE = re.compile(r"(?<![\d.,])(\d{1,2})\s*[-–—]\s*(\d{1,2})(?![\d.,])")
NAME = re.compile(r"\b[^\W\d_][\w'’-]{2,}")
NOT_NAMES = {"the", "a", "an", "it", "he", "she", "they", "in", "on", "at", "by", "for", "yes", "no", "after", "before",
             "won", "lost", "draw", "and", "of", "with", "goal", "goals", "match", "game", "win", "his", "her", "their",
             "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
             "first", "second", "third", "fourth", "fifth", "once", "twice", "none", "zero", "about", "around", "over"}


def scores(text):
    """Score-like pairs ('1-4', '5–2') in a text, as (x, y) strings."""
    return set(SCORE.findall(text or ""))


def names(text):
    """Capitalised words (names of people, teams, places) in a text, lower-case, without a possessive 's."""
    out = set()
    for w in NAME.findall(text or ""):
        if w[0].isupper():
            w = re.sub(r"['’]s$", "", w).lower()
            if w not in NOT_NAMES:
                out.add(w)
    return out


def doc_pairs(passage, raw, asked, rewrite=None):
    """Checked (question, answer) pairs from one reply about one passage. `asked` holds question keys already used;
    `rewrite(question)` may first make a question clearer (see name_matches).
    Dropped: no '?', vague ('the passage'), repeats, and anything not backed by the passage: a number in the
    question or answer that the passage does not have, a score ('5–2') it does not have, or a name it does not mention."""
    _, pairs = parse(raw)
    if not pairs:  # not JSON: try "Q: ... / A: ..." lines
        pairs = [(m.group(1).strip(), m.group(2).strip()) for m in QA_LINES.finditer(raw)]
    # an answer the model ended with '?' is judged by the checks below like any other
    pairs = [((rewrite(q) if rewrite else q), re.sub(r"\s*\?+\s*$", "", a)) for q, a in pairs]
    allowed = dataprep.numbers(passage)
    have_scores = scores(passage)
    have_words = {re.sub(r"['’]s$", "", w) for w in re.findall(r"[\w'’-]+", (passage or "").lower())}
    kept, dropped = [], 0
    for q, a in pairs:
        k = dataprep.key(q)
        bad = (len(q) < 10 or not q.rstrip().endswith("?") or not a or len(a) > 400 or k in asked
               or k == dataprep.key(a) or VAGUE.search(q) or not specific(q)
               or (dataprep.numbers(a) - allowed)
               or (dataprep.numbers(q) - allowed)
               or any((x, y) not in have_scores and (y, x) not in have_scores for x, y in scores(a))
               or (names(a) - have_words))
        if bad:
            dropped += 1
            continue
        asked.add(k)
        kept.append((q, a))
    return kept, dropped


# ---- "Every fact": smaller parts of each passage, a question for every fact in each part, and score lines read
# directly. A dense passage (a page of match results, a table) holds dozens of facts; 5 questions per passage leave
# most of them out, and the model never learns a fact that has no question.

def _line_chunks(lines, size, overlap):
    parts = []
    for line in lines:
        parts += [line] if len(line) <= size else [s for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    out, cur = [], []
    for p in parts:
        if cur and sum(len(x) + 1 for x in cur) + len(p) > size and len(cur) > overlap:
            out.append("\n".join(cur))
            cur = cur[-overlap:] if overlap else []
        cur.append(p)
    if cur and (not out or cur != out[-1].split("\n")[-len(cur):]):
        out.append("\n".join(cur))
    return out


def chunks(passage, size=600, overlap=2):
    """The passage in parts of about `size` characters. When it is a list of dated entries (a line that is only a
    date, like 'July 6, 2026', starts each match), parts are cut only before such a line, so every entry stays whole
    in one part and its details (stadium, attendance) cannot be read as part of the next entry. Otherwise parts are
    cut at line ends and repeat the last `overlap` lines of the part before."""
    lines = [l.strip() for l in (passage or "").split("\n") if l.strip()]
    starts = [i for i, l in enumerate(lines) if DATE.fullmatch(l)]
    if len(starts) < 2:
        return _line_chunks(lines, size, overlap)
    blocks = [lines[:starts[0]]] if starts[0] else []
    blocks += [lines[s:e] for s, e in zip(starts, starts[1:] + [len(lines)])]
    out, cur = [], []
    for b in blocks:
        if cur and sum(len(x) + 1 for x in cur + b) > size:
            out.append("\n".join(cur))
            cur = []
        if sum(len(x) + 1 for x in b) > size * 1.5:  # one very long entry: cut it at line ends
            out += _line_chunks(b, size, overlap)
            continue
        cur += b
    if cur:
        out.append("\n".join(cur))
    return out


EVERY_FACT_CAP = 12


def doc_prompt_all(text, doc_name="", cap=EVERY_FACT_CAP):
    head = f"Document: {doc_name}\n" if doc_name else ""
    return (f"{head}Text:\n{text}\n\n"
            f"Write one question-answer pair for every fact stated in this text (names, numbers, dates, places, "
            f"results), at most {cap} pairs. "
            "Each question must make sense on its own, without the text: name who or what it is about (for a match, "
            "both teams; otherwise the event, company, person, place or date). Never write 'the text', 'this "
            "passage', 'the first match' or 'the second game'. End each question with a question mark. "
            "Each answer must be short, sure, and use only facts from this text. "
            'Reply with one JSON list only, in this form: [{"q": "...", "a": "..."}, {"q": "...", "a": "..."}]')


_W = r"[^\W\d_][^\W\d_'.&’-]*"
TEAM = rf"{_W}(?:[ -]{_W}){{0,4}}"
RESULT_FULL = re.compile(rf"({TEAM})\s+(\d{{1,2}})\s*[-–]\s*(\d{{1,2}})\s+({TEAM})")
RESULT_LEFT = re.compile(rf"({TEAM})\s+(\d{{1,2}})\s*[-–]\s*(\d{{1,2}})")
RESULT_RIGHT = re.compile(rf"(\d{{1,2}})\s*[-–]\s*(\d{{1,2}})\s+({TEAM})")
TEAM_LINE = re.compile(TEAM)
NOT_TEAM = re.compile(r"\b(UTC|GMT|Attendance|Referee|Report|Page|Round|Group|Stage|Final|Semi|Quarter|Penalt|Note|"
                      r"Table|Figure|Section|Chapter|Form|Item|Total|Year|Q[1-4])\b", re.I)
DATE = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
                  r" \d{1,2}, \d{4}\b")


ATTENDANCE = re.compile(r"Attendance:\s*([\d,]+)", re.I)
REFEREE = re.compile(r"Referee:\s*(.+)", re.I)
VENUE = re.compile(r"[^\W\d_][^\d:]*,\s*[^\W\d_][^\d:]*")  # 'Lumen Field, Seattle': words, a comma, words


def result_blocks(passage):
    """Match results written as their own line(s): 'United States 1–4 Belgium', or 'Portugal 0–1' then 'Spain', or
    'Argentina' then '3–2 Egypt'. For each: the teams, the score, the date (the nearest 'Month D, YYYY' in the 3 lines
    before), and, from the lines after it up to the next date line, the stadium (the line before 'Attendance:'),
    the attendance and the referee when they are given. 'text' holds the entry's own lines."""
    lines = [l.strip() for l in (passage or "").split("\n")]
    found = []

    def team(s):
        return bool(TEAM_LINE.fullmatch(s)) and not NOT_TEAM.search(s)

    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        m, hit = RESULT_FULL.fullmatch(line), None
        if m and team(m.group(1)) and team(m.group(4)):
            hit = (m.group(1), m.group(2), m.group(3), m.group(4))
        elif (m := RESULT_LEFT.fullmatch(line)) and team(m.group(1)) and team(nxt):
            hit = (m.group(1), m.group(2), m.group(3), nxt)
        elif team(line) and (m := RESULT_RIGHT.fullmatch(nxt)) and team(m.group(3)):
            hit = (line, m.group(1), m.group(2), m.group(3))
        if not hit:
            continue
        # the entry starts at its date line (up to 3 lines before the result); the lines above that belong to the
        # entry before (its referee, for example)
        start = next((j for j in range(i, max(-1, i - 4), -1) if DATE.fullmatch(lines[j])), i)
        dates = DATE.findall("\n".join(lines[start:i + 1]))
        end = i + 1
        while end < len(lines) and not DATE.fullmatch(lines[end]):
            end += 1
        after = lines[i + 1:end]
        e = dict(zip(("a", "x", "y", "b"), hit), date=dates[-1] if dates else "", venue="", attendance="", referee="",
                 text="\n".join(lines[start:end]))
        for j, l in enumerate(after):
            if (m := ATTENDANCE.fullmatch(l)) and not e["attendance"]:
                e["attendance"] = m.group(1)
                if j and VENUE.fullmatch(after[j - 1]) and not NOT_TEAM.search(after[j - 1]):
                    e["venue"] = after[j - 1]
            elif (m := REFEREE.fullmatch(l)) and not e["referee"]:
                e["referee"] = m.group(1).strip()
        found.append(e)
    return found


def result_lines(passage):
    """[(team_a, x, y, team_b, date)] of the result lines in a passage (see result_blocks)."""
    return [(e["a"], e["x"], e["y"], e["b"], e["date"]) for e in result_blocks(passage)]


def result_pairs(passage, asked):
    """Questions read straight from the result entries (no model, so nothing can be made up): the score, the winner,
    and, when the entry gives them, the stadium, the attendance and the referee."""
    out = []
    for e in result_blocks(passage):
        a, b, x, y = e["a"], e["b"], e["x"], e["y"]
        m = f"the match between {a} and {b}" + (f" on {e['date']}" if e["date"] else "")
        qa = [(f"What was the score of {m}?", f"{a} {x}–{y} {b}")]
        if x != y:
            win, hi, lo = (a, x, y) if int(x) > int(y) else (b, y, x)
            qa.append((f"Who won {m}?", f"{win}, {hi}–{lo}"))
        if e["venue"]:
            qa.append((f"Where was {m} played?", e["venue"]))
        if e["attendance"]:
            qa.append((f"How many people attended {m}?", e["attendance"]))
        if e["referee"]:
            qa.append((f"Who was the referee for {m}?", e["referee"]))
        for q, ans in qa:
            k = dataprep.key(q)
            if k not in asked:
                asked.add(k)
                out.append((q, ans))
    return out


QUESTION_WORDS = {"what", "which", "where", "when", "who", "whom", "whose", "why", "how", "did", "does", "do", "was",
                  "were", "is", "are", "has", "have", "had", "can", "could", "name", "list", "give", "tell"}


def _words(text):
    return {re.sub(r"['’]s$", "", w) for w in re.findall(r"[\w'’&-]+", (text or "").lower())}


def fits_entry(q, a, entries, extra=""):
    """A model-written pair that is about one result entry (it names both teams, or that entry's stadium) must use
    only that entry's own names and numbers: 'Which teams played at AT&T Stadium? United States vs Belgium' is
    dropped when that match was at Lumen Field. Pairs about no single entry are not judged here."""
    qa, low = f"{q} {a}", f"{q} {a}".lower()
    by_teams = [k for k, e in enumerate(entries) if e["a"].lower() in low and e["b"].lower() in low]
    by_venue = [k for k, e in enumerate(entries) if e["venue"] and e["venue"].split(",")[0].lower() in q.lower()]
    if by_teams and by_venue and not set(by_teams) & set(by_venue):
        return False  # the teams of one match with the stadium of another
    hits = sorted(set(by_teams) | set(by_venue))
    if len(hits) != 1:
        return True
    e = entries[hits[0]]
    ok_words = _words(e["text"]) | _words(extra)
    ok_numbers = dataprep.numbers(e["text"]) | dataprep.numbers(extra)
    return not ((names(qa) - QUESTION_WORDS - ok_words) or (dataprep.numbers(qa) - ok_numbers))


VAGUE_REF = re.compile(r"\bthe (match|game|event|team|teams|company|player|stadium|venue|tournament|final|competition|"
                       r"club|country|city|person|meeting|report|year|season)\b", re.I)


ORDER_REF = re.compile(r"\bthe (first|second|third|fourth|fifth|last|next|previous|other|same|following|above|"
                       r"earlier|later) (match|game|event|entry|item|one|row|table|section|part)\b", re.I)


ORDINAL = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "sixth": 5, "last": -1}
ORDER_MATCH = re.compile(r"\bthe (first|second|third|fourth|fifth|sixth|last) (match|game)\b", re.I)


def name_matches(q, entries):
    """'Who scored in the second match?' -> 'Who scored in the match between Paraguay and France?', using the result
    entries of the part the question was written from, in their order. Left as it is when there is no such entry."""
    def sub(m):
        k = ORDINAL[m.group(1).lower()]
        if -len(entries) <= k < len(entries):
            e = entries[k]
            return f"the match between {e['a']} and {e['b']}"
        return m.group(0)
    return ORDER_MATCH.sub(sub, q)


def specific(q):
    """A question that points at 'the match', 'the team', 'the company'... must also say which one (a name or a
    number), because it is asked without its passage, and 'the first match' / 'the next game' is never clear on its
    own (it only means something next to the text it was written from). 'Where was the match played?' is dropped;
    'What is the boiling point of water?' is kept."""
    if ORDER_REF.search(q):
        return False
    if not VAGUE_REF.search(q):
        return True
    rest = q.split(None, 1)[1] if len(q.split(None, 1)) > 1 else ""
    return bool(names(rest) - QUESTION_WORDS) or bool(dataprep.numbers(rest))


def doc_units(passages, n):
    """What the model is asked about: [(passage index, text)]. n > 0: each useful passage whole (about n questions
    each); n == 0 ("every fact"): each useful passage cut into smaller parts (a question for every fact in each)."""
    use = [i for i, p in enumerate(passages) if useful_passage(p)]
    if n > 0:
        return use, [(i, passages[i]) for i in use]
    return use, [(i, c) for i in use for c in chunks(passages[i])]


def write_doc_questions(model, tokenizer, passages, n, out_path, on_progress=None, batch=8, doc_name=""):
    """Writes question-answer pairs about the passages with the model; resumes from out_path (one JSON line per
    unit). n > 0: about n pairs per passage. n == 0: every fact: each passage in parts of about 600 characters, a
    pair for every fact in each part, plus the score and winner of every result line read directly from the text.
    Returns (rows, stats); each row is {"question", "answer", "context": passage}.
    n == 0 is now done by docfacts.write_every_fact (the whole document in order, match boxes read directly, a gap
    check); the passages must then be in the document's order (docfacts.ordered)."""
    if n == 0:
        import docfacts
        rows, stats, _ = docfacts.write_every_fact(model, tokenizer, passages, out_path.with_name("facts_raw.jsonl"),
                                                   on_progress, batch=batch, doc_name=doc_name)
        return rows, stats
    import torch
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                g = json.loads(line)
                done[g["i"]] = g["raw"]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    use, units = doc_units(passages, n)
    todo = [u for u in range(len(units)) if u not in done]
    t0 = time.time()
    max_new = min(1200, 60 + 70 * n) if n > 0 else min(1200, 60 + 60 * EVERY_FACT_CAP)
    for b in range(0, len(todo), batch):
        idx = todo[b:b + batch]
        prompts = [doc_prompt(units[u][1], n, doc_name) if n > 0 else doc_prompt_all(units[u][1], doc_name) for u in idx]
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                               add_generation_prompt=True) for p in prompts]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        with open(out_path, "a", encoding="utf-8") as f:
            for u, ids in zip(idx, out):
                raw = tokenizer.decode(ids[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                done[u] = raw
                f.write(json.dumps({"i": u, "raw": raw}, ensure_ascii=False) + "\n")
        if on_progress:
            n_done = b + len(idx)
            on_progress(len(units) - len(todo) + n_done, len(units), (time.time() - t0) / n_done * (len(todo) - n_done))
    asked, rows, dropped, unread, from_results = set(), [], 0, 0, 0
    if n == 0:  # read first, so a result line's own questions win over the model's wording of the same fact
        for i in use:
            pairs = result_pairs(passages[i], asked)
            from_results += len(pairs)
            rows += [{"question": q, "answer": a, "context": passages[i]} for q, a in pairs]
    entries = {}
    for u, (i, text) in enumerate(units):
        # checked against the whole passage (and the document name), so a year or name from it is allowed
        part_entries = result_blocks(text) if n == 0 else []
        pairs, d = doc_pairs(passages[i] + ("\n" + doc_name if doc_name else ""), done.get(u, ""), asked,
                             rewrite=(lambda q, pe=part_entries: name_matches(q, pe)) if part_entries else None)
        if not pairs and d == 0:
            unread += 1
        if n == 0:  # a pair about one match must agree with that match's own lines
            if i not in entries:
                entries[i] = result_blocks(passages[i])
            ok = [(q, a) for q, a in pairs if fits_entry(q, a, entries[i], doc_name)]
            d += len(pairs) - len(ok)
            pairs = ok
        dropped += d
        rows += [{"question": q, "answer": a, "context": passages[i]} for q, a in pairs]
    return rows, {"passages": len(passages), "passages_used": len(use), "passages_skipped": len(passages) - len(use),
                  "parts": len(units), "questions_written": len(rows), "from_result_lines": from_results,
                  "dropped": dropped, "unreadable": unread}
