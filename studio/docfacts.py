"""Questions for every fact of a document ("Make questions" -> Every fact).

Question-only training means a fact is learned only when a question asks about it, and the question must say what it
is about, because the model is asked without the text. Cutting the document into small parts lost both: a part
often did not know which match it belonged to, so the model wrote "Who was the fourth official for the knockout
stage?", and nothing checked whether every fact got a question. So the document is read as a whole:

1. One text in the original order. The pieces of a document dataset are stored shuffled; their order is restored,
   and page footers ("https://en.wikipedia.org/wiki/... · page 21/47") are removed. The footer's page name is kept
   as the article every line belongs to.
2. Match boxes are read directly, without the model: date, teams, score (extra time, penalties), scorers, stadium,
   attendance, referee, goalkeepers, captains, managers, Man of the Match, assistant referees, fourth official,
   video assistant referees. Every field becomes a question that names the match ("Who were the assistant referees
   in the match between Mexico and England on July 5, 2026?"), even when the box runs over a page break.
3. The rest of the text goes to the model in parts of about 600 characters, each with a title line: its article,
   and the match it describes when there is one.
4. Gap check: a sentence with names or numbers that no question covers is sent to the model again, alone.
5. Vague questions are dropped: about a referee, manager or stadium without naming a team, or about "the match"
   when it is not clear which one.
The report says how many fact sentences have a question; the ones still without are listed."""
import hashlib
import json
import random
import re
import time
from urllib.parse import unquote

import augment
import dataprep
from augment import ATTENDANCE, DATE, NOT_TEAM, QUESTION_WORDS, REFEREE, TEAM, VENUE, names

PART_SIZE = 600
CAP = 12           # questions asked for per part
GAP_MAX = 8        # sentences per gap prompt

# ------------------------------------------------------------------ 1. the document as one text

FOOTER = re.compile(r"(https?://\S+)\s+·\s+page \d+\s*/\s*\d+")
REFS = re.compile(r"\[(?:\d{1,4}|[A-Za-z]|note \d+|[a-z] \d+)\]")


def ordered(val_rows, train_rows, test_rows=(), seed=42):
    """The passages of a document dataset in their original order. New datasets store each passage's place ('i');
    older ones were shuffled by dataprep.prepare with random.Random(seed) and split val first, so the shuffle is
    undone (the order a shuffle makes depends only on the seed and the number of passages)."""
    rows = list(val_rows) + list(train_rows) + list(test_rows)
    if rows and all("i" in r for r in rows):
        return [r["text"] for r in sorted(rows, key=lambda r: r["i"])]
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    out = [None] * len(rows)
    for k, i in enumerate(order):
        out[i] = rows[k]["text"]
    return out


def title_from_url(url):
    return unquote(url.rstrip("/").rsplit("/", 1)[-1]).replace("_", " ")


def doc_lines(passages, doc_name=""):
    """[(line, article)] for the whole document, without the page footer lines. A footer ends its page, so the
    lines before it belong to the article it names; without footers every line belongs to doc_name."""
    out, page = [], []
    for p in passages:
        for raw in (p or "").split("\n"):
            line = raw.strip()
            if not line:
                continue
            m = FOOTER.search(line)
            if not m:
                page.append(line)
                continue
            rest = (line[:m.start()] + " " + line[m.end():]).strip()
            if rest:
                page.append(rest)
            art = title_from_url(m.group(1))
            out += [(x, art) for x in page]
            page = []
    tail = out[-1][1] if out else doc_name
    return out + [(x, tail) for x in page]


# ------------------------------------------------------------------ 2. match boxes

TIME = re.compile(r"\d{1,2}[:.]\d{2}(?:\s*[ap]\.?m\.?)?(?:\s*(?:UTC|GMT)\S*)?(?:\s*\[\w+\])*", re.I)
RESULT = re.compile(rf"({TEAM})\s+(\d{{1,2}})\s*[-–]\s*(\d{{1,2}})(\s*\((?:a\.e\.t\.|aet|asdet)\))?\s+({TEAM})")
LINEUP_HEAD = re.compile(rf"({TEAM})(?:\[\w+\])+\s+({TEAM})(?:\[\w+\])+")
HEADING = re.compile(rf"{TEAM} vs\.? {TEAM}|Round of \d+|(?:Quarter|Semi)-?finals?|Final|Third place play-?off|"
                     rf"Match for third place|Group [A-Z]")
OFFICIAL = re.compile(r"(Man of the Match|Assistant referees?|Fourth official|Reserve assistant referee|"
                      r"Video assistant referee|Assistant video assistant referees?|Support video assistant referee|"
                      r"Offside video assistant referee|Video match official)s?:\s*((?:\[\w+\])*)\s*(.*)", re.I)
MANAGER = re.compile(r"(?:Manager|Head coach|Coach):\s*(?:\[\w+\])*\s*(.*)", re.I)
PERSON = re.compile(r"[^\W\d_][^()\[\]]*?\s*\([^()]+\)")      # 'George Lakrindis (Australia)'
PLAYER = re.compile(r"([A-Z]{1,4})\s*(\d{1,2})\s+(.+?)(\s*\(c\))?(?:\s+\d{1,3}(?:\+\d{1,2})?'.*)?")
SHOOTOUT = re.compile(r"(\d{1,2})\s*[-–]\s*(\d{1,2})")
MINUTE = re.compile(r"\d{1,3}(?:\+\d{1,2})?'")
GOALS = re.compile(r"([^\W\d_][^\d\[\]]*?)\s+((?:\d{1,3}(?:\+\d{1,2})?'(?:\s*\((?:pen|o\.g)\.\))?(?:,\s*)?)+)")


def clean(s):
    return re.sub(r"\s+", " ", REFS.sub("", s or "")).strip()


def _team(s):
    return bool(s) and not NOT_TEAM.search(s)


def _result_at(lines, i):
    """A box starts at a line that is only a date ('July 5, 2026'), then maybe a time ('7:00 p.m. UTC−6'), then the
    result over 1 to 3 lines ('Mexico' / '2–3' / 'England', or 'Norway 1–2 (a.e.t.)' / 'England').
    Returns (result fields, index after the result) or None."""
    if not DATE.fullmatch(lines[i][0]):
        return None
    # a page's headings can land between these lines ('Spain vs Belgium' between the date and the time): skip them
    time_s, near = "", []
    for k in range(i + 1, min(len(lines), i + 9)):
        line = lines[k][0]
        if not time_s and TIME.fullmatch(line):
            time_s = clean(line)
        elif not HEADING.fullmatch(line):
            near.append(k)
    for k in (1, 2, 3):
        if k > len(near) or near[k - 1] - near[0] >= k + 2:
            break
        m = RESULT.fullmatch(" ".join(lines[t][0] for t in near[:k]))
        if m and _team(m.group(1)) and _team(m.group(5)):
            return dict(a=m.group(1), x=m.group(2), y=m.group(3), aet=bool(m.group(4)), b=m.group(5),
                        date=lines[i][0], time=time_s), near[k - 1] + 1
    return None


def _side_goals(text):
    return [(clean(n), clean(mins).rstrip(",")) for n, mins in GOALS.findall(text)]


def match_boxes(lines):
    """Every match box in the document (see the module notes). Each is a dict: a, b, x, y, aet, pens (shoot-out
    score of a and b, or None), date, time, venue, attendance, referee, goals_a / goals_b ([(name, minutes)]),
    gk_a / gk_b, captain_a / captain_b, manager_a / manager_b, officials ([(label, [people])]), article,
    start / end (line numbers) and text (the box's own lines)."""
    boxes, i, n = [], 0, len(lines)
    while i < n:
        hit = _result_at(lines, i)
        if not hit:
            i += 1
            continue
        bx, j = hit
        bx.update(start=i, article=lines[i][1], pens=None, venue="", attendance="", referee="", goals_a=[],
                  goals_b=[], gk_a="", gk_b="", captain_a="", captain_b="", manager_a="", manager_b="", officials=[])
        # the lines up to 'Attendance:' (or the next box): scorers, maybe a penalty shoot-out, the stadium
        att = next((k for k in range(j, min(n, j + 60)) if ATTENDANCE.fullmatch(lines[k][0])
                    or (k > j and DATE.fullmatch(lines[k][0]))), None)
        if att is None or not ATTENDANCE.fullmatch(lines[att][0]):
            bx.update(end=j, text="\n".join(l for l, _ in lines[i:j]))
            boxes.append(bx)
            i = j
            continue
        bx["attendance"] = ATTENDANCE.fullmatch(lines[att][0]).group(1)
        stop = att
        if VENUE.fullmatch(lines[att - 1][0]) and not NOT_TEAM.search(lines[att - 1][0]) and att - 1 >= j:
            bx["venue"] = clean(lines[att - 1][0])
            stop = att - 1
        region = [l for l, _ in lines[j:stop]]
        pen = next((k for k, l in enumerate(region) if l.strip().lower() == "penalties"), None)
        if pen is not None:
            so = next((SHOOTOUT.fullmatch(l) for l in region[pen + 1:] if SHOOTOUT.fullmatch(l)), None)
            if so:
                bx["pens"] = (so.group(1), so.group(2))
            region = region[:pen]
        joined = " ".join(region)
        parts = re.split(r"\[Report \d+\]", joined)
        if len(parts) == 2:
            for side, text, want in (("goals_a", parts[0], bx["x"]), ("goals_b", parts[1], bx["y"])):
                goals = _side_goals(text)
                if len(MINUTE.findall(text)) == int(want):  # only when every goal is accounted for
                    bx[side] = goals
        k = att + 1
        if k < n and (m := REFEREE.fullmatch(lines[k][0])):
            bx["referee"] = clean(m.group(1))
            k += 1
        # line-ups, managers, then the other officials (a box can run over a page break). Headings and picture
        # captions of the page can come first ('Round of 16', 'Canada vs Morocco', 'During the match between...')
        head = next((t for t in range(k, min(n, k + 6)) if LINEUP_HEAD.fullmatch(lines[t][0])), None)
        if head is not None and all(len(lines[t][0]) < 60 and not DATE.fullmatch(lines[t][0]) for t in range(k, head)):
            k = head
        if k < n and (m := LINEUP_HEAD.fullmatch(lines[k][0])):
            teams = (m.group(1), m.group(2))
            swap = teams == (bx["b"], bx["a"])
            k, side, label = k + 1, 0, None
            people = {"gk": ["", ""], "captain": ["", ""], "manager": ["", ""]}
            junk = 0
            while k < n and k < att + 200:
                line = lines[k][0]
                if DATE.fullmatch(line):
                    break
                if (m := OFFICIAL.fullmatch(line)):
                    label = clean(m.group(1))
                    bx["officials"].append((label, [clean(m.group(3))] if m.group(3).strip() else []))
                    side, junk = 2, 0
                elif (m := MANAGER.fullmatch(line)):
                    if side < 2:
                        val = clean(m.group(1)) or (clean(lines[k + 1][0]) if k + 1 < n else "")
                        people["manager"][side] = val
                        if not m.group(1).strip():
                            k += 1
                        side += 1
                elif side < 2 and (p := PLAYER.fullmatch(line)):
                    if p.group(1) == "GK" and not people["gk"][side]:
                        people["gk"][side] = clean(p.group(3))
                    if p.group(4):
                        people["captain"][side] = clean(p.group(3))
                elif side == 2 and label and PERSON.fullmatch(clean(line)):
                    bx["officials"][-1][1].append(clean(line))
                    junk = 0
                elif side == 2:
                    # a stray line (a heading or caption from the page break): skip it when more officials follow
                    if any(OFFICIAL.fullmatch(lines[t][0]) for t in range(k + 1, min(n, k + 4))) and junk < 3:
                        junk += 1
                    else:
                        break
                k += 1
            if side >= 2 or bx["officials"]:
                order = (1, 0) if swap else (0, 1)
                for f in ("gk", "captain", "manager"):
                    bx[f + "_a"], bx[f + "_b"] = people[f][order[0]], people[f][order[1]]
            else:
                k = att + 2  # no officials found: keep only the top of the box
        bx.update(end=k, text="\n".join(l for l, _ in lines[i:k]))
        bx["officials"] = [(lab, ppl) for lab, ppl in bx["officials"] if ppl]
        boxes.append(bx)
        i = k
    return boxes


def merge_boxes(boxes):
    """The same match can be in the document twice (a results list and its own article): one box per match
    (teams + date), the fields filled from both."""
    out = {}
    for bx in boxes:
        k = (bx["a"].lower(), bx["b"].lower(), bx["date"])
        if k not in out:
            out[k] = dict(bx, texts=[bx["text"]])
            continue
        m = out[k]
        m["texts"].append(bx["text"])
        for f, v in bx.items():
            if f not in ("start", "end", "text", "article") and v and not m.get(f):
                m[f] = v
    return list(out.values())


def match_name(bx):
    return f"the match between {bx['a']} and {bx['b']}" + (f" on {bx['date']}" if bx["date"] else "")


def _and(items):
    items = [x for x in items if x]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""


def box_pairs(bx):
    """[(question, answer, fact type)] for one match box: every field it has, each question naming the match."""
    a, b, x, y = bx["a"], bx["b"], bx["x"], bx["y"]
    m = match_name(bx)
    out = []
    score = f"{a} {x}–{y} {b}" + (" after extra time" if bx["aet"] else "")
    if bx["pens"]:
        pa, pb = bx["pens"]
        w, hi, lo = (a, pa, pb) if int(pa) > int(pb) else (b, pb, pa)
        score += f"; {w} won {hi}–{lo} on penalties"
        out.append((f"Who won {m}?", f"{w}, {hi}–{lo} on penalties after a {x}–{y} draw", "result"))
    elif x != y:
        w, hi, lo = (a, x, y) if int(x) > int(y) else (b, y, x)
        out.append((f"Who won {m}?", f"{w}, {hi}–{lo}" + (" after extra time" if bx["aet"] else ""), "result"))
    out.insert(0, (f"What was the score of {m}?", score, "result"))
    out.append((f"When was the match between {a} and {b} played?",
                bx["date"] + (f", at {bx['time']}" if bx["time"] else ""), "date"))
    if bx["venue"]:
        out.append((f"Where was {m} played?", bx["venue"], "stadium"))
    if bx["attendance"]:
        out.append((f"How many people attended {m}?", bx["attendance"], "attendance"))
    if bx["referee"]:
        out.append((f"Who was the referee for {m}?", bx["referee"], "referee"))
    for team, goals in ((a, bx["goals_a"]), (b, bx["goals_b"])):
        if goals:
            out.append((f"Who scored for {team} in {m}?", _and([f"{n} {mins}" for n, mins in goals]), "scorers"))
    if bx["goals_a"] or bx["goals_b"]:
        both = "; ".join(f"{t}: " + ", ".join(f"{n} {mins}" for n, mins in g)
                         for t, g in ((a, bx["goals_a"]), (b, bx["goals_b"])) if g)
        if (bx["goals_a"] or x == "0") and (bx["goals_b"] or y == "0"):
            out.append((f"Who scored the goals in {m}?", both, "scorers"))
    for team, side in ((a, "a"), (b, "b")):
        if bx["gk_" + side]:
            out.append((f"Who was {team}'s goalkeeper in {m}?", bx["gk_" + side], "players"))
        if bx["captain_" + side]:
            out.append((f"Who captained {team} in {m}?", bx["captain_" + side], "players"))
        if bx["manager_" + side]:
            out.append((f"Who was {team}'s manager in {m}?", bx["manager_" + side], "manager"))
    for label, people in bx["officials"]:
        low = label.lower()
        if low == "man of the match":
            out.append((f"Who was the Man of the Match in {m}?", _and(people), "man of the match"))
            continue
        plural = len(people) > 1
        role = re.sub(r"s$", "", low) + ("s" if plural else "")
        out.append((f"Who {'were' if plural else 'was'} the {role} in {m}?", _and(people), "officials"))
    return out


# ------------------------------------------------------------------ 3. the other text, in parts with a title line

def prose_parts(lines, boxes, size=PART_SIZE):
    """The lines outside the match boxes, per article, cut into parts of about `size` characters. A part gets the
    match that follows it in its article as its subject when it names one of that match's teams (in these
    articles a match is described just before its box)."""
    in_box = set()
    for bx in boxes:
        in_box.update(range(bx["start"], bx["end"]))
    starts = sorted((bx["start"], bx) for bx in boxes)
    segs, cur, cur_art = [], [], None
    for i, (line, art) in enumerate(lines):
        if i in in_box or art != cur_art:
            if cur:
                segs.append((cur_art, cur))
            cur, cur_art = [], art
            if i in in_box:
                continue
        cur.append(i)
    if cur:
        segs.append((cur_art, cur))
    parts = []
    for art, idx in segs:
        nxt = next((bx for s, bx in starts if s > idx[-1]), None)
        if nxt and nxt["article"] != art:
            nxt = None
        texts = [t for t in (re.sub(r"\s+", " ", REFS.sub("", lines[i][0])).strip() for i in idx) if t]
        cut = augment._line_chunks(texts, size, 1)
        if len(cut) > 1 and len(cut[-1]) < size // 3:  # a short last piece: add it to the one before
            last = cut.pop().split("\n")
            cut[-1] += "\n" + "\n".join(last[1:] if last[0] == cut[-1].split("\n")[-1] else last)
        for text in cut:
            if len(text.split()) < 12 or len(augment.BOILERPLATE.findall(text)) >= 2:
                continue
            hint = nxt if nxt and re.search(rf"\b({re.escape(nxt['a'])}|{re.escape(nxt['b'])})\b", text) else None
            parts.append({"article": art, "text": text, "hint": hint})
    return parts


def _head(part, doc_name):
    head = (f"Document: {doc_name}\n" if doc_name else "") + f"Article: {part['article']}\n"
    if part["hint"]:
        bx = part["hint"]
        head += (f"This text is about the match {bx['a']} vs {bx['b']} on {bx['date']}. When a fact is about this "
                 f"match, call it '{match_name(bx)}'.\n")
    return head


RULES = ("Each question must make sense on its own, without the text: name who or what it is about (for a match, "
         "both teams; otherwise the team, person, place, group or date). Never write 'the text', 'this passage', "
         "'the match' or 'the first game' without saying which. End each question with a question mark. "
         "Each answer must be short, sure, and use only facts from this text. "
         'Reply with one JSON list only, in this form: [{"q": "...", "a": "..."}, {"q": "...", "a": "..."}]')


def part_prompt(part, doc_name="", cap=CAP):
    return (_head(part, doc_name) + f"Text:\n{part['text']}\n\n"
            f"Write one question-answer pair for every fact stated in this text (names, numbers, dates, places, "
            f"results), at most {cap} pairs. " + RULES)


def gap_prompt(part, sentences, doc_name=""):
    listing = "\n".join(f"{k + 1}. {s}" for k, s in enumerate(sentences))
    return (_head(part, doc_name) + f"Text:\n{part['text']}\n\nThese sentences of the text have no question yet:\n"
            f"{listing}\n\nWrite one question-answer pair for each of these sentences, about the fact it states. "
            + RULES)


# ------------------------------------------------------------------ 4. checks and coverage

ROLE_Q = re.compile(r"\b(referee|official|VAR|video assistant|man of the match|manager|coach|captain|attendance|"
                    r"attended|stadium|venue|goalkeeper|lineup|line-up|substitut)", re.I)
THE_MATCH = re.compile(r"\b(?:the|this) (match|game|fixture)\b(?! between)", re.I)
EVENT = re.compile(r"\b(minute|scored?|goals?|penalt\w*|sent off|red card|yellow card|booked|substitut\w*|half-time|"
                   r"half time|equali[sz]\w*|header|assist\w*|saved?|own goal|lead|kick-?off)\b", re.I)
COMMON = {"the", "this", "these", "that", "there", "their", "they", "in", "on", "at", "after", "before", "during",
          "with", "for", "from", "while", "when", "following", "meanwhile", "additionally", "however", "also",
          "although", "both", "it", "its", "his", "her", "a", "an", "as", "by", "of", "to", "and", "but", "fifa",
          "world", "cup", "group", "stage", "round", "match", "team", "teams", "source", "rules", "note", "notes"}
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])")


def fact_keys(text):
    """What a sentence or a question-answer pair is about: its numbers and its names (capitalised words)."""
    return ({("n", x) for x in dataprep.numbers(text) if x} |
            {("w", w) for w in names(text) - QUESTION_WORDS - COMMON})


def fact_sentences(text):
    """The sentences of a part that state facts (a name or number besides common words), at least 25 characters."""
    flat = re.sub(r"\s+", " ", text)
    return [s.strip() for s in SENT.split(flat) if len(s.strip()) >= 25 and fact_keys(s)]


def covered(sentence, pair_keys):
    """A sentence counts as covered when at least half of its names and numbers are in this part's questions or
    answers (at least one)."""
    k = fact_keys(sentence)
    return len(k & pair_keys) >= max(1, (len(k) + 1) // 2)


def check_pairs(part, raw, asked, teams, boxes, doc_name=""):
    """The model's pairs for one part, checked: augment.doc_pairs (no '?', vague, repeats, a number, score or name
    not in the text), 'the match' named from the part's subject, a role question (referee, manager, stadium...)
    without any team dropped, and a pair about one match must agree with that match's box."""
    bx = part["hint"]
    allowed = "\n".join([part["text"], part["article"], doc_name] + ([match_name(bx)] if bx else []))
    in_box = augment._words(bx["text"] + "\n" + match_name(bx)) if bx else set()

    def rewrite(q):
        if bx and THE_MATCH.search(q) and not (bx["a"] in q and bx["b"] in q):
            return THE_MATCH.sub(match_name(bx), q, count=1)
        return q

    def name_event(q, a):
        """'Who scored the penalty in the 69th minute?' -> '... in the match between Mexico and England on July 5,
        2026?', when every name in the pair belongs to that match (so a story about an older match is not moved)."""
        if bx and EVENT.search(q) and not (bx["a"] in q and bx["b"] in q) and \
                (names(q + " " + a) - QUESTION_WORDS - COMMON) <= in_box:
            return q.rstrip(" ?") + f" in {match_name(bx)}?"
        return q

    pairs, dropped = augment.doc_pairs(allowed, raw, asked, rewrite=rewrite)
    ok = []
    for q0, a in pairs:
        q = name_event(q0, a)
        if q != q0:
            asked.discard(dataprep.key(q0))
            if dataprep.key(q) in asked:
                dropped += 1
                continue
            asked.add(dataprep.key(q))
        no_team = not any(re.search(rf"\b{re.escape(t)}\b", q) for t in teams)
        # nothing in the question says what it is about: no name (and, outside a match, no number either)
        vague = not (names(q) - QUESTION_WORDS - COMMON) and (bx is not None or not dataprep.numbers(q))
        if (ROLE_Q.search(q) and no_team) or (THE_MATCH.search(q) and no_team) or vague:
            dropped += 1
            asked.discard(dataprep.key(q))
            continue
        if not augment.fits_entry(q, a, boxes, extra=allowed):
            dropped += 1
            asked.discard(dataprep.key(q))
            continue
        ok.append((q, a))
    return ok, dropped


FACT_TYPES = [("officials", r"assistant referee|fourth official|video assistant|\bVAR\b|reserve assistant"),
              ("referee", r"\breferee"),
              ("man of the match", r"man of the match"),
              ("manager", r"\bmanager|\bcoach"),
              ("players", r"captain|goalkeeper|line-?up|substitut|\bstarted for\b"),
              ("scorers", r"\bscor(?:ed|er|ers|ing)\b|\bgoals?\b"),
              ("result", r"\bscore\b|\bwon\b|\bwin\b|\bwinner|\bresult|\bbeat\b|\blost\b|\bdraw\b|penalt"),
              ("attendance", r"attend|spectators|crowd"),
              ("stadium", r"stadium|venue|^where\b|which city"),
              ("date", r"^when\b|what date|which date|what day|what time")]


def fact_type(question):
    """A short name for what a question asks about (the evaluation reports a score for each kind of fact)."""
    for name, pat in FACT_TYPES:
        if re.search(pat, question or "", re.I):
            return name
    return "other facts"


# ------------------------------------------------------------------ 5. the whole run

def _generate(model, tokenizer, prompts, cache, on_step=None, batch=8):
    """Model replies for the prompts, [(prompt, max_new_tokens)], using and filling `cache` (prompt hash -> reply),
    which is also appended to the cache file by the caller's on_step(new) so a stopped run resumes."""
    import torch
    who = str(getattr(tokenizer, "name_or_path", ""))  # another writer model does not reuse these replies
    keys = [hashlib.sha1((who + "\n" + p).encode("utf-8")).hexdigest()[:20] for p, _ in prompts]
    todo = [k for k in range(len(prompts)) if keys[k] not in cache]
    for s in range(0, len(todo), batch):
        idx = todo[s:s + batch]
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": prompts[k][0]}], tokenize=False,
                                               add_generation_prompt=True) for k in idx]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max(prompts[k][1] for k in idx), do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        new = {}
        for k, ids in zip(idx, out):
            new[keys[k]] = tokenizer.decode(ids[enc["input_ids"].shape[1]:], skip_special_tokens=True)
        cache.update(new)
        if on_step:
            on_step(new, len(prompts) - len(todo) + s + len(idx), len(prompts))
    return [cache[k] for k in keys]


def write_every_fact(model, tokenizer, passages, raw_path, on_progress=None, batch=8, doc_name=""):
    """Returns (rows, stats, uncovered): rows are {"question", "answer", "context"}; uncovered lists the fact
    sentences that still have no question ({"article", "sentence"}). Model replies are kept in raw_path (one JSON
    line per reply, keyed by the prompt), so a stopped run goes on where it was."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    cache = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            try:
                g = json.loads(line)
                if "k" in g:
                    cache[g["k"]] = g["raw"]
            except ValueError:
                pass
    lines = doc_lines(passages, doc_name)
    found = match_boxes(lines)
    matches = merge_boxes(found)
    parts = prose_parts(lines, found)
    teams = sorted({t for bx in matches for t in (bx["a"], bx["b"])}, key=len, reverse=True)
    asked, rows, n_box = set(), [], 0
    for bx in matches:
        ctx = "\n\n".join(bx["texts"])
        for q, a, _ in box_pairs(bx):
            k = dataprep.key(q)
            if k not in asked:
                asked.add(k)
                rows.append({"question": q, "answer": a, "context": ctx})
                n_box += 1
    t0 = time.time()
    total, base = [len(parts)], [0]

    def on_step(new, done, n):
        with open(raw_path, "a", encoding="utf-8") as f:
            for k, raw in new.items():
                f.write(json.dumps({"k": k, "raw": raw}, ensure_ascii=False) + "\n")
        if on_progress:
            d = base[0] + done
            on_progress(d, total[0], (time.time() - t0) / max(1, d) * (total[0] - d))

    replies = _generate(model, tokenizer, [(part_prompt(p, doc_name), min(1200, 60 + 60 * CAP)) for p in parts],
                        cache, on_step, batch)
    per_part, dropped, unread = [], 0, 0
    for p, raw in zip(parts, replies):
        pairs, d = check_pairs(p, raw, asked, teams, matches, doc_name)
        if not pairs and d == 0:
            unread += 1
        dropped += d
        per_part.append(pairs)

    def gaps(u):
        keys = set().union(*[fact_keys(q + " " + a) for q, a in per_part[u]]) if per_part[u] else set()
        return [s for s in fact_sentences(parts[u]["text"]) if not covered(s, keys)]

    n_facts = sum(len(fact_sentences(p["text"])) for p in parts)
    before = [gaps(u) for u in range(len(parts))]
    jobs = [(u, s[k:k + GAP_MAX]) for u, s in enumerate(before) for k in range(0, len(s), GAP_MAX)]
    total[0], base[0] = len(parts) + len(jobs), len(parts)
    replies2 = _generate(model, tokenizer, [(gap_prompt(parts[u], ss, doc_name), min(1200, 80 + 70 * len(ss)))
                                            for u, ss in jobs], cache, on_step, batch)
    from_gaps = 0
    for (u, _), raw in zip(jobs, replies2):
        pairs, d = check_pairs(parts[u], raw, asked, teams, matches, doc_name)
        dropped += d
        from_gaps += len(pairs)
        per_part[u] += pairs
    after = [gaps(u) for u in range(len(parts))]
    for p, pairs in zip(parts, per_part):
        ctx = f"Article: {p['article']}\n{p['text']}"
        rows += [{"question": q, "answer": a, "context": ctx} for q, a in pairs]
    uncovered = [{"article": parts[u]["article"], "sentence": s} for u in range(len(parts)) for s in after[u]]
    n_before = sum(len(x) for x in before)
    stats = {"passages": len(passages), "passages_used": len(passages), "passages_skipped": 0,
             "matches": len(matches), "from_match_boxes": n_box, "parts": len(parts),
             "from_parts": len(rows) - n_box - from_gaps, "gap_prompts": len(jobs), "from_gap_check": from_gaps,
             "fact_sentences": n_facts, "covered_before_gap_check": n_facts - n_before,
             "covered": n_facts - len(uncovered), "coverage_pct": round(100 * (n_facts - len(uncovered)) / max(1, n_facts), 1),
             "questions_written": len(rows), "from_result_lines": n_box, "dropped": dropped, "unreadable": unread}
    return rows, stats, uncovered
