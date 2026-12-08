"""Tests for "every fact" questions from a whole document (docfacts.py): the document order restored, page footers
removed, match boxes read directly (also over a page break, with headings and captions in between), the other text
in parts with its article and match, the checks on the model's questions, the coverage and the gap check.
Run from the studio folder:  python tests/test_docfacts.py   (exit code 0 = all passed)"""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import dataprep  # noqa: E402
import docfacts as D  # noqa: E402

T = Path(tempfile.mkdtemp(prefix="docfacts_"))
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))


KO = "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_knockout_stage"
PAGE1 = f"""Mexico and England had met three times at the World Cup before this match.
Diego Maradona scored the Hand of God goal against England in 1986.
In the 36th minute, Jude Bellingham scored to put England into the lead with a diving header.[31]
Mexico vs England
{KO} · page 20/47
In the 54th minute, Jarell Quansah was sent off for a high challenge on Jesús Gallardo.[32]
July 5, 2026
7:00 p.m. UTC−6[B]
Mexico
2–3
England
Quiñones
42'
Jiménez
69' (pen.)
[Report 20] Bellingham
36', 38'
Kane
60' (pen.)
Estadio Azteca, Mexico City
Attendance: 80,824
Referee: Alireza Faghani (Australia)
Round of 16
Mexico[38] England[38]
GK 1 Raúl Rangel
CB 3 César Montes (c) 46'
CF 9 Raúl Jiménez
Substitutions:
DF 4 Edson Álvarez 46'
Manager:
Javier Aguirre
GK 1 Jordan Pickford
CF 9 Harry Kane (c) 90'
Manager:
Thomas Tuchel
Man of the Match:
Jude Bellingham (England)[10]
Assistant referees:[38]
George Lakrindis (Australia)
James Lindsay (Australia)
{KO} · page 21/47
Fourth official:
Jalal Jayed (Morocco)
Video assistant referee:
Nicolás Gallo (Colombia)
Spain had beaten Portugal once at a World Cup, 1–0 in 2010, and drew 3–3 with them in 2018.[39]
July 6, 2026
Portugal vs Spain
2:00 p.m. UTC−5
Portugal
0–0 (a.e.t.)
Spain
[Report 21]
Penalties
Ronaldo
Merino
3–4
MetLife Stadium, East Rutherford
Attendance: 80,663
Referee: Clément Turpin (France)
{KO} · page 22/47"""

# ---- 1. the order of a shuffled document dataset is restored, footers removed, articles kept
pieces = []
cur = ""
for line in PAGE1.split("\n"):
    if len(cur) + len(line) > 300 and cur:
        pieces.append(cur)
        cur = line
    else:
        cur = (cur + "\n" + line).strip("\n")
pieces.append(cur)
placed = list(enumerate(pieces))
random.Random(42).shuffle(placed)
val, train = placed[:1], placed[1:]
old = D.ordered([{"text": c} for _, c in val], [{"text": c} for _, c in train])
new = D.ordered([{"text": c, "i": i} for i, c in val], [{"text": c, "i": i} for i, c in train])
check("Shuffled pieces (no 'i', seed 42) are put back in order", old == pieces)
check("Pieces with their place ('i') are put back in order", new == pieces)
lines = D.doc_lines(pieces, "FIFA")
check("Page footers are removed", not any("page 2" in l for l, _ in lines))
check("Every line knows its article (from the footer of its page)",
      {a for _, a in lines} == {"2026 FIFA World Cup knockout stage"})
doc = tempfile.mkdtemp(prefix="docds_")
src = T / "doc.txt"
src.write_text(PAGE1 + "\n" + PAGE1.replace("Mexico", "Canada"), encoding="utf-8")
dataprep.prepare(src, Path(doc), None)
rows = {p: [json.loads(x) for x in open(Path(doc) / f"{p}.jsonl", encoding="utf-8")] for p in ("train", "val")}
check("New document datasets store each piece's place ('i')", all("i" in r for p in rows.values() for r in p))

# ---- 2. match boxes
boxes = D.match_boxes(lines)
check("Two match boxes found", len(boxes) == 2, [(b["a"], b["b"]) for b in boxes])
mx, ps = boxes
check("Result over three lines: Mexico 2–3 England, July 5, 2026",
      (mx["a"], mx["x"], mx["y"], mx["b"], mx["date"]) == ("Mexico", "2", "3", "England", "July 5, 2026"))
check("Scorers of each side (minutes count matches the score)",
      mx["goals_a"] == [("Quiñones", "42'"), ("Jiménez", "69' (pen.)")] and
      mx["goals_b"] == [("Bellingham", "36', 38'"), ("Kane", "60' (pen.)")], (mx["goals_a"], mx["goals_b"]))
check("Stadium, attendance, referee", (mx["venue"], mx["attendance"], mx["referee"]) ==
      ("Estadio Azteca, Mexico City", "80,824", "Alireza Faghani (Australia)"))
check("A heading between the referee and the line-ups is skipped; managers, captains, goalkeepers by side",
      (mx["manager_a"], mx["manager_b"], mx["captain_a"], mx["captain_b"], mx["gk_a"], mx["gk_b"]) ==
      ("Javier Aguirre", "Thomas Tuchel", "César Montes", "Harry Kane", "Raúl Rangel", "Jordan Pickford"))
offs = dict(mx["officials"])
check("Officials over a page break: assistant referees, fourth official, VAR",
      offs.get("Assistant referees") == ["George Lakrindis (Australia)", "James Lindsay (Australia)"]
      and offs.get("Fourth official") == ["Jalal Jayed (Morocco)"] and offs.get("Video assistant referee"), offs)
check("The box ends before the next match's text", "Spain had beaten" not in mx["text"])
check("A heading between the date and the time is skipped; extra time and penalties read",
      (ps["a"], ps["b"], ps["aet"], ps["pens"]) == ("Portugal", "Spain", True, ("3", "4")), ps)
qa = {q: a for q, a, _ in D.box_pairs(mx)}
q_ar = "Who were the assistant referees in the match between Mexico and England on July 5, 2026?"
check("Question for the assistant referees names the match", qa.get(q_ar) ==
      "George Lakrindis (Australia) and James Lindsay (Australia)", qa.get(q_ar))
check("Score, winner, date, scorers and Man of the Match questions",
      qa.get("What was the score of the match between Mexico and England on July 5, 2026?") == "Mexico 2–3 England"
      and qa.get("Who won the match between Mexico and England on July 5, 2026?") == "England, 3–2"
      and qa.get("When was the match between Mexico and England played?", "").startswith("July 5, 2026")
      and qa.get("Who scored for England in the match between Mexico and England on July 5, 2026?") ==
      "Bellingham 36', 38' and Kane 60' (pen.)"
      and qa.get("Who was the Man of the Match in the match between Mexico and England on July 5, 2026?") ==
      "Jude Bellingham (England)")
pq = {q: a for q, a, _ in D.box_pairs(ps)}
check("Penalties: the score and winner say so",
      pq.get("What was the score of the match between Portugal and Spain on July 6, 2026?") ==
      "Portugal 0–0 Spain after extra time; Spain won 4–3 on penalties"
      and pq.get("Who won the match between Portugal and Spain on July 6, 2026?") ==
      "Spain, 4–3 on penalties after a 0–0 draw", pq)
merged = D.merge_boxes(boxes + [dict(mx, referee="", officials=[], text="short", start=999, end=999)])
check("The same match twice (results list + article): one match, fields from both",
      len(merged) == 2 and merged[0]["referee"] and merged[0]["officials"] and len(merged[0]["texts"]) == 2)

# ---- 3. the other text: parts with their article and match
parts = D.prose_parts(lines, boxes, size=300)
check("Text parts leave the boxes out", all("Attendance:" not in p["text"] and "GK 1" not in p["text"] for p in parts))
check("Footnote marks are removed from the text", all("[31]" not in p["text"] for p in parts))
first = parts[0]
check("A part about the next match gets it as its subject",
      first["hint"] is not None and (first["hint"]["a"], first["hint"]["b"]) == ("Mexico", "England"))
prompt = D.part_prompt(first, "FIFA")
check("The prompt names the article and the match",
      "Article: 2026 FIFA World Cup knockout stage" in prompt
      and "the match between Mexico and England on July 5, 2026" in prompt)

# ---- 4. checks on the model's questions
teams = ["Mexico", "England", "Portugal", "Spain"]
raw = json.dumps([
    {"q": "In which minute did Jude Bellingham score his first goal in the match?", "a": "36th minute"},  # -> named
    {"q": "Who is the fourth official for the 2026 FIFA World Cup knockout stage?", "a": "Jalal Jayed"},  # role, no team
    {"q": "Which country do the assistant referees come from?", "a": "Australia"},                        # role, no team
    {"q": "Who was sent off in the 54th minute of the match between Mexico and England?", "a": "Jarell Quansah"},
    {"q": "Who scored in the 36th minute?", "a": "Jude Bellingham"},              # -> the match is added
    {"q": "Which player scored the Hand of God goal in 1986?", "a": "Diego Maradona"},  # another match: unchanged
    {"q": "What happened next?", "a": "England scored"},                          # says nothing: dropped
])
kept, dropped = D.check_pairs(first, raw, set(), teams, D.merge_boxes(boxes), "FIFA")
kq = [q for q, _ in kept]
check("'the match' is named from the part's subject",
      "In which minute did Jude Bellingham score his first goal in the match between Mexico and England on July 5, "
      "2026?" in kq, kq)
check("A match event without the match gets it added; a story about another match is left as it is",
      "Who scored in the 36th minute in the match between Mexico and England on July 5, 2026?" in kq
      and "Which player scored the Hand of God goal in 1986?" in kq, kq)
check("Role questions without any team, and questions that say nothing, are dropped",
      dropped >= 3 and not any("fourth official" in q or "assistant referees" in q or "happened next" in q
                                for q in kq), (dropped, kq))
check("Fact types for the report", D.fact_type(q_ar) == "officials" and
      D.fact_type("Who scored for England in the match?") == "scorers" and
      D.fact_type("What was the score of the match between Mexico and England?") == "result" and
      D.fact_type("How many people attended the match?") == "attendance" and
      D.fact_type("Who was the referee for the match between A and B?") == "referee")

# ---- 5. the whole run with a stand-in model: box questions, part questions, a gap check, coverage
calls = []


def fake_generate(model, tok, prompts, cache, on_step=None, batch=8):
    out = []
    for p, _ in prompts:
        calls.append(p)
        if "have no question yet" in p:
            out.append(json.dumps([{"q": "Who was sent off in the 54th minute of the match between Mexico and "
                                         "England?", "a": "Jarell Quansah"}]))
        elif "Bellingham scored" in p:
            out.append(json.dumps([{"q": "Who scored England's first goal in the match between Mexico and England?",
                                    "a": "Jude Bellingham"}]))
        else:
            out.append("[]")
    return out


class Tok:
    pad_token = "x"
    padding_side = "right"


real = D._generate
D._generate = fake_generate
try:
    rows, stats, uncovered = D.write_every_fact(None, Tok(), pieces, T / "facts_raw.jsonl", doc_name="FIFA")
finally:
    D._generate = real
qs = [r["question"] for r in rows]
check("Whole run: the assistant referee question is in the result", q_ar in qs)
check("Whole run: box questions first, then the model's, then the gap check's",
      stats["matches"] == 2 and stats["from_match_boxes"] >= 20 and stats["from_gap_check"] >= 1, stats)
check("Whole run: coverage is reported, and rises with the gap check",
      stats["fact_sentences"] > 0 and stats["covered"] > stats["covered_before_gap_check"], stats)
check("Whole run: sentences still without a question are listed", len(uncovered) == stats["fact_sentences"] - stats["covered"])
check("Whole run: each question once", len(qs) == len({dataprep.key(q) for q in qs}))

print(f"\n{sum(ok for _, ok in results)}/{len(results)} passed")
sys.exit(0 if all(ok for _, ok in results) else 1)
