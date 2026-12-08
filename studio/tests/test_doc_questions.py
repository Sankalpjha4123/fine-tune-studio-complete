"""Tests for questions written from a document (augment.doc_pairs / useful_passage / doc_prompt) and for turning the
written pairs into a Q&A dataset with the normal cleaning (dataprep.prepare), as convert_worker.py does.
Run from the studio folder:  python tests/test_doc_questions.py   (exit code 0 = all passed)"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import augment  # noqa: E402
import common  # noqa: E402
import dataprep  # noqa: E402

T = Path(tempfile.mkdtemp(prefix="docq_"))
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))


P = ("The 2026 FIFA World Cup was hosted by Canada, Mexico and the United States from June 11 to July 19, 2026. "
     "Spain beat Argentina 2-1 in the final at MetLife Stadium, winning its second title. "
     "Kylian Mbappe was the top scorer with 10 goals.")

# ---- 1. JSON reply: good pairs kept, bad ones dropped
raw = json.dumps([
    {"q": "Which country won the 2026 FIFA World Cup?", "a": "Spain"},
    {"q": "Who was the top scorer of the 2026 FIFA World Cup?", "a": "Kylian Mbappe, with 10 goals"},
    {"q": "How many goals did the 2026 top scorer score?", "a": "12 goals"},            # 12 is not in the passage
    {"q": "What does the passage say about the final?", "a": "Spain beat Argentina"},  # vague question
    {"q": "Where was the 2026 World Cup final played", "a": "MetLife Stadium"},        # no question mark
    {"q": "Which country won the 2026 FIFA World Cup?", "a": "Spain"},                 # repeat
])
asked = set()
kept, dropped = augment.doc_pairs(P, raw, asked)
check("JSON reply: 2 good pairs kept, 4 dropped (made-up number, vague, no '?', repeat)",
      [q for q, _ in kept] == ["Which country won the 2026 FIFA World Cup?",
                                "Who was the top scorer of the 2026 FIFA World Cup?"] and dropped == 4, (kept, dropped))
check("Questions already asked (in another passage) are not written again",
      augment.doc_pairs(P, raw, asked)[0] == [], augment.doc_pairs(P, raw, set(asked)))

# ---- 2. not JSON: Q/A lines and a reply in a code block
lines = "1. Q: Which countries hosted the 2026 FIFA World Cup?\nA: Canada, Mexico and the United States\n" \
        "2. Q: Who did Spain beat in the 2026 final?\nA: Argentina, 2-1"
kept2, _ = augment.doc_pairs(P, lines, set())
check("'Q: ... / A: ...' lines are read when the reply is not JSON", len(kept2) == 2 and kept2[1][1] == "Argentina, 2-1", kept2)
block = "```json\n" + json.dumps([{"q": "When did the 2026 FIFA World Cup start?", "a": "June 11, 2026"}]) + "\n```"
check("A JSON list inside a code block is read", augment.doc_pairs(P, block, set())[0] == [
    ("When did the 2026 FIFA World Cup start?", "June 11, 2026")])
keys = json.dumps([{"question": "Which stadium hosted the 2026 FIFA World Cup final?", "answer": "MetLife Stadium"}])
check("JSON with 'question'/'answer' keys is read too", augment.doc_pairs(P, keys, set())[0] == [
    ("Which stadium hosted the 2026 FIFA World Cup final?", "MetLife Stadium")])
check("An unreadable reply gives nothing and drops nothing", augment.doc_pairs(P, "I cannot help with that.", set()) == ([], 0))

# ---- 3. passages that are only references are skipped; the prompt names the document
refs = ("Smith, J. (2026). Retrieved July 20, 2026. https://example.org/a Archived from the original on July 21, 2026. "
        "ISBN 978-0-00-000000-0. " * 2)
check("Reference lists are skipped, normal passages are used",
      not augment.useful_passage(refs) and augment.useful_passage(P) and not augment.useful_passage("Too short."))
pr = augment.doc_prompt(P, 5, "FIFA-World-Cup-2026")
check("The prompt names the document, asks for 5 pairs, and asks for JSON",
      pr.startswith("Document: FIFA-World-Cup-2026\nPassage:\n") and "Write 5 question-answer pairs" in pr and '"q"' in pr)

# ---- 4. written pairs -> Q&A dataset with the normal cleaning (as convert_worker.py does)
rows = [{"question": f"Question {i} about the 2026 FIFA World Cup?", "answer": f"Answer {i}", "context": P} for i in range(20)]
rows.append({"question": "Which country won the 2026 FIFA World Cup?", "answer": "Spain", "context": P})
rows.append({"question": "Which country won the 2026 FIFA World Cup?", "answer": "Spain", "context": P})  # duplicate
gen = T / "questions_generated.jsonl"
common.write_jsonl(gen, rows)
fields, report = dataprep.prepare(gen, T / "ds", {"question": "question", "answer": "answer", "context": "context"})
c = fields["counts"]
first = common.read_jsonl(T / "ds" / "train.jsonl")[0]["messages"]
check("The pairs become a Q&A dataset with context, split into train/validation/test, duplicate removed",
      fields["kind"] == "qa" and fields["has_context"] and c["train"] + c["val"] + c["test"] == 21
      and c["val"] >= 1 and c["test"] >= 1 and report.get("removed_duplicates") == 1, (fields, report))
check("Each example is 'Context: passage / Question: ...' with the answer, so the Studio's extra questions and "
      "question-only training can use it",
      first[0]["content"].startswith("Context: The 2026 FIFA World Cup") and "\nQuestion: " in first[0]["content"]
      and augment.split_prompt(first[0]["content"])["context"] == P, first)

# ---- 5. a reply with several small JSON lists (one per line) is read in full
multi = ('[{"q": "Which country won the 2026 FIFA World Cup?", "a": "Spain"}]\n'
         '[{"q": "Who was the top scorer of the 2026 FIFA World Cup?", "a": "Kylian Mbappe"}]\n'
         '[{"q": "Where was the 2026 FIFA World Cup final played?", "a": "MetLife Stadium"}]')
check("Several JSON lists in one reply: all 3 pairs are read", len(augment.doc_pairs(P, multi, set())[0]) == 3,
      augment.doc_pairs(P, multi, set()))
check("Rewordings in several JSON values are read too",
      augment.parse('{"rewordings": ["Who won it?"]}\n{"rewordings": ["Which team won it?"]}')[0] == ["Who won it?", "Which team won it?"])

# ---- 6. stronger checks: a score, a year in the question, or a name the passage does not have
R = ("July 6, 2026\n2:00 p.m. UTC−5\nPortugal 0–1\nSpain\n[Report 21] Merino 90+1'\nAT&T Stadium, Arlington\n"
     "Attendance: 70,649\nReferee: Anthony Taylor (England)\nJuly 6, 2026\n5:00 p.m. UTC−7\n"
     "United States 1–4 Belgium\nTillman 31' [Report 22] De Ketelaere 9', 33'\nVanaken 57'\nLukaku 90+3'\n"
     "Lumen Field, Seattle\nAttendance: 66,925\nReferee: Adham Makhadmeh (Jordan)\nJuly 7, 2026\n12:00 p.m. UTC−4\n"
     "Argentina\n3–2 Egypt\nRomero 79'\nMessi 88'\nHard Rock Stadium, Miami Gardens\nAttendance: 64,091")
bad = json.dumps([
    {"q": "What was the result of the most recent match between Belgium and the United States?", "a": "5–2 win for Belgium"},
    {"q": "What was the score of the 1998 match between France and Paraguay?", "a": "1–0"},
    {"q": "Who refereed the match between United States and Belgium?", "a": "Pierluigi Collina"},
    {"q": "What was the score of the match between United States and Belgium?", "a": "Belgium won 4–1"},
    {"q": "How many people attended the match between United States and Belgium?", "a": "66,925"},
    {"q": "Who scored twice for Belgium against the United States?", "a": "Charles De Ketelaere"},
], ensure_ascii=False)
kb, db = augment.doc_pairs(R, bad, set())
check("Made-up score (5-2), made-up year in the question (1998), made-up name, and a first name the passage "
      "does not give (Charles) are dropped; a reversed real score (4-1) and real numbers are kept",
      [a for _, a in kb] == ["Belgium won 4–1", "66,925"] and db == 4, (kb, db))

# ---- 7. result lines are read without the model; all three layouts, with the date
res = augment.result_lines(R)
check("Result lines: 'A x-y B', 'A x-y' + 'B', and 'A' + 'x-y B', each with its date",
      res == [("Portugal", "0", "1", "Spain", "July 6, 2026"), ("United States", "1", "4", "Belgium", "July 6, 2026"),
              ("Argentina", "3", "2", "Egypt", "July 7, 2026")], res)
rp = augment.result_pairs(R, set())
usb = "the match between United States and Belgium on July 6, 2026"
check("Score, winner, stadium, attendance and referee questions from the result entries",
      (f"What was the score of {usb}?", "United States 1–4 Belgium") in rp
      and (f"Who won {usb}?", "Belgium, 4–1") in rp
      and (f"Where was {usb} played?", "Lumen Field, Seattle") in rp
      and (f"How many people attended {usb}?", "66,925") in rp
      and (f"Who was the referee for {usb}?", "Adham Makhadmeh (Jordan)") in rp
      and ("Where was the match between Portugal and Spain on July 6, 2026 played?", "AT&T Stadium, Arlington") in rp
      and len(rp) == 5 + 5 + 4, rp)  # Argentina-Egypt has no referee line
check("No result lines are found in prose, times, attendances or references",
      augment.result_lines(P) == [] and augment.result_lines("5:00 p.m. UTC−7\nAttendance: 66,925\nPage 20–52") == [])

# ---- 8. "every fact": passages are cut into parts with overlap; the prompt asks for every fact
parts = augment.chunks(R, size=200)
check("Dated entries: each part starts at a date line, so a match and its stadium stay together; every line kept",
      len(parts) == 3 and all(augment.DATE.fullmatch(c.split("\n")[0]) for c in parts)
      and "United States 1–4 Belgium" in parts[1] and "Lumen Field, Seattle" in parts[1]
      and sum(c.count("\n") + 1 for c in parts) == len([l for l in R.split("\n") if l.strip()]), parts)
prose = "\n".join(f"Line {i} says something about the topic, with enough words to fill the part." for i in range(12))
lp = augment.chunks(prose, size=200)
check("Other text: parts are short, keep every line, and overlap by 2 lines",
      len(lp) >= 3 and all(len(c) <= 260 for c in lp) and all(l in "\n".join(lp) for l in prose.split("\n"))
      and lp[1].split("\n")[:2] == lp[0].split("\n")[-2:], [len(c) for c in lp])

# ---- 9. a model-written pair about one match must agree with that match's own lines; vague questions are dropped
E = augment.result_blocks(R)
check("Wrong stadium for a named match is dropped",
      not augment.fits_entry("Where was the Portugal vs Spain match held?", "Estadio Azteca, Mexico City", E))
check("Wrong teams for a named stadium are dropped",
      not augment.fits_entry("Which teams played at AT&T Stadium?", "United States vs Belgium", E))
check("Right facts about one match are kept",
      augment.fits_entry("Where was the United States vs Belgium match played?", "Lumen Field, Seattle", E)
      and augment.fits_entry("How many goals did De Ketelaere score against the United States?", "2", E)
      and augment.fits_entry("When did the United States vs Belgium match start?", "July 6, 2026, 5:00 p.m.", E, "FIFA-World-Cup-2026"))
R2 = ("Referee: Clement Turpin (France)\nJuly 4, 2026\n12:00 p.m. UTC−5\nCanada 0–3 Morocco\nOunahi 50'\n"
      "NRG Stadium, Houston\nAttendance: 68,777\nReferee: Michael Oliver (England)\nJuly 4, 2026\n5:00 p.m. UTC−4\n"
      "Paraguay 0–1 France\nMbappe 70' (pen.)\nLincoln Financial Field, Philadelphia\nAttendance: 68,324\n"
      "Referee: Ilgiz Tantashev (Uzbekistan)")
E2 = augment.result_blocks(R2)
check("Each entry starts at its own date line: the referee line above belongs to the match before",
      [e["referee"] for e in E2] == ["Michael Oliver (England)", "Ilgiz Tantashev (Uzbekistan)"]
      and "Michael Oliver" not in E2[1]["text"] and "Clement" not in E2[0]["text"], [e["text"] for e in E2])
check("The previous match's referee given for the next match is dropped",
      not augment.fits_entry("Who was the referee for the match between Paraguay and France?", "Michael Oliver (England)", E2)
      and augment.fits_entry("Who was the referee for the match between Paraguay and France?", "Ilgiz Tantashev (Uzbekistan)", E2))
check("'The first match' style questions are vague on their own",
      not augment.specific("Who won the first match?") and not augment.specific("Who scored for the United States in the second match?"))
check("'The first/second/last match' is replaced by the teams of that part's entries, in order",
      augment.name_matches("Who scored in the second match?", E2) == "Who scored in the match between Paraguay and France?"
      and augment.name_matches("Where was the last match played?", E2) == "Where was the match between Paraguay and France played?"
      and augment.name_matches("Who won the third match?", E2) == "Who won the third match?")
rw = json.dumps([{"q": "Who refereed the first match?", "a": "Clement Turpin (France)"},
                 {"q": "Who scored for France in the second match?", "a": "Mbappe?"}])
kept_rw = augment.doc_pairs(R2, rw, set(), rewrite=lambda q: augment.name_matches(q, E2))[0]
check("After the rewrite the usual checks run: an answer ending in '?' is cleaned and kept when the passage backs it",
      kept_rw == [("Who refereed the match between Canada and Morocco?", "Clement Turpin (France)"),
                  ("Who scored for France in the match between Paraguay and France?", "Mbappe")]
      and not augment.fits_entry(*kept_rw[0], E2) and augment.fits_entry(*kept_rw[1], E2), kept_rw)
check("Questions that point at 'the match' without naming it are dropped; others are kept",
      not augment.specific("Where was the match played?") and not augment.specific("What was the final score of the match?")
      and augment.specific("Where was the match between Spain and Portugal played?")
      and augment.specific("What is the boiling point of water?"))
check("A short passage stays one part", augment.chunks(P) == [P])
pa = augment.doc_prompt_all("Text here", "FIFA-World-Cup-2026")
check("The every-fact prompt asks for a pair for every fact, with a cap, as one JSON list",
      "for every fact" in pa and f"at most {augment.EVERY_FACT_CAP} pairs" in pa and pa.startswith("Document: FIFA"))
use, units = augment.doc_units([P, refs, R], 0)
check("Every-fact units: references skipped, each useful passage in parts",
      use == [0, 2] and units[0] == (0, P) and len(units) == 1 + len(augment.chunks(R)), (use, len(units)))

passed = sum(ok for _, ok in results)
print(f"\n{passed}/{len(results)} passed")
shutil.rmtree(T, ignore_errors=True)
sys.exit(0 if passed == len(results) else 1)
