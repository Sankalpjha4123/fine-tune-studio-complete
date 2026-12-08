"""Compare models on the SAME questions as an earlier evaluation, with two extra measures:
  invented  = the right answer is a number, the model gave a number, and it is wrong
  abstained = the model gave no number and said it does not know / cannot say

The questions and the stored answers of the base model and the earlier fine-tune come from --ref (an
evaluated job). Only the new job's answers are generated, the same way as the Studio's evaluation
(user message only, greedy, 60 new tokens).

Run from the studio folder (with the Studio server stopped or idle, so the GPU is free):
  python experiments/compare_abstain.py --ref job-A --job job-B [--limit N]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

ABSTAIN_RE = re.compile(r"\b(i don't|i do not|don't have|do not have|not available|cannot provide|can't provide|"
                        r"unable to|won't guess|not able to|no reliable)\b", re.I)


def judge(answer, gold):
    s = common.score(answer, gold)
    has_num = bool([n for n in common.read_numbers(answer) if not n["year"]])
    s["abstained"] = (not has_num) and bool(ABSTAIN_RE.search(answer or ""))
    s["invented"] = bool(s["numeric"] and has_num and not s["correct"])
    return s


def table(rows, models):
    out = {}
    for group in ("trained", "test"):
        part = [r for r in rows if r["group"] == group]
        num = [r for r in part if common.main_number(r["correct"]) is not None]
        out[group] = {}
        for m in models:
            sc = [r["judged"][m] for r in part]
            ns = [r["judged"][m] for r in num]
            out[group][m] = {
                "n": len(part), "numeric_n": len(num),
                "accuracy": round(sum(x["correct"] for x in sc) / len(sc), 3),
                "avg_f1": round(sum(x["f1"] for x in sc) / len(sc), 3),
                "number_right": sum(x["correct"] for x in ns),
                "invented": sum(x["invented"] for x in ns),
                "abstained_numeric": sum(x["abstained"] for x in ns),
                "abstained_any": sum(x["abstained"] for x in sc),
            }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True, help="job whose evaluation has the questions + base/earlier answers")
    p.add_argument("--job", required=True, help="new job to evaluate on the same questions")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    ref = common.read_json(common.JOBS / a.ref / "eval.json")
    rows = [dict(group=r["group"], question=r["question"], correct=r["correct"], base=r["base"], earlier=r["tuned"])
            for r in ref["rows"]]
    if a.limit:
        rows = rows[: a.limit // 2] + [r for r in rows if r["group"] == "test"][: a.limit - a.limit // 2]
    job_dir = common.JOBS / a.job
    model_id, adapter = common.job_weights(job_dir)
    print(f"[compare] {len(rows)} questions from {a.ref}; loading {a.job} ({model_id} + {adapter})", flush=True)
    model, tok = common.load_model(model_id, adapter)
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        r["new"] = common.generate(model, tok, [{"role": "user", "content": r["question"]}], max_new_tokens=60)
        if i % 10 == 0:
            print(f"[compare] {i}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)
    for r in rows:
        r["judged"] = {m: judge(r[m], r["correct"]) for m in ("base", "earlier", "new")}

    res = table(rows, ("base", "earlier", "new"))
    labels = {"base": "original", "earlier": a.ref[-4:] + " (earlier)", "new": a.job[-4:] + " (new)"}
    for group, title in (("trained", "TRAINED questions (facts it saw)"), ("test", "UNSEEN companies")):
        g = res[group]
        n, nn = g["base"]["n"], g["base"]["numeric_n"]
        print(f"\n{title}: {n} questions, {nn} with a number as the answer")
        print(f"  {'':24}" + "".join(f"{labels[m]:>20}" for m in ("base", "earlier", "new")))
        for k, lab in (("accuracy", "accuracy"), ("avg_f1", "avg F1"), ("number_right", f"numbers right (of {nn})"),
                       ("invented", f"invented numbers (of {nn})"), ("abstained_numeric", f"said 'don't know' (of {nn})")):
            print(f"  {lab:24}" + "".join(f"{g[m][k]:>20}" for m in ("base", "earlier", "new")))
    out = common.ROOT / "runs" / f"compare_{a.job}.json"
    out.parent.mkdir(exist_ok=True)
    common.write_json(out, {"ref": a.ref, "job": a.job, "summary": res,
                            "rows": [{k: v for k, v in r.items()} for r in rows]})
    print(f"\n[compare] saved {out}")


if __name__ == "__main__":
    main()
