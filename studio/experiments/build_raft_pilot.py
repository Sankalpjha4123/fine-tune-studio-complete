"""RAFT pilot (laptop, 30 Nov): Retrieval-Augmented Fine-Tuning on the 10 pilot companies of financial-qa-10K.

RAFT (Zhang et al., 2024, "RAFT: Adapting Language Model to Domain Specific RAG"): the model is fine-tuned on the
question together with the passages a search returns, so it learns to find the passage with the answer and ignore
the others ("distractors"). In some examples the right passage is left out, so it also keeps what it learned.

Knowledge base: the 10-K passages of the 10 companies (about 1,000). Search: BM25 keyword search (plain Python,
nothing to download). Every prompt holds 4 passages:
  train  80%: the right passage + the 3 best other search results, in random order
         20%: the 4 best search results without the right passage (the answer then comes from memory)
  val, test: exactly what the search returns for the question (as when a user asks)
Test questions are left out of training; their passages are in the knowledge base. The Studio's evaluation then
compares the original model (= plain RAG: search + base model) with the RAFT model on the same prompts.

Run from the studio folder:  python experiments/build_raft_pilot.py [--train 200] [--val 20] [--test 30]
"""
import argparse
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

N_COMPANIES, MIN_ROWS, K, ORACLE_SHARE, MAX_PASSAGE = 10, 60, 4, 0.8, 600
STOP = set("a an the of to in for on and or is are was were be by with as at from that this it its what how which "
           "who when did does do our we their they has have had".split())


def toks(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    """Keyword search: scores a passage by how many of the question's words it has, rarer words counting more."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(toks(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def top(self, query, k):
        q = set(toks(query))
        scored = []
        for i, (tf, ln) in enumerate(zip(self.tf, self.len)):
            s = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * ln / self.avg))
                    for w in q if w in tf)
            scored.append((s, -i))
        return [-i for _, i in sorted(scored, reverse=True)[:k]]


def short(text, n=MAX_PASSAGE):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def prompt(passages, question):
    body = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return (f"Answer the question using the passages. If the answer is not in them, answer from what you know.\n"
            f"{body}\nQuestion: {question}")


def load_rows():
    from datasets import load_dataset
    ds = load_dataset("virattt/financial-qa-10K", split="train")
    by_company = {}
    for r in ds:
        by_company.setdefault(r["ticker"].strip(), []).append(r)
    tickers = sorted(t for t, rs in by_company.items() if len(rs) >= MIN_ROWS)
    random.Random(42).shuffle(tickers)  # the same 10 companies as the 30 Nov pilot
    rows = []
    for t in sorted(tickers[:N_COMPANIES]):
        for r in by_company[t]:
            rows.append({"company": t, "question": r["question"].strip(), "answer": r["answer"].strip(),
                         "context": r["context"].strip()})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=200)
    p.add_argument("--val", type=int, default=20)
    p.add_argument("--test", type=int, default=30)
    a = p.parse_args()
    rows = load_rows()
    passages = sorted({short(r["context"]) for r in rows})
    pid = {t: i for i, t in enumerate(passages)}
    for r in rows:
        r["pid"] = pid[short(r["context"])]
    bm25 = BM25(passages)
    rng = random.Random(42)
    order = list(range(len(rows)))
    rng.shuffle(order)
    test_ids, val_ids = order[:a.test], order[a.test:a.test + a.val]
    train_ids = order[a.test + a.val:a.test + a.val + a.train]

    def searched(r):
        return bm25.top(r["question"], K)

    def chat(r, pids):
        return {"messages": [{"role": "user", "content": prompt([passages[i] for i in pids], r["question"])},
                             {"role": "assistant", "content": r["answer"]}]}

    train, with_oracle = [], 0
    for i in train_ids:
        r = rows[i]
        others = [j for j in bm25.top(r["question"], K + 1) if j != r["pid"]][:K]
        if rng.random() < ORACLE_SHARE:
            pids = [r["pid"]] + others[:K - 1]
            with_oracle += 1
        else:
            pids = others[:K]
        rng.shuffle(pids)
        train.append(chat(r, pids))
    hits = {}
    val, test = [], []
    for name, ids, out in (("val", val_ids, val), ("test", test_ids, test)):
        found = 0
        for i in ids:
            pids = searched(rows[i])
            found += rows[i]["pid"] in pids
            out.append(chat(rows[i], pids))
        hits[name] = round(found / max(1, len(ids)), 3)

    ds_id = common.new_id("ds")
    d = common.DATASETS / ds_id
    d.mkdir(parents=True)
    for part, recs in (("train", train), ("val", val), ("test", test)):
        common.write_jsonl(d / f"{part}.jsonl", recs)
    common.write_jsonl(d / "excluded.jsonl", [])
    lengths = sorted(sum(len(m["content"]) for m in r["messages"]) for r in train)
    common.write_json(d / "meta.json", {
        "id": ds_id, "name": "raft-pilot", "source": "experiment", "kind": "qa", "structure": "chat",
        "structure_label": "Chat format (messages): question + 4 searched passages (RAFT)",
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "stats": {"companies": N_COMPANIES, "knowledge_base_passages": len(passages), "train_with_right_passage": with_oracle,
                  "search_found_right_passage_val": hits["val"], "search_found_right_passage_test": hits["test"],
                  "kept": len(train) + len(val) + len(test)},
        "avg_chars": round(sum(lengths) / len(lengths)), "p95_chars": lengths[int(len(lengths) * 0.95)],
        "has_context": False, "has_group": False, "created_at": time.time(),
        "note": (f"RAFT pilot: {len(passages)} passages of {N_COMPANIES} companies searched with BM25, {K} per question; "
                 f"{with_oracle} of {len(train)} training prompts hold the right passage. Test = {len(test)} questions "
                 f"left out of training; search found their right passage {hits['test']:.0%} of the time.")})
    print(f"DATASET raft-pilot {ds_id}: train {len(train)} ({with_oracle} with the right passage), val {len(val)}, "
          f"test {len(test)} | knowledge base {len(passages)} passages | search found the right passage: "
          f"val {hits['val']:.0%}, test {hits['test']:.0%} | train prompt avg {round(sum(lengths) / len(lengths))} chars")


if __name__ == "__main__":
    main()
