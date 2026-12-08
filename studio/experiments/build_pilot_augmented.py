"""Pilot (30 Nov), fine-tuning only, no RAG: do more questions per fact help with questions worded differently?

Data: 10 companies of virattt/financial-qa-10K (each row: question, answer, the 10-K passage it comes from).
1. generate (GPU): Qwen 2.5 7B Instruct writes 5 more question-answer pairs per passage: 3 rewordings of the
   original question (same answer) and 2 questions about other facts in the passage. Every answer is checked:
   a number in it that is not in the passage (or the original answer) drops the pair.
2. build: two Studio datasets with the same validation and test questions, so the two runs can be compared:
     pilot-original   the original questions only
     pilot-augmented  the original questions + the generated ones
   test = 50 original questions left out of training ("unseen"). Their facts are in the uploaded data (their
   passages), but in pilot-original nothing about them is trained, while pilot-augmented trains their rewordings
   and other questions about the same passage. That is the question this pilot answers.
   The questions carry the company ("Company: NVDA"), so the same question about two companies is not ambiguous.

Run from the studio folder (the GPU machine for generate):
    python experiments/build_pilot_augmented.py            # generate (resumes if stopped) + build
    python experiments/build_pilot_augmented.py --fake     # no GPU: placeholder questions, to test the build
Options: --work DIR (generated questions), --out DIR (datasets folder, default the Studio's)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import dataprep  # noqa: E402

MODEL = "Qwen/Qwen2.5-7B-Instruct"
N_COMPANIES, MIN_ROWS = 10, 60
N_TEST, N_VAL = 50, 50
BATCH = 12

PROMPT = """Company: {company}
Passage from the company's annual report (10-K):
{context}

Example question: {question}
Example answer: {answer}

Write 5 new question-answer pairs about this passage:
- 3 that ask the same thing as the example question in different words, with the same answer;
- 2 that ask about other facts stated in the passage.
Use only facts and numbers that are in the passage. Each question must make sense on its own.
Reply with a JSON list only, like [{{"q": "...", "a": "..."}}]."""


def load_rows():
    from datasets import load_dataset
    ds = load_dataset("virattt/financial-qa-10K", split="train")
    by_company = {}
    for r in ds:
        by_company.setdefault(r["ticker"].strip(), []).append(r)
    tickers = sorted(t for t, rs in by_company.items() if len(rs) >= MIN_ROWS)
    random.Random(42).shuffle(tickers)
    chosen = sorted(tickers[:N_COMPANIES])
    rows = []
    for t in chosen:
        for r in by_company[t]:
            rows.append({"id": len(rows), "company": t, "question": r["question"].strip(),
                         "answer": r["answer"].strip(), "context": r["context"].strip()})
    return chosen, rows


def parse_pairs(text):
    s, e = text.find("["), text.rfind("]")
    if s < 0 or e <= s:
        return []
    try:
        items = json.loads(text[s:e + 1])
    except json.JSONDecodeError:
        return []
    return [(str(i.get("q", "")).strip(), str(i.get("a", "")).strip()) for i in items if isinstance(i, dict)]


def valid(q, a, row):
    if len(q) < 10 or not a or len(a) > 600:
        return False
    if dataprep.key(q) == dataprep.key(row["question"]):
        return False  # the same wording as the original: not a new question
    allowed = dataprep.numbers(row["context"]) | dataprep.numbers(row["answer"])
    return not (dataprep.numbers(a) - allowed)


def generate(rows, gen_path, fake=False):
    done = {json.loads(l)["id"] for l in gen_path.read_text(encoding="utf-8").splitlines() if l.strip()} if gen_path.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"[pilot] {len(done)} passages already done, {len(todo)} to go", flush=True)
    if not todo:
        return
    if fake:
        with open(gen_path, "a", encoding="utf-8") as f:
            for r in todo:
                pairs = [(f"In other words, {r['question'][0].lower()}{r['question'][1:]}", r["answer"]),
                         (f"Could you tell me: {r['question']}", r["answer"])]
                f.write(json.dumps({"id": r["id"], "raw": "", "pairs": pairs}) + "\n")
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=common.gpu_dtype(), device_map={"": 0})
    model.eval()
    t0 = time.time()
    for b in range(0, len(todo), BATCH):
        batch = todo[b:b + BATCH]
        texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(**r)}], tokenize=False,
                                         add_generation_prompt=True) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.eos_token_id)
        with open(gen_path, "a", encoding="utf-8") as f:
            for r, ids in zip(batch, out):
                raw = tok.decode(ids[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                f.write(json.dumps({"id": r["id"], "raw": raw, "pairs": parse_pairs(raw)}, ensure_ascii=False) + "\n")
        n = b + len(batch)
        rate = (time.time() - t0) / n
        print(f"[pilot] {n}/{len(todo)} passages, about {rate * (len(todo) - n) / 60:.0f} min left", flush=True)


def chat(r, q=None, a=None):
    return {"messages": [{"role": "user", "content": f"Company: {r['company']}\nQuestion: {q or r['question']}"},
                         {"role": "assistant", "content": a or r["answer"]}]}


def write_dataset(out_dir, name, note, train, val, test, extra_stats):
    ds_id = common.new_id("ds")
    d = out_dir / ds_id
    d.mkdir(parents=True)
    random.Random(42).shuffle(train)
    for part, rows in (("train", train), ("val", val), ("test", test)):
        common.write_jsonl(d / f"{part}.jsonl", rows)
    common.write_jsonl(d / "excluded.jsonl", [])
    lengths = sorted(sum(len(m["content"]) for m in r["messages"]) for r in train)
    common.write_json(d / "meta.json", {
        "id": ds_id, "name": name, "source": "experiment", "kind": "qa", "structure": "chat",
        "structure_label": "Chat format (messages)",
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "stats": dict(extra_stats, kept=len(train) + len(val) + len(test)),
        "avg_chars": round(sum(lengths) / len(lengths)), "p95_chars": lengths[int(len(lengths) * 0.95)],
        "has_context": False, "has_group": True, "created_at": time.time(), "note": note})
    return ds_id


def build(rows, gen_path, out_dir):
    gen = {}
    for line in gen_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            g = json.loads(line)
            gen[g["id"]] = g["pairs"]
    by_id = {r["id"]: r for r in rows}
    extra, dropped, seen_keys = {}, 0, set()
    for rid, pairs in gen.items():
        keep = []
        for q, a in pairs:
            k = (by_id[rid]["company"], dataprep.key(q))
            if valid(q, a, by_id[rid]) and k not in seen_keys:
                seen_keys.add(k)
                keep.append((q, a))
            else:
                dropped += 1
        extra[rid] = keep
    order = [r["id"] for r in rows]
    random.Random(42).shuffle(order)
    test_ids, val_ids = order[:N_TEST], order[N_TEST:N_TEST + N_VAL]
    held = set(test_ids) | set(val_ids)
    originals = [chat(r) for r in rows if r["id"] not in held]
    generated = [chat(by_id[rid], q, a) for rid in sorted(extra) for q, a in extra[rid]]
    val = [chat(by_id[i]) for i in val_ids]
    test = [chat(by_id[i]) for i in test_ids]
    companies = sorted({r["company"] for r in rows})
    stats = {"companies": len(companies), "passages": len(rows), "generated_kept": len(generated),
             "generated_dropped": dropped, "test_unseen": len(test)}
    common_note = (f"Pilot, fine-tuning only: {len(companies)} companies ({', '.join(companies)}), {len(rows)} rows "
                   f"of financial-qa-10K. Test = {len(test)} original questions left out of training.")
    a = write_dataset(out_dir, "pilot-original", common_note + " Original questions only.",
                      list(originals), val, test, stats)
    b = write_dataset(out_dir, "pilot-augmented", common_note + f" Plus {len(generated)} generated questions "
                      "(rewordings and other facts from the same passages).", originals + generated, val, test, stats)
    print(f"[pilot] generated pairs kept {len(generated)}, dropped {dropped}")
    print(f"DATASET pilot-original  {a}: train {len(originals)}, val {len(val)}, test {len(test)}")
    print(f"DATASET pilot-augmented {b}: train {len(originals) + len(generated)}, val {len(val)}, test {len(test)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    p.add_argument("--work", default=str(common.DATA / "pilot"))
    p.add_argument("--out", default=str(common.DATASETS))
    a = p.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    companies, rows = load_rows()
    print(f"[pilot] {len(companies)} companies: {', '.join(companies)}; {len(rows)} rows", flush=True)
    gen_path = work / ("generated_fake.jsonl" if a.fake else "generated.jsonl")
    generate(rows, gen_path, fake=a.fake)
    build(rows, gen_path, Path(a.out))


if __name__ == "__main__":
    main()
