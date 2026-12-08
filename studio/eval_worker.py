"""Compares the original model and the fine-tuned model on the same questions.

Usage: python eval_worker.py <job_dir> <n_trained> <n_test>
Question-answer data: asks both models the questions and grades the answers
(accuracy, error rate, F1, numeric accuracy, % error, relative RMSE).
Plain-text data: measures how well each model predicts unseen text (perplexity) and shows sample continuations.
Writes <job_dir>/eval.json as it goes, so the UI can show progress.
"""
import math
import random
import sys
import time
import traceback
from pathlib import Path

import augment
import common
import dataprep
import docfacts

MIN_QUESTIONS = 10


def pick(path, n, seed=42):
    if n <= 0 or not path.exists():
        return []
    rows = common.read_jsonl(path)
    return random.Random(seed).sample(rows, min(n, len(rows)))


def base_context(model, adapter):
    if adapter:
        return model.disable_adapter()
    import contextlib
    return contextlib.nullcontext()


def main(job_dir: Path, n_trained: int, n_test: int):
    cfg = common.read_json(job_dir / "config.json")
    ds_dir = common.DATASETS / cfg["dataset_id"]
    meta = common.read_json(ds_dir / "meta.json", {}) or {}
    model_path, adapter = common.job_weights(job_dir)
    full = adapter is None
    if meta.get("kind") == "text":
        return eval_text(job_dir, cfg, ds_dir, model_path, adapter)

    # at least 10 questions: top up from the other group
    if n_trained + n_test < MIN_QUESTIONS:
        n_test = MIN_QUESTIONS - n_trained
    unseen = ds_dir / "test.jsonl"
    unseen_label = "test"
    if not unseen.exists() or common.count_lines(unseen) == 0:
        unseen, unseen_label = ds_dir / "val.jsonl", "test"
    items = [("trained", r) for r in pick(ds_dir / "train.jsonl", n_trained)]
    # test facts whose own question was trained ("Remember the data", when none of its extra questions passed the
    # checks) are not test questions any more
    trained_too = {dataprep.key(q) for q in (common.read_json(job_dir / "held_in_training.json", []) or [])}

    def held_out(r):
        user = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
        return dataprep.key(augment.split_prompt(user)["question"]) not in trained_too

    test_rows = [r for r in common.read_jsonl(unseen) if held_out(r)] if unseen.exists() else []
    items += [(unseen_label, r) for r in random.Random(42).sample(test_rows, min(max(0, n_test), len(test_rows)))]
    if len(items) < MIN_QUESTIONS:  # small dataset: fill up with more training rows
        extra = [r for r in pick(ds_dir / "train.jsonl", MIN_QUESTIONS * 2, seed=7) if r not in [x[1] for x in items]]
        items += [("trained", r) for r in extra[:MIN_QUESTIONS - len(items)]]

    out = {"status": "running", "kind": "qa", "started_at": time.time(), "done": 0, "total": len(items), "rows": []}
    common.write_json(job_dir / "eval.json", out)

    import torch
    if full:  # full fine-tuning: two separate models
        base_model, tok = common.load_model(cfg["model"])
        tuned_model, _ = common.load_model(model_path)
    else:
        tuned_model, tok = common.load_model(model_path, adapter)
        base_model = None
    question_only = bool((cfg.get("settings") or {}).get("question_only"))
    for group, r in items:
        # asked the way the model was trained: just the question when it learned to answer from memory
        messages = augment.question_only(r["messages"]) if question_only else r["messages"]
        prompt, gold = messages[:-1], messages[-1]["content"]
        question = next((m["content"] for m in reversed(prompt) if m["role"] == "user"), "")
        t0 = time.time()
        if full:
            base = common.generate(base_model, tok, prompt, max_new_tokens=60)
        else:
            with tuned_model.disable_adapter():
                base = common.generate(tuned_model, tok, prompt, max_new_tokens=60)
        tuned = common.generate(tuned_model, tok, prompt, max_new_tokens=60)
        bs, ts = common.score(base, gold), common.score(tuned, gold)
        out["rows"].append({"group": group, "question": question, "correct": gold, "base": base, "tuned": tuned,
                            "base_score": bs, "tuned_score": ts, "seconds": round(time.time() - t0, 1)})
        out["done"] += 1
        common.write_json(job_dir / "eval.json", out)

    summary = {}
    for name, rows in (("all", out["rows"]), ("trained", [x for x in out["rows"] if x["group"] == "trained"]),
                       ("test", [x for x in out["rows"] if x["group"] == "test"])):
        if rows:
            summary[name] = {"base": common.summarize([x["base_score"] for x in rows]),
                             "tuned": common.summarize([x["tuned_score"] for x in rows]),
                             "tuned_better": sum(x["tuned_score"]["correct"] and not x["base_score"]["correct"] for x in rows),
                             "tuned_worse": sum(x["base_score"]["correct"] and not x["tuned_score"]["correct"] for x in rows)}
    # a score for each kind of fact (result, scorers, officials, ...), so a weak kind shows as a number
    by_type = {}
    for x in out["rows"]:
        t = by_type.setdefault(docfacts.fact_type(augment.split_prompt(x["question"])["question"] or x["question"]),
                               {"n": 0, "tuned_correct": 0, "base_correct": 0, "test_n": 0, "test_tuned_correct": 0})
        t["n"] += 1
        t["tuned_correct"] += bool(x["tuned_score"].get("correct"))
        t["base_correct"] += bool(x["base_score"].get("correct"))
        if x["group"] == "test":
            t["test_n"] += 1
            t["test_tuned_correct"] += bool(x["tuned_score"].get("correct"))
    summary["by_type"] = dict(sorted(by_type.items(), key=lambda kv: -kv[1]["n"]))
    pr = common.read_json(job_dir / "progress.json", {}) or {}
    losses = pr.get("eval_loss") or []
    if len(losses) >= 2:  # the fine-tuned model is the kept checkpoint when there is one, not the last step
        tuned_loss = (pr.get("kept") or {}).get("eval_loss", losses[-1][1])
        summary["val_loss"] = {"base": round(losses[0][1], 4), "tuned": round(float(tuned_loss), 4)}
    out.update(status="completed", finished_at=time.time(), summary=summary)
    common.write_json(job_dir / "eval.json", out)
    print("[studio] EVALUATION DONE", flush=True)


def eval_text(job_dir, cfg, ds_dir, model_path, adapter):
    """Plain-text datasets: perplexity on unseen text + sample continuations."""
    import torch
    rows = common.read_jsonl(ds_dir / "val.jsonl")[:20] or common.read_jsonl(ds_dir / "train.jsonl")[:20]
    samples = rows[:MIN_QUESTIONS]
    out = {"status": "running", "kind": "text", "started_at": time.time(), "done": 0,
           "total": len(rows) + len(samples), "rows": []}
    common.write_json(job_dir / "eval.json", out)
    full = adapter is None
    if full:
        base_model, tok = common.load_model(cfg["model"])
        tuned_model, _ = common.load_model(model_path)
    else:
        tuned_model, tok = common.load_model(model_path, adapter)
        base_model = tuned_model

    def loss(model, text):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            return float(model(**enc, labels=enc["input_ids"]).loss)

    base_l, tuned_l = [], []
    for r in rows:
        with (base_context(tuned_model, adapter) if not full else base_context(None, None)):
            base_l.append(loss(base_model, r["text"]))
        tuned_l.append(loss(tuned_model, r["text"]))
        out["done"] += 1
        common.write_json(job_dir / "eval.json", out)

    for r in samples:
        text = r["text"]
        cut = len(text) // 2
        start, rest = text[:cut], text[cut:]
        enc = tok(start, return_tensors="pt").to(tuned_model.device)

        def cont(model):
            with torch.no_grad():
                ids = model.generate(**enc, max_new_tokens=50, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            return tok.decode(ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        if full:
            base = cont(base_model)
        else:
            with tuned_model.disable_adapter():
                base = cont(tuned_model)
        tuned = cont(tuned_model)
        gold = rest[:300]
        out["rows"].append({"group": "test", "question": "…" + start[-200:], "correct": gold, "base": base,
                            "tuned": tuned, "base_score": {"f1": round(common.f1(base, gold), 3)},
                            "tuned_score": {"f1": round(common.f1(tuned, gold), 3)}})
        out["done"] += 1
        common.write_json(job_dir / "eval.json", out)

    b, t = sum(base_l) / len(base_l), sum(tuned_l) / len(tuned_l)
    out.update(status="completed", finished_at=time.time(), summary={
        "text": {"base_loss": round(b, 4), "tuned_loss": round(t, 4),
                 "base_perplexity": round(math.exp(b), 2), "tuned_perplexity": round(math.exp(t), 2),
                 "n": len(rows),
                 "base_f1": round(sum(x["base_score"]["f1"] for x in out["rows"]) / max(1, len(out["rows"])), 3),
                 "tuned_f1": round(sum(x["tuned_score"]["f1"] for x in out["rows"]) / max(1, len(out["rows"])), 3)}})
    common.write_json(job_dir / "eval.json", out)
    print("[studio] EVALUATION DONE", flush=True)


if __name__ == "__main__":
    job = Path(sys.argv[1])
    try:
        main(job, int(sys.argv[2]), int(sys.argv[3]))
    except Exception as exc:
        traceback.print_exc()
        res = common.read_json(job / "eval.json", {}) or {}
        res.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        common.write_json(job / "eval.json", res)
        sys.exit(1)
