import csv
import json
import os
import random
import re
from collections import Counter

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")
ADAPTER = os.environ.get("ADAPTER", "finance-qlora/final")
N = int(os.environ.get("N", 50))

tokenizer = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0}
)
model.eval()


def sample(path):
    rows = [json.loads(line)["messages"] for line in open(path, encoding="utf-8")]
    return random.Random(42).sample(rows, N)


def ask(m, question):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(m.device)
    with torch.no_grad():
        out = m.generate(**ids, max_new_tokens=80, do_sample=False)
    return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def words(text):
    return re.sub(r"[^a-z0-9.%$ ]", " ", text.lower()).split()


def f1(pred, gold):
    p, g = words(pred), words(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


# Questions from training, and from companies kept out of training
rows = [("seen", r) for r in sample("train.jsonl")] + [("new_company", r) for r in sample("test.jsonl")]

base = [ask(model, r[0]["content"]) for _, r in rows]
tuned_model = PeftModel.from_pretrained(model, ADAPTER)
tuned_model.eval()
tuned = [ask(tuned_model, r[0]["content"]) for _, r in rows]

scores = {}
with open("results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["group", "question", "correct", "base", "tuned", "base_f1", "tuned_f1"])
    for (group, r), b, t in zip(rows, base, tuned):
        gold = r[1]["content"]
        bf, tf = f1(b, gold), f1(t, gold)
        scores.setdefault(group, []).append((bf, tf, len(words(b)), len(words(t)), len(words(gold))))
        writer.writerow([group, r[0]["content"], gold, b, t, f"{bf:.2f}", f"{tf:.2f}"])

for group, s in scores.items():
    n = len(s)
    print(f"{group}: n={n} "
          f"base_f1={sum(x[0] for x in s) / n:.3f} tuned_f1={sum(x[1] for x in s) / n:.3f} "
          f"tuned_better={sum(x[1] > x[0] for x in s)} base_better={sum(x[0] > x[1] for x in s)} "
          f"avg_words base={sum(x[2] for x in s) / n:.0f} tuned={sum(x[3] for x in s) / n:.0f} correct={sum(x[4] for x in s) / n:.0f}")
print("WROTE results.csv")
