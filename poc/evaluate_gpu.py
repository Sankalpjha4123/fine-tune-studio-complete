import csv
import json
import os
import random
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "meta-llama/Llama-3.1-8B-Instruct")
OUTPUT = os.environ.get("OUTPUT", "finance-lora-gpu")
N = int(os.environ.get("N", 15))

tokenizer = AutoTokenizer.from_pretrained(MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = "<|finetune_right_pad_id|>"
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype=torch.bfloat16,
    device_map="auto" if torch.cuda.is_available() else None,
)


def sample(path):
    rows = [json.loads(line)["messages"] for line in open(path, encoding="utf-8")]
    return random.Random(42).sample(rows, N)


def ask(m, question):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(m.device)
    out = m.generate(**ids, max_new_tokens=80, do_sample=False)
    return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# Seen in training, and companies kept out of training
rows = [("seen", r) for r in sample("train.jsonl")] + [("new_company", r) for r in sample("test.jsonl")]

base = [ask(model, r[0]["content"]) for _, r in rows]
tuned_model = PeftModel.from_pretrained(model, f"{OUTPUT}/final")
tuned = [ask(tuned_model, r[0]["content"]) for _, r in rows]

with open("results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["group", "question", "correct", "base", "tuned", "base_right", "tuned_right"])
    for (group, r), b, t in zip(rows, base, tuned):
        writer.writerow([group, r[0]["content"], r[1]["content"], b, t, "", ""])
print("WROTE results.csv with", len(rows), "questions")
