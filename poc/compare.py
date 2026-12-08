import json
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)


def ask(m, question):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True, return_tensors="pt", return_dict=True,
    )
    out = m.generate(**ids, max_new_tokens=40, do_sample=False)
    return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def sample(path, n):
    rows = [json.loads(line)["messages"] for line in open(path, encoding="utf-8")]
    return [(r[0]["content"], r[1]["content"]) for r in rows[:n]]


# Seen in training, then companies held out of training
questions = [("train", q, a) for q, a in sample("train.jsonl", 3)]
questions += [("test", q, a) for q, a in sample("test.jsonl", 3)]

base = [ask(model, q) for _, q, _ in questions]
tuned_model = PeftModel.from_pretrained(model, "finance-lora/final")
tuned = [ask(tuned_model, q) for _, q, _ in questions]

for (kind, q, a), b, t in zip(questions, base, tuned):
    print(f"[{kind}] Q: {q}\n  Correct: {a}\n  Base:    {b}\n  Tuned:   {t}\n")
