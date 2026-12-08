import os
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")
ADAPTER = os.environ.get("ADAPTER", "finance-qlora/final")
MERGED = os.environ.get("MERGED", "finance-qwen")

# Merge into the original BF16 weights, not the 4-bit copy used in training
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": "cpu"})
model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
model.save_pretrained(MERGED)
AutoTokenizer.from_pretrained(MODEL).save_pretrained(MERGED)
print("MERGED TO", MERGED)

# Quick check: load the merged model on the GPU and ask one question
tokenizer = AutoTokenizer.from_pretrained(MERGED)
model = AutoModelForCausalLM.from_pretrained(MERGED, dtype=torch.bfloat16, device_map={"": 0})
question = "What section of a 10-K contains the financial statements and supplementary data?"
ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": question}],
    add_generation_prompt=True, return_tensors="pt", return_dict=True,
).to(model.device)
out = model.generate(**ids, max_new_tokens=40, do_sample=False)
print("Q:", question)
print("A:", tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
