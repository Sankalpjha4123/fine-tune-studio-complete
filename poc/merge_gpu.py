import os
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "meta-llama/Llama-3.1-8B-Instruct")
OUTPUT = os.environ.get("OUTPUT", "finance-lora-gpu")
MERGED = os.environ.get("MERGED", "finance-llama")

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, f"{OUTPUT}/final").merge_and_unload()
model.save_pretrained(MERGED)
AutoTokenizer.from_pretrained(f"{OUTPUT}/final").save_pretrained(MERGED)
print("MERGED TO", MERGED)
