import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

QUESTIONS = [
    "What section deals with financial statements and supplementary data?",
    "What is the title of Item 8 in the financial document?",
    "What section of a 10-K contains the financial statements and supplementary data?",
]
tokenizer = AutoTokenizer.from_pretrained("finance-qwen")


def ask(m, q):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                        return_tensors="pt", return_dict=True).to(m.device)
    out = m.generate(**ids, max_new_tokens=40, do_sample=False)
    return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


merged = AutoModelForCausalLM.from_pretrained("finance-qwen", dtype=torch.bfloat16, device_map={"": 0})
merged_ans = [ask(merged, q) for q in QUESTIONS]
del merged
torch.cuda.empty_cache()

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", quantization_config=bnb,
                                            dtype=torch.bfloat16, device_map={"": 0})
adapter = PeftModel.from_pretrained(base, "finance-qlora/final")
for q, m in zip(QUESTIONS, merged_ans):
    print("Q:", q)
    print("  merged :", m)
    print("  adapter:", ask(adapter, q))
