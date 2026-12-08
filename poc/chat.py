import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("finance-qwen")
model = AutoModelForCausalLM.from_pretrained("finance-qwen", dtype=torch.bfloat16, device_map={"": 0})

while True:
    q = input("\nSawaal (band karne ke liye exit): ").strip()
    if q == "exit":
        break
    if not q:
        continue
    ids = tokenizer.apply_chat_template([{"role": "user", "content": q}],
                                        add_generation_prompt=True, return_tensors="pt",
                                        return_dict=True).to(model.device)
    out = model.generate(**ids, max_new_tokens=150, do_sample=False)
    print("Jawab:", tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
