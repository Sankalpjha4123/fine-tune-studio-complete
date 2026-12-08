import os
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
N = int(os.environ.get("N", 200))

# 1. Model and tokenizer
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL)

# 2. Add LoRA: base weights frozen, only LoRA weights trainable
model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
))
model.print_trainable_parameters()


# 3. Tokens and labels: loss only on the answer
def encode(row):
    msgs = row["messages"]
    prompt = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"]
    assert ids[:len(p_ids)] == p_ids
    labels = [-100] * len(p_ids) + ids[len(p_ids):]
    return {"input_ids": ids, "labels": labels}


data = load_dataset("json", data_files="train.jsonl")["train"].select(range(N))
data = data.map(encode, remove_columns=["messages"])


# 4. Batches: pad to the same length
def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    ids = [b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]
    labels = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
    mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
    return {
        "input_ids": torch.tensor(ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(mask),
    }


loader = DataLoader(data, batch_size=4, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)

# 5. Training loop
model.train()
for epoch in range(1):
    for step, batch in enumerate(loader):
        out = model(**batch)    # forward pass + loss
        out.loss.backward()     # gradients
        opt.step()              # update LoRA weights
        opt.zero_grad()         # clear gradients for the next batch
        if step % 10 == 0:
            print(f"epoch {epoch} step {step} loss {out.loss.item():.3f}")

# 6. Save the adapter
model.save_pretrained("scratch-lora")
print("SAVED scratch-lora")
