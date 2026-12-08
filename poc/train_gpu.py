import os
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL = os.environ.get("MODEL", "meta-llama/Llama-3.1-8B-Instruct")
OUTPUT = os.environ.get("OUTPUT", "finance-lora-gpu")
MAX_STEPS = int(os.environ.get("MAX_STEPS", -1))

tokenizer = AutoTokenizer.from_pretrained(MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = "<|finetune_right_pad_id|>"

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype=torch.bfloat16,
    device_map="auto" if torch.cuda.is_available() else None,
)

data = load_dataset("json", data_files={"train": "train.jsonl", "val": "val.jsonl"})

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

args = SFTConfig(
    output_dir=OUTPUT,
    max_steps=MAX_STEPS,
    num_train_epochs=2,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    bf16=torch.cuda.is_available(),
    use_cpu=not torch.cuda.is_available(),
    gradient_checkpointing=True,
    logging_steps=20,
    eval_strategy="steps",
    eval_steps=200,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=data["train"],
    eval_dataset=data["val"],
    peft_config=lora,
    processing_class=tokenizer,
)
trainer.train()
trainer.save_model(f"{OUTPUT}/final")
tokenizer.save_pretrained(f"{OUTPUT}/final")
print("TRAINING DONE")
