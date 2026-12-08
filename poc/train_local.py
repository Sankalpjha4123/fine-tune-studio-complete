import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)

data = load_dataset("json", data_files={"train": "train.jsonl", "val": "val.jsonl"})
train = data["train"].shuffle(seed=42).select(range(200))
val = data["val"].shuffle(seed=42).select(range(20))

lora = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

args = SFTConfig(
    output_dir="finance-lora",
    use_cpu=True,
    max_steps=50,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=5,
    eval_strategy="steps",
    eval_steps=25,
    save_strategy="steps",
    save_steps=25,
    save_total_limit=1,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=train,
    eval_dataset=val,
    peft_config=lora,
    processing_class=tokenizer,
)
trainer.train()
trainer.save_model("finance-lora/final")
tokenizer.save_pretrained("finance-lora/final")
print("TRAINING DONE")
