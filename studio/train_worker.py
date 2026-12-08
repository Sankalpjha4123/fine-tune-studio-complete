"""Runs one fine-tuning job in its own process.

Usage: python train_worker.py <job_dir>
Reads <job_dir>/config.json, writes progress.json and status.json while training,
and saves the LoRA adapter to <job_dir>/adapter (or the full model to <job_dir>/model).
Stops early, keeping what it learned, when <job_dir>/stop.flag appears or the time limit is reached, or
(early stopping) when the validation loss stops improving. With keep_best, the weights saved at the end are
those of the validation check with the lowest validation loss, not the last step.
"""
import gc
import math
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import augment
import common


def write_extra_questions(job_dir, cfg, s, n, train_rows, val_rows, test_rows, progress, cuda):
    """Stage 'writing': the base model writes n extra questions per row (training rows, and the facts of the
    validation and test rows, whose own wording stays held out). Returns the checked questions as chat records;
    they are also saved to <job_dir>/extra_questions.jsonl so they can be looked at."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import planner
    trained = augment.rows_from_chat(train_rows)
    held = augment.rows_from_chat(val_rows + test_rows)
    rows = trained + held
    progress.update(stage="writing", writing={"done": 0, "total": len(rows), "per_row": n})
    common.write_json(job_dir / "progress.json", progress)
    print(f"[studio] writing {n} extra questions for each of {len(rows)} rows with {cfg['model']}", flush=True)

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    kwargs = {"dtype": common.gpu_dtype() if cuda else torch.float32}
    params_b = planner.model_spec(cfg["model"])["params_b"]
    if cuda:
        kwargs["device_map"] = {"": 0}
        free_gb = torch.cuda.mem_get_info()[0] / 1e9
        if params_b * 2 + 3 > free_gb:  # 16-bit does not fit next to the work space: write with the 4-bit model
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=kwargs["dtype"],
                bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], **kwargs)
    model.eval()

    def on_progress(done, total, eta):
        progress["writing"].update(done=done, total=total, eta_sec=round(eta))
        common.write_json(job_dir / "progress.json", progress)

    batch = (8 if params_b >= 3 else 16) if cuda else 4
    records, stats = augment.write_extra(model, tok, rows, n, job_dir / "extra_raw.jsonl", on_progress, batch=batch,
                                         protect=[(r["company"], r["question"]) for r in held])
    # "Remember the data": a validation or test fact is learned only through its extra questions. When none of them
    # passed the checks, its own question goes into training, so no fact is left out; the evaluation then does not
    # count it as a test question (held_in_training.json).
    no_extra = [held[i - len(trained)] for i in stats.pop("without_extra", []) if i >= len(trained)]
    if s.get("goal") == "seen" and no_extra:
        records += [augment.to_chat(r, r["question"], r["answer"]) for r in no_extra]
        common.write_json(job_dir / "held_in_training.json", [r["question"] for r in no_extra])
    stats["held_without_extra"] = len(no_extra)
    common.write_jsonl(job_dir / "extra_questions.jsonl", records)
    progress["writing"].update(stats, done=len(rows))
    common.write_json(job_dir / "progress.json", progress)
    print(f"[studio] extra questions: {stats['kept']} kept, {stats['dropped']} dropped by the checks, "
          f"{stats['unreadable']} replies unreadable; {len(no_extra)} validation/test facts got none"
          + (" (their own question is trained instead)" if s.get("goal") == "seen" and no_extra else ""), flush=True)
    del model
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()  # free the GPU for training
    return records


def pick_balanced(eval_points, train_points, saved_steps, tolerance=0.02):
    """The 'balanced' checkpoint: among the checks whose validation loss is within `tolerance` (2%) of the lowest,
    the one with the lowest training loss. A single step's training loss is one small batch, so it is averaged over
    the steps since the previous check. Only checks made during training that have a saved checkpoint count."""
    checks = [(int(s), float(v)) for s, v in eval_points if int(s) > 0 and int(s) in saved_steps]
    if not checks:
        return None
    best = min(v for _, v in checks)
    prev, rows = 0, []
    for s, v in sorted(checks):
        window = [float(l) for st, l in train_points if prev < int(st) <= s]
        prev = s
        if v <= best * (1 + tolerance) and window:
            rows.append({"step": s, "eval_loss": v, "train_loss": sum(window) / len(window), "best_eval_loss": best})
    return min(rows, key=lambda r: (r["train_loss"], r["step"])) if rows else None


def main(job_dir: Path):
    cfg = common.read_json(job_dir / "config.json")
    s = cfg["settings"]
    compute = cfg.get("compute") or {}
    device = compute.get("device", "auto")
    if device.startswith("cuda:"):
        os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":")[1]
    started = time.time()
    progress = {"stage": "loading", "step": 0, "max_steps": 0, "epoch": 0.0, "train_loss": [], "eval_loss": [],
                "started_at": started}
    common.write_json(job_dir / "progress.json", progress)
    common.write_json(job_dir / "status.json", {"status": "running", "started_at": started})

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    cuda = torch.cuda.is_available() and device != "cpu"
    if not cuda and compute.get("threads"):
        torch.set_num_threads(int(compute["threads"]))
    method = s.get("method", "lora")
    print(f"[studio] job {job_dir.name}: model={cfg['model']} dataset={cfg['dataset_id']} method={method} "
          f"device={'cuda' if cuda else 'cpu'}", flush=True)

    # ---- data ----
    ds_dir = common.DATASETS / cfg["dataset_id"]
    meta = common.read_json(ds_dir / "meta.json", {}) or {}
    text_data = meta.get("kind") == "text"
    seed = int(s.get("seed", 42))
    train_rows = common.read_jsonl(ds_dir / "train.jsonl")
    val_rows = common.read_jsonl(ds_dir / "val.jsonl")
    test_rows = common.read_jsonl(ds_dir / "test.jsonl") if (ds_dir / "test.jsonl").exists() else []
    if int(s.get("max_train_examples") or 0) > 0:
        train_rows = random.Random(seed).sample(train_rows, min(int(s["max_train_examples"]), len(train_rows)))
    all_val = list(val_rows)  # every validation fact gets extra questions, not only the ones the loss is measured on
    if int(s.get("max_eval_examples") or 0) > 0:
        val_rows = random.Random(seed).sample(val_rows, min(int(s["max_eval_examples"]), len(val_rows)))

    n_extra = 0 if text_data else max(0, int(s.get("extra_questions") or 0))
    extra = []
    if n_extra:
        extra = write_extra_questions(job_dir, cfg, s, n_extra, train_rows, all_val, test_rows, progress, cuda=cuda)
    if s.get("question_only") and not text_data:  # answer from memory: the prompt is just the question
        train_rows = [{**r, "messages": augment.question_only(r["messages"])} for r in train_rows]
        val_rows = [{**r, "messages": augment.question_only(r["messages"])} for r in val_rows]
    from datasets import Dataset
    keep = (lambda rows: [{"text": r["text"]} for r in rows]) if text_data else (lambda rows: [{"messages": r["messages"]} for r in rows])  # noqa: E731
    train, val = Dataset.from_list(keep(train_rows) + extra), Dataset.from_list(keep(val_rows))
    if extra:
        train = train.shuffle(seed=seed)
    if s.get("answers_only", True) and not text_data:
        # prompt/completion format: TRL then counts the loss on the answer only
        def to_prompt_completion(r):
            m = r["messages"]
            return {"prompt": m[:-1], "completion": m[-1:]}
        train = train.map(to_prompt_completion, remove_columns=train.column_names)
        val = val.map(to_prompt_completion, remove_columns=val.column_names)
    print(f"[studio] train examples={len(train)} validation examples={len(val)} "
          f"{'plain text' if text_data else 'answers_only=' + str(bool(s.get('answers_only', True)))}", flush=True)

    # ---- model ----
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    half = common.gpu_dtype() if cuda else None  # bf16 on newer GPUs, fp16 where bf16 is only emulated
    if cuda:
        print(f"[studio] GPU number format: {str(half).replace('torch.', '')}", flush=True)
    kwargs = {"dtype": half if cuda else torch.float32}
    if cuda and method == "qlora":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=half, bnb_4bit_use_double_quant=True)
    if cuda:
        kwargs["device_map"] = {"": 0}  # load straight into GPU memory, not into normal RAM first
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], **kwargs)

    peft_config = None
    if method in ("lora", "qlora"):
        from peft import LoraConfig
        peft_config = LoraConfig(
            r=int(s["lora_r"]), lora_alpha=int(s["lora_alpha"]), lora_dropout=float(s["lora_dropout"]),
            target_modules=list(s["target_modules"]), task_type="CAUSAL_LM")

    batch, accum = int(s["batch_size"]), int(s["grad_accum"])
    max_steps = int(s.get("max_steps", -1))
    planned = max_steps if max_steps > 0 else math.ceil(len(train) / (batch * accum)) * float(s["epochs"])
    warmup_steps = int(float(s.get("warmup_ratio", 0) or 0) * planned)
    eval_steps = max(1, int(s.get("eval_steps", 10)))
    # Which checkpoint becomes the final model (the trained weights are saved at every validation check; an adapter
    # is small and the optimizer state is not saved):
    #   "lowest validation loss" - the check that did best on new questions
    #   "balanced"               - of the checks within 2% of that, the one that learned the training data the most
    #   "last step"              - the end of training (most learned from the training data)
    keep = s.get("keep_checkpoint") or ("lowest validation loss" if s.get("keep_best", True) else "last step")
    if keep == "balanced" and not peft_config:
        keep = "lowest validation loss"  # balanced reloads adapter weights; a full model checkpoint is too large
    keep_best, balanced = keep == "lowest validation loss", keep == "balanced"
    patience = max(0, int(s.get("early_stopping_patience", 0) or 0))
    print(f"[studio] goal={s.get('goal', 'unseen')} keep checkpoint: {keep}; " +
          (f"early stopping after {patience} checks without improvement" if patience
           else "early stopping off (all epochs run)"), flush=True)

    args = SFTConfig(
        output_dir=str(job_dir / "checkpoints"),
        num_train_epochs=float(s["epochs"]),
        max_steps=max_steps,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        gradient_accumulation_steps=accum,
        learning_rate=float(s["learning_rate"]),
        lr_scheduler_type=s.get("scheduler", "linear"),
        warmup_steps=warmup_steps,
        weight_decay=float(s.get("weight_decay", 0) or 0),
        max_length=int(s.get("max_length", 512)),
        gradient_checkpointing=bool(s.get("gradient_checkpointing", False)),
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps" if (keep_best or balanced) else "no",
        save_steps=eval_steps,
        save_total_limit=None if balanced else 1,  # balanced picks among all checks; else only the best + the latest
        save_only_model=True,
        load_best_model_at_end=keep_best,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=seed,
        report_to="none",
        disable_tqdm=True,
        use_cpu=not cuda,
        bf16=cuda and half == torch.bfloat16,
        fp16=cuda and half == torch.float16,
    )

    limit_sec = float(compute.get("max_runtime_min") or 0) * 60
    stop_flag = job_dir / "stop.flag"

    def save_progress(state=None):
        if state is not None:
            progress["step"] = int(state.global_step)
            progress["max_steps"] = int(state.max_steps or 0)
            progress["epoch"] = round(float(state.epoch or 0), 3)
        common.write_json(job_dir / "progress.json", progress)

    watch = {"active": False, "best": None, "best_step": 0, "bad": 0}

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            progress["stage"] = "training"
            progress["train_started_at"] = time.time()
            watch["active"] = True
            save_progress(state)

        def on_train_end(self, args, state, control, **kw):
            watch["active"] = False

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            # early stopping: only the checks made during training count (not the ones before and after it)
            loss = (metrics or {}).get("eval_loss")
            if not watch["active"] or loss is None:
                return
            if watch["best"] is None or loss < watch["best"] - 1e-4:
                watch.update(best=float(loss), best_step=int(state.global_step), bad=0)
            else:
                watch["bad"] += 1
                if patience and watch["bad"] >= patience:
                    progress["stopped_early"] = (
                        f"Early stopping: the validation loss did not improve for {patience} checks in a row "
                        f"(lowest {watch['best']:.3f} at step {watch['best_step']}).")
                    control.should_training_stop = True
            save_progress(state)

        def on_step_end(self, args, state, control, **kw):
            done = int(state.global_step)
            elapsed = time.time() - progress["train_started_at"]
            if done:
                progress["sec_per_step"] = round(elapsed / done, 2)
                progress["eta_sec"] = round(progress["sec_per_step"] * max(0, int(state.max_steps) - done))
            if stop_flag.exists():
                progress["stopped_early"] = "Stopped by you; the progress so far is kept."
                control.should_training_stop = True
            elif limit_sec and time.time() - progress["train_started_at"] > limit_sec:  # training time only
                progress["stopped_early"] = f"Time limit of {int(limit_sec // 60)} minutes reached; the progress so far is kept."
                control.should_training_stop = True
            save_progress(state)

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" in logs:
                progress["train_loss"].append([int(state.global_step), float(logs["loss"])])
            if "eval_loss" in logs:
                point = [int(state.global_step), float(logs["eval_loss"])]
                if progress["eval_loss"] and progress["eval_loss"][-1][0] == point[0]:
                    progress["eval_loss"][-1] = point  # same step measured again: keep one point
                else:
                    progress["eval_loss"].append(point)
            save_progress(state)

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train,
        eval_dataset=val,
        peft_config=peft_config,
        processing_class=tokenizer,
        callbacks=[Progress()],
    )
    if cuda and half == torch.float16:
        # fp16 mixed precision keeps the trainable (LoRA) weights in fp32: TRL creates them in bf16, and the
        # fp16 gradient scaler cannot handle bf16 (seen on the Quadro RTX 6000, which has no native bf16)
        for p in trainer.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    progress["trainable_params"] = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    progress["total_params"] = sum(p.numel() for p in trainer.model.parameters())
    progress["max_steps"] = int(planned)
    progress["stage"] = "measuring"
    save_progress()

    print("[studio] measuring validation loss before training", flush=True)
    first = trainer.evaluate()
    progress["eval_loss"] = [[0, float(first["eval_loss"])]]
    save_progress()

    print("[studio] training", flush=True)
    result = trainer.train()

    progress["stage"] = "measuring"
    save_progress(trainer.state)
    step = int(trainer.state.global_step)
    best_ckpt = trainer.state.best_model_checkpoint if keep_best else None
    pick = None
    if balanced:
        saved = {int(p.name.split("-")[-1]) for p in (job_dir / "checkpoints").glob("checkpoint-*") if p.is_dir()}
        pick = pick_balanced(progress["eval_loss"], progress["train_loss"], saved)
    if pick:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        ckpt = job_dir / "checkpoints" / f"checkpoint-{pick['step']}"
        set_peft_model_state_dict(trainer.model, load_file(str(ckpt / "adapter_model.safetensors")))
        progress["kept"] = dict(pick, last_step=step, rule="balanced")
        print(f"[studio] kept the balanced checkpoint: step {pick['step']} (validation loss {pick['eval_loss']:.4f}, "
              f"lowest {pick['best_eval_loss']:.4f}; training loss there {pick['train_loss']:.4f})", flush=True)
    elif best_ckpt:
        # the weights now in the trainer are the best checkpoint's, not the last step's: record which one
        best_step = int(Path(best_ckpt).name.split("-")[-1])
        progress["kept"] = {"step": best_step, "eval_loss": float(trainer.state.best_metric), "last_step": step,
                            "rule": "lowest validation loss"}
        print(f"[studio] kept the best checkpoint: step {best_step}, validation loss {trainer.state.best_metric:.4f} "
              f"(training ended at step {step})", flush=True)
    else:
        last = trainer.evaluate()
        if not progress["eval_loss"] or progress["eval_loss"][-1][0] != step:
            progress["eval_loss"].append([step, float(last["eval_loss"])])
    progress["stage"] = "saving"
    save_progress(trainer.state)

    out_dir = job_dir / ("adapter" if peft_config else "model")
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    shutil.rmtree(job_dir / "checkpoints", ignore_errors=True)  # the kept weights are in out_dir now
    progress["stage"] = "done"
    save_progress(trainer.state)
    common.write_json(job_dir / "status.json", {
        "status": "completed", "started_at": started, "finished_at": time.time(),
        "train_runtime": float(result.metrics.get("train_runtime", 0)),
        "train_loss": float(result.metrics.get("train_loss", 0)),
        "stopped_early": progress.get("stopped_early"),
    })
    print(f"[studio] TRAINING DONE, saved to {out_dir.name}", flush=True)


if __name__ == "__main__":
    job = Path(sys.argv[1])
    try:
        main(job)
    except Exception as exc:  # report the failure to the UI
        traceback.print_exc()
        status = common.read_json(job / "status.json", {}) or {}
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=time.time())
        common.write_json(job / "status.json", status)
        sys.exit(1)
