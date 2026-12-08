"""Hardware detection and automatic settings.

hardware()                          -> CPU, RAM, GPUs, disk
methods(model, dataset, hw)         -> QLoRA / LoRA / full, each with available + reason + memory
recommend(model, dataset, method)   -> settings with a note for each, compute defaults, estimate
estimate(model, dataset, settings, compute) -> memory (GB), minutes, steps, warnings
"""
import ctypes
import importlib.util
import math
import os
import platform
import shutil

import common

_hw_cache = {}

# ------------------------------------------------------------------ hardware

def _ram_gb():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullTotalPhys / 1e9, st.ullAvailPhys / 1e9
    return _linux_ram_gb()


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _linux_ram_gb(root="/"):
    """(total, available) in GB on Linux.
    MemAvailable counts memory the kernel can free (file cache), unlike sysconf's "free pages".
    Inside a container (the AI MicroCloud workstation) the container's own memory limit applies,
    which can be far below the machine's RAM that /proc/meminfo shows."""
    def path(p):
        return os.path.join(root, p.lstrip("/"))

    info = {}
    for line in (_read(path("/proc/meminfo")) or "").splitlines():
        key, _, rest = line.partition(":")
        if rest.split():
            info[key] = int(rest.split()[0]) * 1024
    if "MemTotal" in info:
        total, avail = info["MemTotal"], info.get("MemAvailable", info.get("MemFree", 0))
    else:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    # cgroup v2, then v1: limit, usage, and the stat key for file cache the kernel can drop
    for limit_f, used_f, stat_f, cache_key in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat", "inactive_file"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes",
             "/sys/fs/cgroup/memory/memory.stat", "total_inactive_file")):
        raw = _read(path(limit_f))
        if raw is None:
            continue
        raw = raw.strip()
        if raw.isdigit() and int(raw) < total:  # "max" or a huge number means no limit
            limit = int(raw)
            used = int((_read(path(used_f)) or "0").strip() or 0)
            cache = 0
            for line in (_read(path(stat_f)) or "").splitlines():
                k, _, v = line.partition(" ")
                if k == cache_key and v.strip().isdigit():
                    cache = int(v)
            total, avail = limit, min(avail, max(0, limit - used + cache))
        break
    return total / 1e9, avail / 1e9


def hardware(refresh=False):
    if _hw_cache and not refresh:
        hw = dict(_hw_cache)
        hw["ram_total_gb"], hw["ram_free_gb"] = (round(x, 1) for x in _ram_gb())
        return hw
    import torch
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            gpus.append({"index": i, "name": p.name, "memory_gb": round(total / 1e9, 1),
                         "free_gb": round(free / 1e9, 1), "bf16": bool(torch.cuda.is_bf16_supported(including_emulation=False))})
    total, free = _ram_gb()
    disk = shutil.disk_usage(common.ROOT)
    _hw_cache.update({
        "cpu": platform.processor() or platform.machine(), "cpu_threads": os.cpu_count() or 1,
        "ram_total_gb": round(total, 1), "ram_free_gb": round(free, 1),
        "gpus": gpus, "cuda": bool(gpus), "torch": torch.__version__,
        "bitsandbytes": importlib.util.find_spec("bitsandbytes") is not None,
        "disk_free_gb": round(disk.free / 1e9, 1),
    })
    return dict(_hw_cache)


# ------------------------------------------------------------------ helpers

def model_spec(model_id):
    m = common.model_info(model_id)
    if m:
        return m
    # an unlisted model: read its config from the cache if we can, otherwise assume a 1B model
    spec = {"id": model_id, "name": model_id, "params_b": 1.0, "hidden": 2048, "layers": 24, "vocab": 50000,
            "download_gb": 2.0, "gpu_required": False}
    try:
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(model_id)
        h, n, v = c.hidden_size, c.num_hidden_layers, c.vocab_size
        inter = getattr(c, "intermediate_size", 4 * h)
        p = (v * h + n * (4 * h * h + 3 * h * inter)) / 1e9
        spec.update(params_b=round(p, 3), hidden=h, layers=n, vocab=v, download_gb=round(p * 2, 1))
    except Exception:
        pass
    return spec


def dataset_stats(meta):
    counts = meta.get("counts", {})
    stats = meta.get("stats", {})
    avg = meta.get("avg_chars") or (stats.get("avg_question_chars", 90) + stats.get("avg_answer_chars", 130))
    p95 = meta.get("p95_chars") or int(avg * 1.8)
    return {"rows": int(counts.get("train", 0)), "val": int(counts.get("val", 0)), "test": int(counts.get("test", 0)),
            "kind": meta.get("kind", "qa"), "avg_tokens": int(avg / 3.5) + 30, "p95_tokens": int(p95 / 3.5) + 30,
            "has_context": bool(meta.get("has_context"))}


# Extra questions per fact: about this share of the written questions pass the checks (pilot: 4,583 of ~4,700)
EXTRA_KEEP = 0.9


def rows_with_extra(rows, n):
    """Training rows after n extra questions per row."""
    return int(rows * (1 + EXTRA_KEEP * max(0, int(n or 0))))


def writing_seconds(spec, device, rows, n):
    """Time for the model to write n extra questions for each of `rows` rows (pilot: Qwen 2.5 7B, Quadro RTX 6000,
    batches of 12, 5 per row: about 1.5 s per row)."""
    if not n:
        return 0.0
    per_row = 1.5 * (spec["params_b"] / 7.6) * (max(int(n), 1) / 5)
    if device == "cpu":
        per_row *= 40
    return rows * max(per_row, 0.05) + load_seconds(spec, device)


def tokens_per_example(ds, max_length):
    return min(ds["avg_tokens"], max_length)


def memory_gb(spec, method, device, batch, seq, grad_ckpt):
    """Rough peak memory for training (weights + optimizer + activations)."""
    p = spec["params_b"]
    cuda = device != "cpu"
    if method == "qlora":
        weights = p * 0.55 + 0.4
    elif method == "lora":
        weights = p * (2 if cuda else 4) + 0.3
    else:  # full: weights + gradients + 2 Adam states (+ fp32 master on GPU)
        weights = p * 16
    bytes_per = 2 if cuda else 4
    act = batch * seq * spec["hidden"] * spec["layers"] * bytes_per * 12 / 1e9
    if grad_ckpt:
        act /= max(4, spec["layers"] / 2)
    logits = batch * seq * spec["vocab"] * 4 * 2 / 1e9
    overhead = 0.8 if cuda else 0.6
    return round(weights + act + logits + overhead, 1)


def sec_per_example(spec, method, device, tokens):
    if device == "cpu":
        s = 2.6 * (spec["params_b"] / 0.362) * (tokens / 80)
    else:
        s = 0.12 * (spec["params_b"] / 7.6) * (tokens / 90)
        if method == "qlora":
            s *= 1.3  # de-quantizing costs some speed
    if method == "full":
        s *= 1.6
    return max(s, 0.005)


def load_seconds(spec, device):
    return 20 + spec["params_b"] * (6 if device == "cpu" else 3)


def budget_gb(hw, device):
    if device == "cpu":
        return round(hw["ram_total_gb"] * 0.6, 1), "60% of the computer's memory (RAM)"
    g = hw["gpus"][int(device.split(":")[1])]
    return round(g["free_gb"] * 0.92, 1), f"free memory on {g['name']}"


def default_device(hw):
    if hw["gpus"]:
        best = max(hw["gpus"], key=lambda g: g["free_gb"])
        return f"cuda:{best['index']}"
    return "cpu"


METHOD_INFO = {
    "qlora": {"name": "QLoRA", "summary": "Base model loaded in 4-bit, small adapter trained on top. Least memory.",
              "best_for": "Big models (7B+) on one GPU"},
    "lora": {"name": "LoRA", "summary": "Base model kept at full precision, small adapter trained on top.",
             "best_for": "Small and medium models, or when memory allows"},
    "full": {"name": "Full fine-tuning", "summary": "Every weight of the model is trained. Needs the most memory.",
             "best_for": "Large datasets with big changes in behaviour"},
}


def methods(spec, ds, hw, device=None):
    device = device or default_device(hw)
    budget, budget_label = budget_gb(hw, device)
    seq = min(512, max(128, ds["p95_tokens"]))
    out = []
    for mid in ("qlora", "lora", "full"):
        need = memory_gb(spec, mid, device, 1, seq, device != "cpu")
        available, reason = True, f"Needs about {need} GB; {budget} GB available ({budget_label})."
        if mid == "qlora" and device == "cpu":
            available, reason = False, "Needs an NVIDIA GPU: 4-bit loading (bitsandbytes) does not run on a CPU."
        elif mid == "qlora" and not hw["bitsandbytes"]:
            available, reason = False, "The bitsandbytes library is not installed on this machine."
        elif spec.get("gpu_required") and device == "cpu":
            available, reason = False, f"{spec['name']} is too large to train on a CPU. It needs a GPU."
        elif need > budget:
            available, reason = False, f"Needs about {need} GB but only {budget} GB is available ({budget_label})."
        out.append(dict(METHOD_INFO[mid], id=mid, available=available, reason=reason, memory_gb=need))
    order = ["qlora", "lora", "full"] if spec["params_b"] >= 3 else ["lora", "qlora", "full"]
    rec = next((m for m in order if any(x["id"] == m and x["available"] for x in out)), None)
    for x in out:
        x["recommended"] = x["id"] == rec
    return out, rec


# ------------------------------------------------------------------ settings

SETTING_DOCS = {
    "epochs": ("Epochs", "How many times the model reads the whole training data.",
               "Too few and it does not learn the pattern; too many and it memorises (overfits)."),
    "learning_rate": ("Learning rate", "How big a change is made to the weights after each step.",
                      "Too high and training becomes unstable; too low and it learns very slowly."),
    "batch_size": ("Batch size", "How many examples are processed together in one go.",
                   "Bigger is faster and smoother but uses more memory."),
    "grad_accum": ("Gradient accumulation", "Adds up several small batches before one update.",
                   "Gives the effect of a bigger batch without needing more memory."),
    "max_length": ("Max length (tokens)", "The longest example the model reads; longer ones are cut.",
                   "Must cover most examples, but longer uses more memory and time."),
    "max_train_examples": ("Training examples to use", "How many rows of the training data are used. 0 means all.",
                           "Fewer rows finish faster; more rows teach more."),
    "lora_r": ("LoRA rank (r)", "The size of the adapter: how many new numbers it can learn.",
               "Higher rank can learn more but trains slower and can overfit small data."),
    "lora_alpha": ("LoRA alpha", "How strongly the adapter's changes are applied.",
                   "The usual rule is twice the rank."),
    "lora_dropout": ("LoRA dropout", "Randomly switches off part of the adapter during training.",
                     "Reduces memorising when the dataset is small."),
    "target_modules": ("Target modules", "Which layers inside the model get an adapter.",
                       "More layers learn more but cost memory and time."),
    "scheduler": ("Learning-rate schedule", "How the learning rate changes during training.",
                  "Lowering it towards the end gives a steadier final model."),
    "warmup_ratio": ("Warm-up", "Share of training at the start where the learning rate rises slowly.",
                     "Avoids large, damaging updates at the very beginning."),
    "weight_decay": ("Weight decay", "A small pull of weights back towards zero.",
                     "A mild guard against overfitting; mostly useful for full fine-tuning."),
    "eval_steps": ("Check every N steps", "How often the validation loss is measured during training.",
                   "Lets you see early if the model stops improving."),
    "max_eval_examples": ("Validation examples", "How many validation rows are used for each check.",
                          "More rows give a more reliable number but each check takes longer."),
    "max_steps": ("Max steps", "Stops training after this many steps. -1 means use the epochs.",
                  "Handy for a quick trial run."),
    "gradient_checkpointing": ("Gradient checkpointing", "Recomputes some values instead of keeping them in memory.",
                               "Saves a lot of memory for about 20-30% more time."),
    "answers_only": ("Learn from answers only", "Counts the error only on the answer, not on the question.",
                     "The model should learn to answer, not to repeat questions."),
    "seed": ("Seed", "The starting number for anything random.", "The same seed gives the same result again."),
    "keep_checkpoint": ("Which checkpoint to keep", "Which point of training becomes the final model: the lowest "
                        "validation loss (best on new questions), balanced (almost as good on new questions and the most "
                        "learned from the training data), or the last step (most learned from the training data).",
                        "Picks the version of the model that matches your goal."),
    "early_stopping_patience": ("Early stopping (checks)", "Stop training when the validation loss has not improved for "
                                "this many checks in a row. 0 = never stop early.",
                                "Saves time and stops before the model memorises more."),
    "extra_questions": ("Extra questions per fact", "Before training, the model writes this many more questions for "
                        "every row: the same question in other words and, when the row has a passage, questions about "
                        "other facts in it. Answers with a number that is not in the passage are dropped.",
                        "Teaches each fact in several wordings, so questions asked in other words are still answered. "
                        "In our pilot, new wordings went from 22% to 82% right with 5 per fact."),
    "question_only": ("Train on the question only", "Leaves the passage (context) out of the training prompt, so the "
                      "model learns to answer from memory.",
                      "Users only type the question, so the model is trained and tested the same way."),
}
BASIC = ["extra_questions", "epochs", "learning_rate", "batch_size", "max_length", "max_train_examples", "lora_r",
         "keep_checkpoint", "early_stopping_patience"]


def _round_len(tokens, cap):
    return int(min(cap, max(128, math.ceil(tokens / 64) * 64)))


GOALS = {  # ids kept for saved jobs; the names shown are "Remember the data", "Balanced", "New questions (style)"
    "seen": "Remember the data: answer questions about the uploaded data, also when asked in other words.",
    "both": "Balanced: good on the uploaded data and reasonable on other questions.",
    "unseen": "New questions (style): learn the answer style and format for questions outside the data.",
}
EXTRA_BY_GOAL = {"seen": 5, "both": 3, "unseen": 0}
GOAL_LABEL = {"seen": "remember the data", "both": "balanced", "unseen": "new questions"}
KEEP_OPTIONS = ["lowest validation loss", "balanced", "last step"]


# Epochs by data size (rows) for each method and goal: (under 300, under 1,000, under 10,000, 10,000 or more).
# Small data needs more passes, big data fewer. LoRA/QLoRA train a small adapter, which learns more slowly than
# full fine-tuning (every weight changes), so they get more passes. 'Seen data' wants more passes to remember the
# rows; 'Both' a few more than 'Unseen data', whose early stopping ends it once new questions stop improving.
EPOCHS = {
    "adapter": {"unseen": (4, 3, 2, 1), "both": (5, 4, 3, 2), "seen": (8, 8, 6, 4)},
    "full": {"unseen": (3, 2, 1, 1), "both": (3, 2, 2, 1), "seen": (5, 4, 3, 2)},
}
SIZE_NAMES = ("very small", "small", "medium", "large")


def epochs_for(rows, method, goal):
    """Suggested epochs and the reason, from the number of training rows, the method and the goal."""
    size = 0 if rows < 300 else 1 if rows < 1000 else 2 if rows < 10000 else 3
    kind = "full" if method == "full" else "adapter"
    epochs = EPOCHS[kind][goal if goal in GOALS else "unseen"][size]
    method_name = {"qlora": "QLoRA", "lora": "LoRA", "full": "full fine-tuning"}.get(method, method)
    data = f"{rows:,} training rows is {SIZE_NAMES[size]} data"
    how = ("small data needs several passes" if size < 2 else "big data needs fewer passes" if size == 3
           else "a few passes are enough")
    meth = ("full fine-tuning changes every weight, so it needs fewer passes than an adapter" if kind == "full"
            else f"{method_name} trains a small adapter, which needs a few more passes than full fine-tuning")
    aim = {"seen": "goal 'remember the data' adds passes so the model remembers the rows",
           "both": "goal 'balanced' adds one pass; the balanced checkpoint stops it from memorising",
           "unseen": "goal 'new questions': early stopping ends it once new questions stop improving"}[goal if goal in GOALS else "unseen"]
    return epochs, f"{data} ({how}); {meth}; {aim}."


def recommend(spec, ds, method, hw, compute=None, goal="unseen", fit_time=False):
    goal = goal if goal in GOALS else "unseen"
    compute = dict(compute or {})
    device = compute.get("device") or default_device(hw)
    cpu = device == "cpu"
    rows, kind = ds["rows"], ds["kind"]
    s, why = {}, {}

    # max length: cover 95% of examples
    s["max_length"] = _round_len(ds["p95_tokens"], 1024 if cpu else 4096)
    why["max_length"] = f"95% of your examples are about {ds['p95_tokens']} tokens or shorter."

    # batch size: the largest that fits (power of two)
    budget, _ = budget_gb(hw, device)
    gc = (not cpu) and (spec["params_b"] >= 3 or memory_gb(spec, method, device, 4, s["max_length"], False) > budget)
    batch = 1
    for b in ([1, 2] if cpu else [1, 2, 4, 8, 16]):
        if memory_gb(spec, method, device, b, s["max_length"], gc) <= budget:
            batch = b
    s["batch_size"] = batch
    why["batch_size"] = ("On a CPU bigger batches are not faster, so a small batch is used."
                         if cpu else f"The largest batch that fits in {budget} GB.")
    s["gradient_checkpointing"] = gc
    why["gradient_checkpointing"] = ("Turned on to fit the model in GPU memory." if gc
                                     else "Not needed: there is enough memory." if not cpu
                                     else "Off on a CPU: memory is enough and it would slow training.")

    target = 4 if rows < 100 else (8 if cpu else 16)
    s["grad_accum"] = max(1, target // batch)
    why["grad_accum"] = f"Batch {batch} x {s['grad_accum']} = {batch * s['grad_accum']} examples per update."

    # extra questions per fact: the model writes them before training (proven in the pilot: 22% -> 82% on new wordings)
    n_extra = EXTRA_BY_GOAL.get(goal, 0)
    if kind != "qa":
        n_extra, extra_why = 0, "Plain-text data has no questions to reword."
    elif n_extra and cpu:
        n_extra, extra_why = 0, ("Off on a CPU: writing the questions would take hours here. On a GPU this goal writes "
                                 f"{EXTRA_BY_GOAL[goal]} per fact.")
    elif n_extra and spec["params_b"] < 1.0:
        n_extra, extra_why = 0, "Off: this model is too small to write good questions. A 1.5B or bigger model can."
    elif n_extra:
        extra_why = (f"Goal '{GOAL_LABEL[goal]}': the model writes {n_extra} more questions for each of the {rows:,} rows"
                     + (" (rewordings, and questions on other facts of each passage)" if ds.get("has_context") else
                        " (rewordings of each question)") + ", so every fact is learned in several wordings.")
    else:
        extra_why = f"Goal '{GOAL_LABEL[goal]}': no extra questions; the model learns the answer style, not new facts."
    s["extra_questions"] = n_extra
    why["extra_questions"] = extra_why
    s["question_only"] = goal in ("seen", "both")
    why["question_only"] = (
        (f"Goal '{GOAL_LABEL[goal]}': the model answers from memory, the way users ask (just the question)."
         + (" The passages are still used to write the extra questions." if ds.get("has_context") else ""))
        if s["question_only"] else
        ("Off: the model learns to read the passage given with each question and answer from it."
         if ds.get("has_context") else "Off: this data has no passages, so the prompt is the question either way."))
    train_rows = rows_with_extra(rows, n_extra)  # what training sees after the extra questions

    # epochs from the data size, the method and the goal (the time limit does not change them; see fit_time)
    epochs, why["epochs"] = epochs_for(train_rows, method, goal)
    if n_extra:
        why["epochs"] += f" ({rows:,} rows + about {train_rows - rows:,} extra questions.)"

    spe = sec_per_example(spec, method, device, tokens_per_example(ds, s["max_length"]))
    n_val = min(ds["val"], 20 if cpu else 200)
    use_rows = rows
    limit_min = float(compute.get("max_runtime_min") or 0)
    # Only "Fit settings to this time limit" (fit_time) cuts epochs or rows to the limit the user chose.
    # Otherwise the settings stay as the data and method need, and the time limit follows them (set below).
    check_sec = 7 * n_val * spe / 3  # about 7 validation checks (forward pass only)
    train_sec = max(60.0, limit_min * 60 * 0.95 - load_seconds(spec, device) - check_sec) if fit_time and limit_min else None
    grow = train_rows / max(rows, 1)  # each original row becomes this many training rows
    if train_sec and train_rows * epochs * spe > train_sec:
        if epochs > 1 and train_rows * spe <= train_sec:
            epochs = max(1, int(train_sec // (train_rows * spe)))
            why["epochs"] += f" Lowered to {epochs} to finish in about {int(limit_min)} minutes."
        else:
            epochs = 1
            use_rows = max(16, int(train_sec / spe / grow))
    s["epochs"] = epochs
    s["max_train_examples"] = 0 if use_rows >= rows else use_rows
    why["max_train_examples"] = ("All rows are used." if use_rows >= rows else
                                 f"Only {use_rows:,} of {rows:,} rows, so training finishes in about {int(limit_min)} "
                                 f"minutes on this {'CPU' if cpu else 'GPU'}. Raise the time limit in Compute to use more.")

    s["learning_rate"] = 2e-5 if method == "full" else 2e-4
    why["learning_rate"] = ("Full fine-tuning changes every weight, so it needs a small rate." if method == "full"
                            else "The standard rate for LoRA adapters.")

    s["lora_r"] = 8 if train_rows < 1000 else 16 if train_rows < 20000 else 32
    s["lora_alpha"] = s["lora_r"] * 2
    s["lora_dropout"] = 0.1 if train_rows < 500 else 0.05
    why["lora_r"] = f"{train_rows:,} rows: " + ("a small adapter avoids memorising." if s["lora_r"] == 8 else "enough data for a bigger adapter.")
    why["lora_alpha"] = f"Twice the rank ({s['lora_r']})."
    why["lora_dropout"] = "Higher for small data to reduce memorising." if s["lora_dropout"] > 0.05 else "The usual value."
    if goal == "seen":
        s["lora_r"], s["lora_dropout"] = (32 if cpu else 64), 0.0
        why["lora_r"] = "Goal 'remember the data': a bigger adapter can store more of the training data."
        why["lora_dropout"] = "Off: the goal is to remember the training data, not to forget parts of it."
    elif goal == "both":
        s["lora_r"], s["lora_dropout"] = max(s["lora_r"], 16 if cpu else 32), 0.05
        why["lora_r"] = "Goal 'balanced': a medium adapter, big enough to learn the data well."
        why["lora_dropout"] = "The usual value."
    else:
        s["lora_dropout"] = 0.1
        why["lora_dropout"] = "Goal 'new questions': switching off part of the adapter while training reduces memorising."
    s["lora_alpha"] = s["lora_r"] * 2
    why["lora_alpha"] = f"Twice the rank ({s['lora_r']})."
    s["target_modules"] = (["q_proj", "k_proj", "v_proj", "o_proj"] if cpu else list(common.TARGET_MODULES))
    why["target_modules"] = ("Attention layers only, to keep CPU training fast." if cpu
                             else "All attention and feed-forward layers, the usual choice for best quality.")

    per_epoch = math.ceil(rows_with_extra(use_rows if s["max_train_examples"] else rows, n_extra) / (batch * s["grad_accum"]))
    total = max(1, per_epoch * epochs)
    s["scheduler"] = "cosine" if total >= 100 else "linear"
    why["scheduler"] = "Cosine is smooth for longer runs." if total >= 100 else "Linear is simple and fine for short runs."
    s["warmup_ratio"] = 0.03 if total >= 30 else 0.0
    why["warmup_ratio"] = "3% of the steps." if s["warmup_ratio"] else "The run is too short to need a warm-up."
    s["weight_decay"] = 0.01 if method == "full" else 0.0
    why["weight_decay"] = "Helps full fine-tuning stay stable." if method == "full" else "Not needed for LoRA adapters."
    s["eval_steps"] = max(1, round(total / 5))
    why["eval_steps"] = f"About 5 checks during {total} steps."
    s["max_eval_examples"] = n_val
    why["max_eval_examples"] = f"{s['max_eval_examples']} of {ds['val']} validation rows, to keep each check quick."
    s["max_steps"] = -1
    why["max_steps"] = "Use the epochs."
    s["answers_only"] = kind == "qa"
    why["answers_only"] = ("Question-answer data: the model learns the answers." if kind == "qa"
                           else "Plain text: the model learns from all of the text.")
    s["seed"] = 42
    why["seed"] = "Any number works; 42 is the usual choice."
    s["goal"] = goal
    if method == "full":
        s["keep_checkpoint"] = "last step"
        why["keep_checkpoint"] = "Full fine-tuning: each checkpoint would be a whole model (many GB), so the last step is kept."
    else:
        s["keep_checkpoint"] = {"seen": "last step", "both": "balanced", "unseen": "lowest validation loss"}[goal]
        why["keep_checkpoint"] = {
            "seen": "Goal 'remember the data': the last step has learned the training data the most.",
            "both": "Goal 'balanced': of the checks almost as good as the best on new questions (within 2%), the one "
                    "that learned the training data the most.",
            "unseen": "Goal 'new questions': the check that did best on new questions.",
        }[goal]
    s["early_stopping_patience"] = {"seen": 0, "both": 3, "unseen": 2}[goal]
    why["early_stopping_patience"] = {
        "seen": "Off: every epoch runs, since remembering the training data is the goal.",
        "both": "Stops after 3 checks in a row without improvement on new questions.",
        "unseen": "Stops after 2 checks in a row without improvement on new questions.",
    }[goal]
    s["method"] = method

    notes = {}
    for k, (label, what, purpose) in SETTING_DOCS.items():
        notes[k] = {"label": label, "what": what, "why": purpose, "suggested": s.get(k),
                    "reason": why.get(k, ""), "basic": k in BASIC}

    gpu = next((g for g in hw["gpus"] if f"cuda:{g['index']}" == device), (hw["gpus"] or [{}])[0])
    precision = "fp32" if cpu else ("bf16" if gpu.get("bf16", True) else "fp16")
    comp = {"device": device, "precision": precision, "max_runtime_min": 0, "threads": hw["cpu_threads"] if cpu else None}
    if fit_time and limit_min:
        comp["max_runtime_min"] = int(limit_min)  # the limit the user chose; the settings were fitted to it above
    else:  # the time limit (training only) follows the settings: the estimate plus a 25% margin, in steps of 5 minutes
        comp["max_runtime_min"] = suggested_limit(estimate(spec, ds, s, comp, hw)["train_minutes"])
    return {"settings": s, "notes": notes, "compute": comp,
            "estimate": estimate(spec, ds, s, comp, hw)}


def suggested_limit(minutes):
    return int(max(10, math.ceil(minutes * 1.25 / 5) * 5))


def estimate(spec, ds, s, compute, hw):
    device = compute.get("device", "cpu")
    method = s.get("method", "lora")
    rows = int(s.get("max_train_examples") or 0) or ds["rows"]
    rows = min(rows, ds["rows"])
    n_extra = int(s.get("extra_questions") or 0) if ds.get("kind", "qa") == "qa" else 0
    train_rows = rows_with_extra(rows, n_extra)
    eff = int(s["batch_size"]) * int(s["grad_accum"])
    steps = int(s["max_steps"]) if int(s.get("max_steps", -1)) > 0 else max(1, math.ceil(train_rows / eff) * int(math.ceil(float(s["epochs"]))))
    examples = steps * eff
    spe = sec_per_example(spec, method, device, tokens_per_example(ds, int(s["max_length"])))
    n_eval = math.ceil(steps / max(1, int(s["eval_steps"]))) + 2
    eval_sec = n_eval * int(s.get("max_eval_examples") or 0) * spe / 3
    load_sec = load_seconds(spec, device)
    train_minutes = round((examples * spe + eval_sec + load_sec) / 60, 1)
    # the extra questions are written for the training rows and for the validation and test rows' facts
    writing_minutes = round(writing_seconds(spec, device, rows + ds.get("val", 0) + ds.get("test", 0), n_extra) / 60, 1)
    minutes = round(train_minutes + writing_minutes, 1)
    mem = memory_gb(spec, method, device, int(s["batch_size"]), int(s["max_length"]), bool(s.get("gradient_checkpointing")))
    budget, label = budget_gb(hw, device)
    warnings = []
    if mem > budget:
        warnings.append(f"Needs about {mem} GB but only {budget} GB is available ({label}). Lower the batch size or max length.")
    if device == "cpu" and mem > hw["ram_free_gb"] + 1:
        warnings.append(f"Only {hw['ram_free_gb']} GB of memory is free right now. Close other apps so training "
                        "does not slow down.")
    if train_minutes > float(compute.get("max_runtime_min") or 1e9):
        warnings.append(f"Training is estimated at {train_minutes} minutes, more than the time limit of "
                        f"{compute['max_runtime_min']} minutes; it will stop at the limit and keep what it learned.")
    if n_extra and device == "cpu":
        warnings.append(f"Writing {n_extra} extra questions per row on a CPU takes about {writing_minutes} minutes. "
                        "On a GPU it is much faster.")
    if not common.model_cached(spec["id"]):
        warnings.append(f"The model is not downloaded yet: about {spec.get('download_gb', '?')} GB will be downloaded first.")
        if spec.get("download_gb", 0) * 2 > hw["disk_free_gb"]:
            warnings.append(f"Low disk space: {hw['disk_free_gb']} GB free.")
    if ds["rows"] < 50:
        warnings.append("Very little data (under 50 rows): the model may only memorise it.")
    return {"steps": steps, "examples": examples, "memory_gb": mem, "budget_gb": budget,
            "minutes": minutes, "train_minutes": train_minutes, "writing_minutes": writing_minutes,
            "extra_questions": n_extra, "train_rows": train_rows,
            "sec_per_example": round(spe, 3), "warnings": warnings}
