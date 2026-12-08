"""Shared paths and helpers for Fine-Tune Studio."""
import json
import os
import re
import time
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATASETS = DATA / "datasets"
JOBS = DATA / "jobs"
DEPLOYMENTS = DATA / "deployments.json"
HUB = DATA / "models"      # Model Hub: merged models ready to serve
UPLOADS = DATA / "uploads"
SAMPLE_DIR = ROOT.parent  # the POC folder: train.jsonl, val.jsonl, test.jsonl

for _d in (DATASETS, JOBS, HUB, UPLOADS):
    _d.mkdir(parents=True, exist_ok=True)

# Use the POC's model cache (SmolLM2-360M is already downloaded there) and keep logs clean
os.environ.setdefault("HF_HOME", str(ROOT.parent / "hf-cache"))
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")  # no progress bars in the job logs
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# params_b: parameters in billions; hidden/layers/vocab drive the memory and time estimates
MODELS = [
    {"id": "HuggingFaceTB/SmolLM2-360M-Instruct", "name": "SmolLM2 360M Instruct", "params": "362M",
     "params_b": 0.362, "hidden": 960, "layers": 32, "vocab": 49152, "download_gb": 0.72,
     "license": "Apache 2.0", "gpu_required": False, "context": 8192,
     "note": "Small enough to train on this laptop's CPU."},
    {"id": "HuggingFaceTB/SmolLM2-135M-Instruct", "name": "SmolLM2 135M Instruct", "params": "135M",
     "params_b": 0.135, "hidden": 576, "layers": 30, "vocab": 49152, "download_gb": 0.27,
     "license": "Apache 2.0", "gpu_required": False, "context": 8192,
     "note": "Faster on CPU, lower quality. Downloads about 270 MB the first time."},
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "name": "Qwen 2.5 0.5B Instruct", "params": "494M",
     "params_b": 0.494, "hidden": 896, "layers": 24, "vocab": 151936, "download_gb": 1.0,
     "license": "Apache 2.0", "gpu_required": False, "context": 32768,
     "note": "Small Qwen: trains on a CPU. Downloads about 1 GB the first time."},
    {"id": "Qwen/Qwen2.5-7B-Instruct", "name": "Qwen 2.5 7B Instruct", "params": "7.6B",
     "params_b": 7.62, "hidden": 3584, "layers": 28, "vocab": 152064, "download_gb": 15.2,
     "license": "Apache 2.0", "gpu_required": True, "context": 32768,
     "note": "The POC model. Needs a GPU (QLoRA uses about 6 GB)."},
]

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def model_info(model_id):
    return next((m for m in MODELS if m["id"] == model_id), None)


def model_cached(model_id):
    hub = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + model_id.replace("/", "--"))
    return hub.exists()


def new_id(prefix):
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(20):  # on Windows the swap fails while the server is reading the file
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def read_jsonl(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def count_lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


# ---------- scoring ----------

def words(text):
    return re.sub(r"[^a-z0-9.%$ ]", " ", (text or "").lower()).split()


def f1(pred, gold):
    p, g = words(pred), words(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


# scale-aware number reading: "$12.9 billion" == "12,900 million"
SCALES = {"thousand": 1e3, "k": 1e3, "lakh": 1e5, "lakhs": 1e5, "million": 1e6, "mn": 1e6, "m": 1e6,
          "crore": 1e7, "crores": 1e7, "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12, "tn": 1e12}
# codes such as "S-1", "10-K", "Q4" or "5-year" are not values, so they are skipped
NUM_RE = re.compile(r"(?<![A-Za-z])(?<![A-Za-z]-)(?P<cur>[$₹€£])?\s?(?P<num>\d[\d,]*+(?:\.\d+)?+)(?!-[A-Za-z])"
                    r"(?:\s?(?P<word>trillion|billion|million|thousand|crores?|lakhs?|percent|%)"
                    r"|(?P<suf>tn|bn|mn|[kmb])(?![a-z]))?", re.I)


def read_numbers(text):
    """All numbers in a text as dicts: value (scaled), raw, scaled (bool), year (bool)."""
    out = []
    for m in NUM_RE.finditer(text or ""):
        raw_s = m.group("num").rstrip(",")
        try:
            raw = float(raw_s.replace(",", ""))
        except ValueError:
            continue
        unit = (m.group("word") or m.group("suf") or "").lower()
        scale = SCALES.get(unit, 1.0)
        year = (not m.group("cur") and not unit and "," not in raw_s and "." not in raw_s and 1900 <= raw <= 2100)
        out.append({"value": raw * scale, "raw": raw, "scaled": scale != 1.0, "money": bool(m.group("cur")),
                    "pct": unit in ("%", "percent"), "year": year})
    return out


def main_number(text):
    nums = [n for n in read_numbers(text) if not n["year"]]
    if not nums:
        return None
    return next((n for n in nums if n["money"] or n["scaled"] or n["pct"]), nums[0])


def close(a, b, tol=0.01):
    return abs(a - b) <= tol * max(abs(b), 1e-9)


def score(pred, gold):
    """Grade one answer. Numeric answers: right if the key number matches within 1%."""
    g = main_number(gold)
    out = {"f1": round(f1(pred, gold), 3), "numeric": g is not None, "has_number": None, "ape": None}
    if g is None:
        norm_p, norm_g = " ".join(words(pred)), " ".join(words(gold))
        out["correct"] = out["f1"] >= 0.5 or (len(norm_g) > 0 and norm_g in norm_p)
        return out
    preds = [n for n in read_numbers(pred) if not n["year"]]
    out["has_number"] = bool(preds)
    if not preds:
        out["correct"] = False
        return out
    best = min(preds, key=lambda n: abs(n["value"] - g["value"]))
    out["ape"] = round(min(abs(best["value"] - g["value"]) / max(abs(g["value"]), 1e-9), 10.0), 4)
    out["correct"] = any(close(n["value"], g["value"]) or (not n["scaled"] and close(n["raw"], g["raw"])) for n in preds)
    if out["correct"]:
        out["ape"] = 0.0  # matched, even if the model left out "billion"
    return out


def summarize(scores):
    """Accuracy, error rate, F1 and numeric errors over a list of score() results."""
    import math as _m
    n = len(scores)
    if not n:
        return {}
    num = [s for s in scores if s["numeric"]]
    apes = [s["ape"] for s in num if s["ape"] is not None]
    acc = sum(s["correct"] for s in scores) / n
    return {
        "n": n, "accuracy": round(acc, 3), "error_rate": round(1 - acc, 3),
        "avg_f1": round(sum(s["f1"] for s in scores) / n, 3),
        "numeric_n": len(num),
        "numeric_accuracy": round(sum(s["correct"] for s in num) / len(num), 3) if num else None,
        "mape": round(sum(apes) / len(apes) * 100, 1) if apes else None,
        "rel_rmse": round(_m.sqrt(sum(a * a for a in apes) / len(apes)) * 100, 1) if apes else None,
        "no_number": sum(1 for s in num if s["has_number"] is False),
    }


# ---------- models ----------

def job_weights(job_dir):
    """(model to load, adapter dir or None) for a finished job."""
    job_dir = Path(job_dir)
    if (job_dir / "model").exists():
        return str(job_dir / "model"), None
    cfg = read_json(job_dir / "config.json", {}) or {}
    return cfg.get("model"), (job_dir / "adapter" if (job_dir / "adapter").exists() else None)


def gpu_dtype():
    """bf16 where the GPU supports it natively (Ampere and newer, e.g. RTX A5000, A100), else fp16.
    Older GPUs (Quadro RTX 6000, T4, V100) only emulate bf16, which is extremely slow."""
    import torch
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def load_model(model_id, adapter_dir=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = gpu_dtype() if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if device == "cuda":  # straight into GPU memory: a 7B model never needs ~15 GB of normal RAM first
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, messages, max_new_tokens=80, temperature=0.0):
    import torch

    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(model.device)
    kwargs = {"max_new_tokens": int(max_new_tokens),
              "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id}
    if temperature and float(temperature) > 0:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.95)
    else:
        kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**ids, **kwargs)
    return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
