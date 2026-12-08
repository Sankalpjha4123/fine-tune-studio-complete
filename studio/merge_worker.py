"""Saves a fine-tuned model to the Model Hub.

Usage: python merge_worker.py <job_dir> <hub_dir>
LoRA / QLoRA: loads the base model, adds the adapter, merges it into the weights (peft merge_and_unload)
and saves one ready-to-serve model in bf16. A copy of the adapter is kept too.
The precision and place of the merge follow the free memory (see merge_plan): full precision (fp32) in RAM
when it fits, else bf16 in RAM (as the POC did for the 7B model), else bf16 on the GPU.
Full fine-tuning: copies the trained model.
"""
import shutil
import sys
import time
import traceback
from pathlib import Path

import common
import planner


def folder_gb(path):
    return round(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9, 2)


def merge_plan(model_id):
    """(device, dtype, reason): fp32 is the most exact, bf16 needs half the memory.
    A 7B model needs about 30 GB in fp32 and 15 GB in bf16."""
    import torch
    params_b = planner.model_spec(model_id)["params_b"]
    _, ram_free = planner._ram_gb()
    need32, need16 = params_b * 4 * 1.2, params_b * 2 * 1.2  # weights + 20% working room
    if need32 <= ram_free * 0.8:
        return "cpu", torch.float32, f"fp32 in RAM: needs ~{need32:.1f} GB, {ram_free:.1f} GB free"
    if need16 <= ram_free * 0.8:
        return "cpu", torch.bfloat16, f"bf16 in RAM: needs ~{need16:.1f} GB, {ram_free:.1f} GB free"
    if torch.cuda.is_available():
        gpu_free = torch.cuda.mem_get_info(0)[0] / 1e9
        if need16 <= gpu_free * 0.9:
            return "cuda", torch.bfloat16, f"bf16 on the GPU: needs ~{need16:.1f} GB, {gpu_free:.1f} GB free there ({ram_free:.1f} GB RAM free)"
    return "cpu", torch.bfloat16, f"bf16 in RAM, memory is tight: needs ~{need16:.1f} GB, {ram_free:.1f} GB free"


def main(job_dir: Path, hub_dir: Path):
    meta = common.read_json(hub_dir / "meta.json")
    model_path, adapter = common.job_weights(job_dir)
    target = hub_dir / "model"
    if adapter is None:
        print("[studio] full fine-tune: copying the model", flush=True)
        shutil.copytree(model_path, target, dirs_exist_ok=True)
    else:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        where, dtype, why = merge_plan(model_path)
        print(f"[studio] loading base model {model_path}: {why}", flush=True)
        base = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype,
                                                    device_map={"": 0} if where == "cuda" else {"": "cpu"})
        print("[studio] adding the adapter and merging it into the weights", flush=True)
        merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
        merged = merged.to(torch.bfloat16)
        merged.save_pretrained(str(target), safe_serialization=True)
        AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(str(target))
        shutil.copytree(adapter, hub_dir / "adapter", dirs_exist_ok=True)
    meta.update(status="ready", finished_at=time.time(), size_gb=folder_gb(target),
                adapter_size_mb=round(folder_gb(hub_dir / "adapter") * 1000, 1) if (hub_dir / "adapter").exists() else None)
    common.write_json(hub_dir / "meta.json", meta)
    print(f"[studio] SAVED TO MODEL HUB: {target} ({meta['size_gb']} GB)", flush=True)


if __name__ == "__main__":
    job, hub = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        main(job, hub)
    except Exception as exc:
        traceback.print_exc()
        m = common.read_json(hub / "meta.json", {}) or {}
        m.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        common.write_json(hub / "meta.json", m)
        sys.exit(1)
