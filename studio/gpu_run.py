"""Run Fine-Tune Studio from a terminal, with no browser.

It makes the same calls to the running Studio server as the web UI, and prints every step:
  1 model · 2 dataset · 3 method · 4 settings · 5 compute · 6 start
  7 live training · 8 evaluation · Playground questions · 9 save to the Model Hub, deploy, API test
Everything printed is also saved to runs/<job id>.txt, for the notes.

Start the Studio first (bash start_gpu.sh), then for example:
  python gpu_run.py --plan-only                 steps 1-5 only: what the Studio would choose
  python gpu_run.py --max-steps 20              quick test: 20 training steps, then 8 and 9
  python gpu_run.py                             full run with the automatic settings
  python gpu_run.py --job <id> --eval 50 50     more evaluation for a finished job
  python gpu_run.py --job <id>                  keep watching a job (training continues if this terminal closes)

Ctrl+C once during training = stop and keep the progress (like the UI's Stop button).
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = os.environ.get("STUDIO_URL", "http://127.0.0.1:8800").rstrip("/")
DEFAULT_QUESTIONS = [
    "What does Item 8 of a 10-K contain?",
    "What was Caterpillar's total revenue in 2023?",
]
_report = None


def say(text=""):
    print(text, flush=True)
    if _report:
        with open(_report, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def call(method, path, body=None, key=None, timeout=1800):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except ValueError:
            return e.code, None
    except urllib.error.URLError as e:
        sys.exit(f"Cannot reach the Studio at {BASE} ({e.reason}). Start it first: bash start_gpu.sh")


def call_when_free(method, path, body=None, wait=120, **kw):
    """Like call(), but waits while the server says it is busy with another heavy task (409 / 503)."""
    end = time.time() + wait
    while True:
        code, data = call(method, path, body, **kw)
        if code not in (409, 503) or "busy" not in str(data) or time.time() > end:
            return code, data
        time.sleep(5)


def api(method, path, body=None, **kw):
    code, data = call_when_free(method, path, body, **kw) if method == "POST" else call(method, path, body, **kw)
    if code != 200:
        detail = data.get("detail") if isinstance(data, dict) else data
        sys.exit(f"\nERROR {code} from {method} {path}: {detail}")
    return data


def title(text):
    say(f"\n=== {text}")


def mins(sec):
    return "-" if sec is None else f"{int(sec // 60)}m {int(sec % 60):02d}s"


def pct(v):
    return "-" if v is None else f"{v * 100:.1f}%"


def short(text, n=110):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


# ------------------------------------------------------------------ steps 1-6

def plan_and_start(a):
    title("Machine")
    hw = api("GET", "/api/hardware")
    gpus = ", ".join(f"{g['name']} {g['memory_gb']} GB ({g['free_gb']} GB free)" for g in hw["gpus"]) or "none (CPU only)"
    say(f"GPU: {gpus} | RAM {hw['ram_free_gb']} of {hw['ram_total_gb']} GB free | disk {hw['disk_free_gb']} GB free "
        f"| torch {hw['torch']} | bitsandbytes {hw['bitsandbytes']}")

    title("Step 1 · Model")
    say(a.model)

    title("Step 2 · Dataset")
    ds = api("POST", "/api/datasets/sample") if not a.dataset else api("GET", f"/api/datasets/{a.dataset}")
    c = ds.get("counts", {})
    say(f"{ds['name']} ({ds['id']}): train {c.get('train')}, validation {c.get('val')}, test {c.get('test')}")

    title("Step 3 · Method")
    plan = api("POST", "/api/plan", {"model": a.model, "dataset_id": ds["id"]})
    for m in plan["methods"]:
        mark = "RECOMMENDED" if m["recommended"] else ("available" if m["available"] else "not available")
        say(f"  {m['name']:17} ~{m['memory_gb']:>6} GB  {mark}{'' if m['available'] else ': ' + m['reason']}")
    method = a.method or plan["recommended"]
    if not method:
        sys.exit("No method can run on this machine with this model (reasons above).")
    say(f"Using: {method}")

    title("Step 4 · Settings (automatic)")
    rec = api("POST", "/api/recommend", {"model": a.model, "dataset_id": ds["id"], "method": method})
    settings, compute = rec["settings"], rec["compute"]
    if a.max_steps:
        settings["max_steps"] = a.max_steps
    overridden = set()
    for item in a.set:  # --set KEY=VALUE: change a setting by hand
        k, _, v = item.partition("=")
        if k not in settings:
            sys.exit(f"Unknown setting {k!r}. Known: {', '.join(sorted(settings))}")
        try:
            settings[k] = json.loads(v)
        except ValueError:
            settings[k] = v.split(",") if isinstance(settings[k], list) else v
        overridden.add(k)
    for k, n in rec["notes"].items():
        if n.get("basic") or k == "max_steps" or k in overridden:
            reason = ("Set by hand (--set)." if k in overridden else
                      "Quick test: training stops after this many steps." if k == "max_steps" and a.max_steps else n.get("reason"))
            say(f"  {n['label']:28} {json.dumps(settings.get(k)):>12}   {short(reason, 80)}")

    title("Step 5 · Compute and estimate")
    est = api("POST", "/api/estimate", {"model": a.model, "dataset_id": ds["id"], "settings": settings, "compute": compute})
    say(f"Device {compute['device']} · precision {compute['precision']} · time limit {compute['max_runtime_min']} min")
    say(f"Estimate: {est['steps']} steps, {est['examples']} examples, ~{est['memory_gb']} GB of {est['budget_gb']} GB, "
        f"~{est['minutes']} min")
    for w in est.get("warnings") or []:
        say(f"  ! {w}")
    if a.plan_only:
        return None

    title("Step 6 · Start")
    if not a.yes and input("Start training now? [y/N] ").strip().lower() != "y":
        sys.exit("Not started.")
    name = a.name or f"{a.model.split('/')[-1]}-{method}-{time.strftime('%m%d-%H%M')}"
    job = api("POST", "/api/jobs", {"name": name, "model": a.model, "dataset_id": ds["id"], "method": method,
                                    "settings": settings, "compute": compute})
    return job["id"]


# ------------------------------------------------------------------ step 7

def watch_training(job_id):
    title(f"Step 7 · Training ({job_id})")
    say("Ctrl+C = stop and keep the progress. If this terminal closes, the training continues.")
    last, stopping = None, False
    while True:
        try:
            j = api("GET", f"/api/jobs/{job_id}")
            if j["status"] in ("completed", "failed", "stopped"):
                break
            loss = lambda v: "-" if v is None else f"{v:.3f}"
            line = (f"{time.strftime('%H:%M:%S')} {j['status']:8} {j.get('stage') or '':9} step {j['step']}/{j['max_steps']} "
                    f"epoch {j['epoch']:.2f} | loss {loss(j['last_train_loss'])} | val loss {loss(j['last_eval_loss'])} "
                    f"| {mins(j['duration'])} so far, ~{mins(j['eta_sec'])} left")
            key = (j["status"], j.get("stage"), j["step"], j["last_eval_loss"])
            if key != last:
                print(line, flush=True)  # live lines on screen only; the report gets the summary
                last = key
            time.sleep(10)
        except KeyboardInterrupt:
            if stopping:
                sys.exit(f"\nStopped watching. The job keeps going: python gpu_run.py --job {job_id}")
            stopping = True
            say("\nStopping after the current step (what was learned so far is kept). Ctrl+C again to stop watching.")
            api("POST", f"/api/jobs/{job_id}/stop", {})
    cfg, pr = j["config"], j["progress"] or {}
    ev = pr.get("eval_loss") or []
    say(f"Status: {j['status']}{' · ' + j['stopped_early'] if j.get('stopped_early') else ''}")
    say(f"Steps {j['step']}/{j['max_steps']} · real time {mins(j['duration'])} "
        f"(estimated {cfg.get('estimate', {}).get('minutes')} min) · trainable {pr.get('trainable_params')} "
        f"of {pr.get('total_params')} weights")
    if ev:
        say(f"Validation loss: {ev[0][1]:.3f} at the start -> {ev[-1][1]:.3f} at the end "
            f"({' -> '.join(f'{v:.3f}' for _, v in ev)})")
    if j["status"] == "failed":
        say(f"ERROR: {j.get('error')}\n--- last log lines ---\n{j.get('log', '')[-3000:]}")
        sys.exit(1)
    return j


# ------------------------------------------------------------------ step 8

def wait_eval(job_id):
    shown = None
    while True:
        j = api("GET", f"/api/jobs/{job_id}")
        e = j.get("eval") or {}
        if e.get("status") in ("completed", "failed"):
            return j
        if j.get("eval_status") is None and not e:
            return j  # no evaluation planned
        progress = (e.get("done"), e.get("total"))
        if progress != shown:
            print(f"{time.strftime('%H:%M:%S')} evaluating: {progress[0] or 0}/{progress[1] or '?'} questions", flush=True)
            shown = progress
        time.sleep(10)


def show_eval(j):
    e = j.get("eval") or {}
    if e.get("status") == "failed":
        say(f"Evaluation failed: {e.get('error')}")
        return
    s = e.get("summary") or {}
    if not s:
        say("No evaluation results.")
        return
    say(f"{'':22}{'all':>18}{'trained':>18}{'test (unseen)':>18}")
    rows = [("accuracy", "accuracy", pct), ("avg F1", "avg_f1", lambda v: "-" if v is None else f"{v:.3f}"),
            ("number accuracy", "numeric_accuracy", pct), ("MAPE", "mape", lambda v: "-" if v is None else f"{v}%"),
            ("relative RMSE", "rel_rmse", lambda v: "-" if v is None else f"{v}%"),
            ("answers w/o number", "no_number", lambda v: "-" if v is None else str(v))]
    for label, k, fmt in rows:
        cells = []
        for part in ("all", "trained", "test"):
            p = s.get(part) or {}
            cells.append(f"{fmt((p.get('base') or {}).get(k))} -> {fmt((p.get('tuned') or {}).get(k))}")
        say(f"  {label:20}" + "".join(f"{c:>18}" for c in cells))
    n = (s.get("all") or {}).get("base", {}).get("n")
    if s.get("val_loss"):
        say(f"  validation loss      {s['val_loss']['base']} -> {s['val_loss']['tuned']}")
    say(f"  (base model -> fine-tuned model, {n} questions)")
    for r in (e.get("rows") or [])[:10]:
        ok = lambda sc: "right" if (sc or {}).get("correct") else "wrong"
        say(f"\n  [{r.get('group')}] {short(r['question'], 100)}")
        say(f"    correct: {short(r['correct'], 100)}")
        say(f"    base   ({ok(r.get('base_score'))}): {short(r['base'], 100)}")
        say(f"    tuned  ({ok(r.get('tuned_score'))}): {short(r['tuned'], 100)}")


# ------------------------------------------------------------------ Playground and step 9

def playground(job_id, questions):
    title("Playground · original vs fine-tuned")
    for q in questions:
        code, r = call_when_free("POST", "/api/chat", {"job_id": job_id, "message": q, "compare": True, "max_new_tokens": 120})
        if code != 200:
            say(f"  {q}\n    could not ask: HTTP {code} {r.get('detail') if isinstance(r, dict) else r}")
            continue
        say(f"  Q: {q}  ({r['seconds']} s)")
        say(f"    original:   {short(r['base'], 300)}")
        say(f"    fine-tuned: {short(r['tuned'], 300)}")


def save_and_deploy(job_id, name, deploy=True):
    title("Step 9 · Save to the Model Hub (merge)")
    hub = api("POST", f"/api/jobs/{job_id}/save", {"name": name})
    hub_id, t0 = hub["id"], time.time()
    while hub["status"] == "building":
        print(f"{time.strftime('%H:%M:%S')} merging… {mins(time.time() - t0)}", flush=True)
        time.sleep(15)
        hub = api("GET", f"/api/hub/{hub_id}")
    if hub["status"] != "ready":
        say(f"Save failed: {hub.get('error')}\n{hub.get('log', '')}")
        sys.exit(1)
    say(f"Saved: {hub_id} · {hub.get('size_gb')} GB · took {mins(time.time() - t0)}")
    if not deploy:
        return
    title("Step 9 · Deploy and test the API")
    dep = api("POST", f"/api/hub/{hub_id}/deploy")
    key = dep["api_key"]
    key_file = HERE / "runs" / f"api_key_{hub_id}.txt"
    key_file.write_text(key + "\n", encoding="utf-8")
    os.chmod(key_file, 0o600)
    say(f"API key saved to {key_file} (only you can read it; it is not printed here). Key starts with {key[:8]}…")
    body = {"model": hub_id, "messages": [{"role": "user", "content": DEFAULT_QUESTIONS[0]}], "max_tokens": 80}
    t0 = time.time()
    code, r = call("POST", "/v1/chat/completions", body, key=key)
    answer = short(r["choices"][0]["message"]["content"], 200) if code == 200 else r
    say(f"POST /v1/chat/completions with the key  -> HTTP {code} in {time.time() - t0:.1f} s: {answer}")
    code, _ = call("POST", "/v1/chat/completions", body, key="fts-wrong-key")
    say(f"POST /v1/chat/completions with a wrong key -> HTTP {code} (401 expected)")


# ------------------------------------------------------------------ main

def main():
    global _report
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dataset", help="dataset id (default: the POC sample)")
    p.add_argument("--method", choices=["qlora", "lora", "full"], help="default: the recommended one")
    p.add_argument("--max-steps", type=int, default=0, help="stop training after this many steps (quick test)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="change a setting by hand, e.g. lora_r=64 or target_modules=q_proj,k_proj,v_proj")
    p.add_argument("--name")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--job", help="continue with an existing job")
    p.add_argument("--eval", nargs=2, type=int, metavar=("TRAINED", "TEST"), help="run the evaluation again with more questions")
    p.add_argument("--ask", action="append", help="Playground question (can repeat)")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--no-deploy", action="store_true")
    p.add_argument("--yes", action="store_true", help="do not ask before starting the training")
    a = p.parse_args()

    job_id = a.job or plan_and_start(a)
    if not job_id:
        return
    (HERE / "runs").mkdir(exist_ok=True)
    _report = HERE / "runs" / f"{job_id}.txt"
    say(f"\n##### Fine-Tune Studio run {job_id} · {time.strftime('%Y-%m-%d %H:%M')} · report: {_report}")

    j = watch_training(job_id)
    if a.eval:
        title(f"Step 8 · Evaluation again: {a.eval[0]} trained + {a.eval[1]} unseen questions")
        j = wait_eval(job_id)  # let the automatic one finish first
        api("POST", f"/api/jobs/{job_id}/evaluate", {"n_trained": a.eval[0], "n_test": a.eval[1]})
        time.sleep(3)
    else:
        title("Step 8 · Evaluation (starts by itself after training)")
    j = wait_eval(job_id)
    show_eval(j)
    playground(job_id, a.ask or DEFAULT_QUESTIONS)
    if not a.no_save and not j.get("hub_id"):
        save_and_deploy(job_id, j["name"], deploy=not a.no_deploy)
    elif j.get("hub_id"):
        say(f"\nAlready in the Model Hub: {j['hub_id']} ({j.get('hub_status')})")
    say(f"\nDone. Report: {_report}")


if __name__ == "__main__":
    main()
