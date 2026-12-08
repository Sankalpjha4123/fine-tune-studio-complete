"""Fine-Tune Studio: a local fine-tuning UI (FastAPI backend).

Run:  ..\\.venv\\Scripts\\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8800
Then open http://127.0.0.1:8800

Flow: upload any dataset -> automatic cleaning -> method/settings/compute chosen for the hardware ->
training -> automatic evaluation against the base model -> save (merge) to the Model Hub -> deploy with an API key.
"""
import gc
import hashlib
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import common
import dataprep
import planner

PY = sys.executable
FLAGS = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
ACTIVE = ("queued", "starting", "running")
MAX_UPLOAD_MB = 500

train_procs, eval_procs, merge_procs = {}, {}, {}   # id -> (Popen, log file)
conv_procs = {}  # dataset id -> (Popen, log file): writing questions from a document
state_lock = threading.Lock()
deploy_lock = threading.Lock()
gen_lock = threading.Lock()
_model_cache = {"key": None, "model": None, "tokenizer": None}


# ---------------------------------------------------------------- helpers

def job_path(job_id):
    d = common.JOBS / job_id
    if not re.fullmatch(r"[\w.-]+", job_id) or not (d / "config.json").exists():
        raise HTTPException(404, "Job not found")
    return d


def hub_path(hub_id):
    d = common.HUB / hub_id
    if not re.fullmatch(r"[\w.-]+", hub_id) or not (d / "meta.json").exists():
        raise HTTPException(404, "Model not found in the hub")
    return d


def dataset_meta(ds_id):
    if not re.fullmatch(r"[\w.-]+", ds_id or ""):
        raise HTTPException(404, "Dataset not found")
    meta = common.read_json(common.DATASETS / ds_id / "meta.json")
    if not meta:
        raise HTTPException(404, "Dataset not found")
    return meta


def hub_for_job(job_id):
    for d in common.HUB.iterdir():
        m = common.read_json(d / "meta.json") or {}
        if m.get("job_id") == job_id:
            return m
    return None


def job_summary(job_id):
    d = common.JOBS / job_id
    cfg = common.read_json(d / "config.json", {})
    st = common.read_json(d / "status.json", {})
    pr = common.read_json(d / "progress.json", {}) or {}
    ev = common.read_json(d / "eval.json", {}) or {}
    end = st.get("finished_at") or (time.time() if st.get("status") == "running" else None)
    hub = hub_for_job(job_id)
    ev_all = (ev.get("summary") or {}).get("all") or {}
    return {
        "id": job_id, "name": cfg.get("name"), "model": cfg.get("model"),
        "method": (cfg.get("settings") or {}).get("method"), "device": (cfg.get("compute") or {}).get("device", "cpu"),
        "dataset_id": cfg.get("dataset_id"), "dataset_name": cfg.get("dataset_name"),
        "created_at": cfg.get("created_at"), "status": st.get("status", "queued"), "error": st.get("error"),
        "stopping": (d / "stop.flag").exists() and st.get("status") in ACTIVE,
        "stopped_early": st.get("stopped_early") or pr.get("stopped_early"),
        "stage": pr.get("stage"), "step": pr.get("step", 0), "max_steps": pr.get("max_steps", 0),
        "epoch": pr.get("epoch", 0), "eta_sec": pr.get("eta_sec"),
        "duration": (end - st["started_at"]) if end and st.get("started_at") else None,
        "last_train_loss": (pr.get("train_loss") or [[None, None]])[-1][1],
        "last_eval_loss": (pr.get("kept") or {}).get("eval_loss", (pr.get("eval_loss") or [[None, None]])[-1][1]),
        "eval_status": ev.get("status") or ("pending" if cfg.get("auto_eval") and st.get("status") == "completed" else None),
        "eval_done": ev.get("done"), "eval_total": ev.get("total"),
        "accuracy": {"base": (ev_all.get("base") or {}).get("accuracy"), "tuned": (ev_all.get("tuned") or {}).get("accuracy")},
        "hub_id": hub["id"] if hub else None, "hub_status": hub["status"] if hub else None,
        "has_weights": (d / "adapter").exists() or (d / "model").exists(),
    }


def tail(path, lines=80):
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def spawn(script, args, log_path):
    log = open(log_path, "a", encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([PY, str(common.ROOT / script), *map(str, args)], cwd=str(common.ROOT),
                            stdout=log, stderr=subprocess.STDOUT, creationflags=FLAGS, env=env)
    return proc, log


def load_deployments():
    return common.read_json(common.DEPLOYMENTS, {}) or {}


def save_deployments(data):
    common.write_json(common.DEPLOYMENTS, data)


def busy():
    """Name of the heavy task using the machine (training, evaluation or saving), or None."""
    for name, procs in (("training", train_procs), ("evaluation", eval_procs), ("saving to the Model Hub", merge_procs),
                        ("writing questions from a document", conv_procs)):
        # a process that has exited is not busy, even before the scheduler (every 2 s) has removed it
        if any(proc.poll() is None for proc, _ in list(procs.values())):
            return name
    return None


def release_chat_model():
    """Free the Playground / API model before a heavy task starts.
    On a GPU the chat model (about 15 GB for a 7B model) would otherwise stay in GPU memory
    and the training, evaluation or merge would run out of memory."""
    with gen_lock:  # waits for an answer that is being generated right now
        if _model_cache["key"] is not None:
            print(f"[studio] freeing the chat model {_model_cache['key'][0]}", flush=True)
            _model_cache.update(key=None, model=None, tokenizer=None)
    # the GPU memory is given back even if the model was dropped earlier (e.g. when its job was deleted)
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def start_eval(job_id, n_trained=5, n_test=5):
    release_chat_model()
    d = common.JOBS / job_id
    total = max(10, n_trained + n_test)
    common.write_json(d / "eval.json", {"status": "running", "done": 0, "total": total, "rows": []})
    eval_procs[job_id] = spawn("eval_worker.py", [d, n_trained, n_test], d / "eval_log.txt")


# ---------------------------------------------------------------- scheduler

def start_job(job_id):
    release_chat_model()
    d = common.JOBS / job_id
    st = common.read_json(d / "status.json", {}) or {}
    st.update(status="starting", started_at=time.time())
    common.write_json(d / "status.json", st)
    train_procs[job_id] = spawn("train_worker.py", [d], d / "log.txt")


def reap(procs, on_exit):
    for key, (proc, log) in list(procs.items()):
        if proc.poll() is None:
            continue
        log.close()
        del procs[key]
        on_exit(key, proc.returncode)


def _train_exit(job_id, code):
    d = common.JOBS / job_id
    st = common.read_json(d / "status.json", {}) or {}
    if st.get("status") in ("starting", "running"):
        st.update(status="failed" if code else "completed", finished_at=time.time())
        if code:
            st["error"] = st.get("error") or f"Training process exited with code {code}"
        common.write_json(d / "status.json", st)
    (d / "stop.flag").unlink(missing_ok=True)
    cfg = common.read_json(d / "config.json", {}) or {}
    if st.get("status") == "completed" and cfg.get("auto_eval", True):
        start_eval(job_id, *cfg.get("eval_n", [5, 5]))  # step 8 starts by itself


def _eval_exit(job_id, code):
    d = common.JOBS / job_id
    ev = common.read_json(d / "eval.json", {}) or {}
    if ev.get("status") == "running":
        ev.update(status="failed", error=ev.get("error") or "Evaluation process stopped")
        common.write_json(d / "eval.json", ev)


def _merge_exit(hub_id, code):
    m = common.read_json(common.HUB / hub_id / "meta.json", {}) or {}
    if m.get("status") == "building":
        m.update(status="failed", error=m.get("error") or f"Save process exited with code {code}")
        common.write_json(common.HUB / hub_id / "meta.json", m)


def _conv_exit(ds_id, code):
    path = common.DATASETS / ds_id / "questions.json"
    st = common.read_json(path, {}) or {}
    if st.get("status") == "running":
        st.update(status="failed", error=st.get("error") or f"The question writer stopped (exit code {code})",
                  finished_at=time.time())
        common.write_json(path, st)


def scheduler():
    while True:
        try:
            with state_lock:
                reap(train_procs, _train_exit)
                reap(eval_procs, _eval_exit)
                reap(merge_procs, _merge_exit)
                reap(conv_procs, _conv_exit)
                if not (train_procs or eval_procs or merge_procs or conv_procs):  # one heavy task at a time on this machine
                    queued = []
                    for d in common.JOBS.iterdir():
                        st = common.read_json(d / "status.json", {}) or {}
                        if st.get("status") == "queued":
                            queued.append((common.read_json(d / "config.json", {}).get("created_at", 0), d.name))
                    if queued:
                        start_job(sorted(queued)[0][1])
        except Exception as exc:  # keep the loop alive
            print("[studio] scheduler error:", exc, flush=True)
        time.sleep(2)


def recover():
    """Work that was running when the server stopped cannot continue."""
    for d in common.JOBS.iterdir():
        st = common.read_json(d / "status.json", {}) or {}
        if st.get("status") in ("starting", "running"):
            st.update(status="stopped", error="The server restarted while this job was running", finished_at=time.time())
            common.write_json(d / "status.json", st)
        (d / "stop.flag").unlink(missing_ok=True)
        ev = common.read_json(d / "eval.json", {}) or {}
        if ev.get("status") == "running":
            ev.update(status="failed", error="The server restarted during evaluation")
            common.write_json(d / "eval.json", ev)
    for d in common.DATASETS.iterdir():
        q = common.read_json(d / "questions.json", {}) or {}
        if q.get("status") == "running":
            q.update(status="failed", error="The server restarted while questions were being written")
            common.write_json(d / "questions.json", q)
    for d in common.UPLOADS.iterdir():  # uploads that were never turned into a dataset
        if time.time() - d.stat().st_mtime > 86400:
            shutil.rmtree(d, ignore_errors=True)
    for d in common.HUB.iterdir():
        m = common.read_json(d / "meta.json", {}) or {}
        if m.get("status") == "building":
            m.update(status="failed", error="The server restarted while saving")
            common.write_json(d / "meta.json", m)


@asynccontextmanager
async def lifespan(_app):
    recover()
    threading.Thread(target=scheduler, daemon=True).start()
    threading.Thread(target=planner.hardware, daemon=True).start()  # load PyTorch early so the first page is fast
    yield


app = FastAPI(title="Fine-Tune Studio", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(common.ROOT / "static")), name="static")


@app.get("/")
def index():
    # no-cache: the browser asks again every time (a cheap 304 when unchanged), so after an update it
    # picks up the new ?v= links instead of keeping an old page that loads the old app.js
    return FileResponse(common.ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------- hardware + models

@app.get("/api/hardware")
def get_hardware():
    return planner.hardware()


@app.get("/api/models")
def list_models():
    hw = planner.hardware()
    out = []
    for m in common.MODELS:
        fits = not (m["gpu_required"] and not hw["cuda"])
        out.append(dict(m, cached=common.model_cached(m["id"]), trainable_here=fits,
                        reason=None if fits else "Needs an NVIDIA GPU; this machine has none."))
    return {"cuda": hw["cuda"], "models": out, "target_modules": common.TARGET_MODULES}


# ---------------------------------------------------------------- datasets

def used_by(ds_id):
    out = []
    for d in common.JOBS.iterdir():
        cfg = common.read_json(d / "config.json", {}) or {}
        if cfg.get("dataset_id") == ds_id:
            st = common.read_json(d / "status.json", {}) or {}
            out.append({"id": d.name, "name": cfg.get("name"), "status": st.get("status")})
    return out


@app.get("/api/datasets")
def list_datasets():
    metas = [common.read_json(d / "meta.json") for d in common.DATASETS.iterdir() if (d / "meta.json").exists()]
    metas = [dict(m, used_by=used_by(m["id"])) for m in metas if m]
    return sorted(metas, key=lambda m: m["created_at"], reverse=True)


@app.get("/api/datasets/{ds_id}")
def get_dataset(ds_id: str):
    meta = dataset_meta(ds_id)
    d = common.DATASETS / ds_id
    excluded = common.read_jsonl(d / "excluded.jsonl", limit=200) if (d / "excluded.jsonl").exists() else []
    return dict(meta, preview=common.read_jsonl(d / "train.jsonl", limit=5), excluded=excluded, used_by=used_by(ds_id),
                questions=common.read_json(d / "questions.json", None))


@app.delete("/api/datasets/{ds_id}")
def delete_dataset(ds_id: str):
    dataset_meta(ds_id)
    if any(j["status"] in ACTIVE for j in used_by(ds_id)):
        raise HTTPException(409, "A job using this dataset is still queued or running")
    if ds_id in conv_procs:
        raise HTTPException(409, "Questions are still being written from this dataset")
    shutil.rmtree(common.DATASETS / ds_id)
    return {"deleted": ds_id}


def writer_model():
    """The model that writes questions from documents: the 7B model on a GPU, else the best small one on the CPU."""
    hw = planner.hardware()
    fits = [m for m in common.MODELS if hw["cuda"] or not m["gpu_required"]] or common.MODELS
    # prefer a model that is already downloaded, then the biggest one
    best = max(fits, key=lambda m: (common.model_cached(m["id"]), planner.model_spec(m["id"])["params_b"]))
    return best["id"]


@app.post("/api/datasets/{ds_id}/questions")
def make_questions(ds_id: str, payload: dict = Body(default={})):
    """Write question-answer pairs from a document dataset (plain text) into a new Q&A dataset (convert_worker.py)."""
    meta = dataset_meta(ds_id)
    if meta.get("kind") != "text":
        raise HTTPException(400, "This dataset already has questions and answers")
    n = int(payload.get("per_passage", 5))
    n = 0 if n <= 0 else min(10, n)  # 0 = a question for every fact (augment.write_doc_questions)
    d = common.DATASETS / ds_id
    with state_lock:
        if ds_id in conv_procs:
            raise HTTPException(409, "Questions are already being written from this dataset")
        if busy():
            raise HTTPException(409, f"The machine is busy with {busy()}. Start this when it finishes.")
        release_chat_model()
        model_id = payload.get("model") or writer_model()
        new_id = common.new_id("ds")
        prev = common.read_json(d / "questions.json", {}) or {}
        if prev.get("model") != model_id or prev.get("per_passage") != n:
            (d / "questions_raw.jsonl").unlink(missing_ok=True)  # different writer or count: start over
        common.write_json(d / "questions.json", {"status": "running", "stage": "starting", "model": model_id,
                                                 "per_passage": n, "new_id": new_id, "started_at": time.time(),
                                                 "done": 0, "total": (meta.get("counts") or {}).get("train", 0)})
        conv_procs[ds_id] = spawn("convert_worker.py", [d, new_id, model_id, n], d / "questions_log.txt")
    return common.read_json(d / "questions.json")


def save_meta(ds_id, **fields):
    meta = dict(id=ds_id, created_at=time.time(), **fields)
    common.write_json(common.DATASETS / ds_id / "meta.json", meta)
    return meta


@app.post("/api/datasets/sample")
def import_sample():
    for m in list_datasets():
        if m.get("source") == "POC sample":
            return m
    files = {s: common.SAMPLE_DIR / f"{s}.jsonl" for s in ("train", "val", "test")}
    if not all(p.exists() for p in files.values()):
        raise HTTPException(404, "The POC's train/val/test.jsonl files were not found next to the studio folder")
    ds_id = common.new_id("ds")
    d = common.DATASETS / ds_id
    d.mkdir(parents=True)
    rows = {}
    for s, p in files.items():
        rows[s] = common.read_jsonl(p)
        common.write_jsonl(d / f"{s}.jsonl", rows[s])
    lengths = sorted(sum(len(m["content"]) for m in r["messages"]) for r in rows["train"])
    return save_meta(ds_id, name="financial-qa-10K (POC split)", source="POC sample", kind="qa", structure="chat",
                     structure_label="Chat format (messages)",
                     counts={s: len(v) for s, v in rows.items()},
                     stats={"rows_in": sum(len(v) for v in rows.values()), "kept": sum(len(v) for v in rows.values())},
                     avg_chars=round(sum(lengths) / len(lengths)), p95_chars=lengths[int(len(lengths) * 0.95)],
                     has_context=True, has_group=True,
                     note="The POC split: 6 companies held out for test (AXP, COST, EA, GIS, KR, PLTR)")


@app.post("/api/uploads")
async def upload_file(file: UploadFile = File(...)):
    """Step 1 of adding data: save the file and detect what it is."""
    name = Path(file.filename or "data").name
    if not dataprep.is_supported(name):
        raise HTTPException(400, f"{Path(name).suffix or 'This file type'} is not supported. Use {dataprep.SUPPORTED_TEXT}.")
    up_id = common.new_id("up")
    d = common.UPLOADS / up_id
    d.mkdir(parents=True)
    path = d / re.sub(r"[^\w.\- ]", "_", name)
    size = 0
    with open(path, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB << 20:
                f.close()
                shutil.rmtree(d)
                raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB")
            f.write(chunk)
    try:  # in a worker thread: a big archive (e.g. 1 GB of SEC data) takes a while and must not freeze the app
        info = await run_in_threadpool(dataprep.inspect, path)
    except Exception as exc:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"Could not read the file: {exc}")
    return {"upload_id": up_id, "filename": name, "size_mb": round(size / 1e6, 2), "inspect": info}


@app.post("/api/datasets/prepare")
def prepare_dataset(payload: dict = Body(...)):
    """Step 2: clean, convert to chat JSONL and split. Runs automatically when the columns were recognised."""
    up_id = payload.get("upload_id", "")
    d = common.UPLOADS / up_id
    if not re.fullmatch(r"[\w.-]+", up_id) or not d.exists():
        raise HTTPException(404, "Upload not found; upload the file again")
    src = next((p for p in sorted(d.iterdir()) if p.is_file()), None)  # the uploaded file (an archive is unpacked next to it)
    if src is None:
        raise HTTPException(404, "Upload not found; upload the file again")
    generate = bool(payload.get("generate"))  # no questions in the file: generate them from the table
    mapping = None if generate else (payload.get("mapping") or None)
    if mapping:
        mapping = {k: v for k, v in mapping.items() if v}
        if not (mapping.get("question") and mapping.get("answer")):
            raise HTTPException(400, "Choose which column is the question and which is the answer")
    ds_id = common.new_id("ds")
    out = common.DATASETS / ds_id
    try:
        fields, report = dataprep.prepare(src, out, mapping, generate=generate)
    except Exception as exc:
        shutil.rmtree(out, ignore_errors=True)
        raise HTTPException(400, str(exc))
    try:  # only used for the page count; the dataset is already written
        info = dataprep.inspect(src)
    except Exception:
        info = {}
    meta = save_meta(ds_id, name=(payload.get("name") or src.stem).strip(), source=src.name,
                     structure_label=dataprep.STRUCTURE_LABELS.get(fields["structure"], fields["structure"]),
                     stats=report, pages=info.get("pages"), **fields)
    shutil.rmtree(d, ignore_errors=True)
    return dict(meta, preview=common.read_jsonl(out / "train.jsonl", limit=3),
                excluded=common.read_jsonl(out / "excluded.jsonl", limit=200), used_by=[])


# ---------------------------------------------------------------- planning (steps 3-6)

def _plan_inputs(payload):
    model_id = (payload.get("model") or "").strip()
    if not model_id:
        raise HTTPException(400, "Choose a base model")
    meta = dataset_meta(payload.get("dataset_id", ""))
    return planner.model_spec(model_id), planner.dataset_stats(meta), planner.hardware()


@app.post("/api/plan")
def plan(payload: dict = Body(...)):
    spec, ds, hw = _plan_inputs(payload)
    ms, rec = planner.methods(spec, ds, hw, payload.get("device"))
    return {"hardware": hw, "model": spec, "dataset": ds, "methods": ms, "recommended": rec}


@app.post("/api/recommend")
def recommend(payload: dict = Body(...)):
    spec, ds, hw = _plan_inputs(payload)
    method = payload.get("method") or "lora"
    return planner.recommend(spec, ds, method, hw, payload.get("compute"), payload.get("goal") or "unseen",
                             fit_time=bool(payload.get("fit_time")))  # only "Fit settings to this time limit" cuts to the limit


@app.post("/api/estimate")
def estimate(payload: dict = Body(...)):
    spec, ds, hw = _plan_inputs(payload)
    return planner.estimate(spec, ds, payload["settings"], payload.get("compute") or {}, hw)


# ---------------------------------------------------------------- jobs (steps 7-8)

@app.get("/api/jobs")
def list_jobs():
    jobs = [job_summary(d.name) for d in common.JOBS.iterdir() if (d / "config.json").exists()]
    return sorted(jobs, key=lambda j: j["created_at"] or 0, reverse=True)


@app.post("/api/jobs")
def create_job(payload: dict = Body(...)):
    spec, ds, hw = _plan_inputs(payload)
    meta = dataset_meta(payload["dataset_id"])
    settings = dict(payload.get("settings") or {})
    compute = dict(payload.get("compute") or {})
    method = payload.get("method") or settings.get("method") or "lora"
    ms, _ = planner.methods(spec, ds, hw, compute.get("device"))
    choice = next((m for m in ms if m["id"] == method), None)
    if not choice or not choice["available"]:
        raise HTTPException(400, f"{method.upper()} cannot run here: {choice['reason'] if choice else 'unknown method'}")
    base = planner.recommend(spec, ds, method, hw, compute)
    settings = {**base["settings"], **settings, "method": method}
    compute = dict(base["compute"], **compute)
    if method != "full" and not settings.get("target_modules"):
        raise HTTPException(400, "Choose at least one target module")
    job_id = common.new_id("job")
    d = common.JOBS / job_id
    d.mkdir(parents=True)
    common.write_json(d / "config.json", {
        "id": job_id, "name": (payload.get("name") or job_id).strip(), "model": spec["id"],
        "dataset_id": meta["id"], "dataset_name": meta["name"], "settings": settings, "compute": compute,
        "auto_eval": True, "eval_n": [5, 5],
        "estimate": planner.estimate(spec, ds, settings, compute, hw), "created_at": time.time()})
    common.write_json(d / "status.json", {"status": "queued"})
    return job_summary(job_id)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    d = job_path(job_id)
    return dict(job_summary(job_id),
                config=common.read_json(d / "config.json"),
                progress=common.read_json(d / "progress.json", {}),
                eval=common.read_json(d / "eval.json"),
                log=tail(d / "log.txt"),
                hub=hub_entry(hub) if (hub := hub_for_job(job_id)) else None)


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str, payload: dict = Body(default={})):
    """Stop keeps what was learned so far (the adapter is saved); force ends the process at once."""
    d = job_path(job_id)
    with state_lock:
        st = common.read_json(d / "status.json", {}) or {}
        pr = common.read_json(d / "progress.json", {}) or {}
        if st.get("status") == "queued":
            st.update(status="stopped", finished_at=time.time())
            common.write_json(d / "status.json", st)
        elif job_id in train_procs:
            if pr.get("stage") == "training" and not payload.get("force"):
                (d / "stop.flag").write_text("stop", encoding="utf-8")
            else:
                proc, log = train_procs.pop(job_id)
                proc.terminate()
                proc.wait(timeout=30)
                log.close()
                st.update(status="stopped", finished_at=time.time())
                common.write_json(d / "status.json", st)
                (d / "stop.flag").unlink(missing_ok=True)
    return job_summary(job_id)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    d = job_path(job_id)
    st = common.read_json(d / "status.json", {}) or {}
    if st.get("status") in ACTIVE or job_id in eval_procs:
        raise HTTPException(409, "Stop the job before deleting it")
    with deploy_lock:
        deps = load_deployments()
        if deps.pop(job_id, None):
            save_deployments(deps)
    if _model_cache["key"] and job_id in str(_model_cache["key"]):
        release_chat_model()
    shutil.rmtree(d)
    return {"deleted": job_id}


@app.post("/api/jobs/{job_id}/evaluate")
def evaluate_job(job_id: str, payload: dict = Body(default={})):
    d = job_path(job_id)
    if not ((d / "adapter").exists() or (d / "model").exists()):
        raise HTTPException(400, "The job has no trained model yet")
    with state_lock:
        if job_id in eval_procs:
            raise HTTPException(409, "An evaluation is already running for this job")
        if busy():
            raise HTTPException(409, f"The machine is busy with {busy()}. Start the evaluation when it finishes.")
        n_trained = max(0, min(50, int(payload.get("n_trained", 5))))
        n_test = max(0, min(50, int(payload.get("n_test", 5))))
        start_eval(job_id, n_trained, n_test)
    return {"started": True}


# ---------------------------------------------------------------- Model Hub (step 9)

@app.post("/api/jobs/{job_id}/save")
def save_to_hub(job_id: str, payload: dict = Body(default={})):
    d = job_path(job_id)
    s = job_summary(job_id)
    if not s["has_weights"]:
        raise HTTPException(400, "Train the model before saving it")
    existing = hub_for_job(job_id)
    if existing and existing["status"] in ("building", "ready"):
        return existing
    if busy():
        raise HTTPException(409, f"The machine is busy with {busy()}. Save when it finishes.")
    cfg = common.read_json(d / "config.json")
    ev = common.read_json(d / "eval.json", {}) or {}
    name = re.sub(r"[^\w.-]+", "-", (payload.get("name") or cfg["name"]).strip()).strip("-") or job_id
    hub_id = name if not (common.HUB / name).exists() else f"{name}-{secrets.token_hex(2)}"
    h = common.HUB / hub_id
    if h.exists():
        shutil.rmtree(h)
    h.mkdir(parents=True)
    meta = {"id": hub_id, "name": name, "job_id": job_id, "job_name": cfg["name"], "base_model": cfg["model"],
            "method": cfg["settings"].get("method"), "dataset_name": cfg["dataset_name"],
            "metrics": (ev.get("summary") or {}), "status": "building", "created_at": time.time()}
    common.write_json(h / "meta.json", meta)
    release_chat_model()
    with state_lock:
        merge_procs[hub_id] = spawn("merge_worker.py", [d, h], h / "log.txt")
    return meta


def hub_entry(m):
    dep = load_deployments().get(m["id"])
    return dict(m, deployed=bool(dep), key_hint=dep and dep.get("key_hint"))


@app.get("/api/hub")
def list_hub():
    out = [hub_entry(common.read_json(d / "meta.json")) for d in common.HUB.iterdir() if (d / "meta.json").exists()]
    return sorted(out, key=lambda m: m["created_at"], reverse=True)


@app.get("/api/hub/{hub_id}")
def get_hub(hub_id: str):
    h = hub_path(hub_id)
    return dict(hub_entry(common.read_json(h / "meta.json")), log=tail(h / "log.txt", 30))


@app.delete("/api/hub/{hub_id}")
def delete_hub(hub_id: str):
    h = hub_path(hub_id)
    if hub_id in merge_procs:
        raise HTTPException(409, "The model is still being saved")
    with deploy_lock:
        deps = load_deployments()
        if deps.pop(hub_id, None):
            save_deployments(deps)
    if _model_cache["key"] and hub_id in str(_model_cache["key"]):
        release_chat_model()
    shutil.rmtree(h)
    return {"deleted": hub_id}


# ---------------------------------------------------------------- deployments (inference)

@app.post("/api/hub/{hub_id}/deploy")
def deploy_hub(hub_id: str):
    h = hub_path(hub_id)
    m = common.read_json(h / "meta.json")
    if m.get("status") != "ready":
        raise HTTPException(400, "The model is not ready yet")
    key = "fts-" + secrets.token_urlsafe(24)
    with deploy_lock:
        deps = load_deployments()
        deps[hub_id] = {"id": hub_id, "target": "hub", "model": hub_id, "created_at": time.time(),
                        "key_sha256": hashlib.sha256(key.encode()).hexdigest(), "key_hint": key[:8] + "…"}
        save_deployments(deps)
    return {"model": hub_id, "api_key": key, "endpoint": "/v1/chat/completions"}


@app.get("/api/deployments")
def list_deployments():
    out = []
    for dep_id, dep in load_deployments().items():
        if dep.get("target") == "hub" and (common.HUB / dep_id / "meta.json").exists():
            m = common.read_json(common.HUB / dep_id / "meta.json")
            out.append(dict(dep, id=dep_id, model=dep_id, kind="Merged model (Model Hub)", base_model=m["base_model"],
                            name=m["name"]))
        elif (common.JOBS / dep_id / "config.json").exists():  # older adapter deployment
            cfg = common.read_json(common.JOBS / dep_id / "config.json")
            out.append(dict(dep, id=dep_id, model=dep_id, kind="Adapter on base model", base_model=cfg["model"],
                            name=cfg["name"]))
    return sorted(out, key=lambda x: x["created_at"], reverse=True)


@app.delete("/api/deployments/{dep_id}")
def undeploy(dep_id: str):
    with deploy_lock:
        deps = load_deployments()
        if not deps.pop(dep_id, None):
            raise HTTPException(404, "Not deployed")
        save_deployments(deps)
    return {"undeployed": dep_id}


def deployment_for(authorization):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Authorization header required. Use 'Authorization: Bearer <api_key>'")
    digest = hashlib.sha256(authorization.split(" ", 1)[1].strip().encode()).hexdigest()
    for dep_id, dep in load_deployments().items():
        if secrets.compare_digest(dep["key_sha256"], digest):
            return dep_id, dep
    raise HTTPException(401, "Invalid API key")


def weights_for(dep_id, dep):
    if dep.get("target") == "hub":
        h = hub_path(dep_id)
        return str(h / "model"), None
    return common.job_weights(job_path(dep_id))


def cached_model(model_id, adapter_dir):
    key = (model_id, str(adapter_dir) if adapter_dir else None)
    if _model_cache["key"] != key:
        if busy() and planner.hardware()["cuda"]:
            raise HTTPException(503, f"The GPU is busy with {busy()}. Chat and the API work again when it finishes.")
        _model_cache.update(key=None, model=None, tokenizer=None)
        model, tok = common.load_model(model_id, adapter_dir)
        _model_cache.update(key=key, model=model, tokenizer=tok)
    return _model_cache["model"], _model_cache["tokenizer"]


@app.get("/v1/models")
def v1_models(authorization: str = Header(None)):
    dep_id, _ = deployment_for(authorization)
    return {"object": "list", "data": [{"id": dep_id, "object": "model", "owned_by": "fine-tune-studio"}]}


@app.post("/v1/chat/completions")
def v1_chat(payload: dict = Body(...), authorization: str = Header(None)):
    dep_id, dep = deployment_for(authorization)
    messages = payload.get("messages") or []
    if not messages:
        raise HTTPException(400, "messages is required")
    model_path, adapter = weights_for(dep_id, dep)
    with gen_lock:
        model, tok = cached_model(model_path, adapter)
        text = common.generate(model, tok, messages, int(payload.get("max_tokens", 128)),
                               float(payload.get("temperature", 0)))
    return {"id": "chatcmpl-" + secrets.token_hex(8), "object": "chat.completion", "created": int(time.time()),
            "model": dep_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


# ---------------------------------------------------------------- playground

@app.post("/api/chat")
def chat(payload: dict = Body(...)):
    message = (payload.get("message") or "").strip()
    if not message:
        raise HTTPException(400, "Type a question")
    job_id = payload.get("job_id")
    if not job_id:
        raise HTTPException(400, "Choose a fine-tuned job")
    d = job_path(job_id)
    model_path, adapter = common.job_weights(d)
    if adapter is None and not (d / "model").exists():
        raise HTTPException(400, "This job has no trained model yet")
    base_id = common.read_json(d / "config.json")["model"]
    messages = ([{"role": "system", "content": payload["system"]}] if payload.get("system") else [])
    messages.append({"role": "user", "content": message})
    max_new, temp = int(payload.get("max_new_tokens", 80)), float(payload.get("temperature", 0))
    t0 = time.time()
    with gen_lock:
        model, tok = cached_model(model_path, adapter)
        tuned = common.generate(model, tok, messages, max_new, temp)
        base = None
        if payload.get("compare", True):
            if adapter:
                with model.disable_adapter():
                    base = common.generate(model, tok, messages, max_new, temp)
            else:  # full fine-tune: the base is a different model
                bm, bt = common.load_model(base_id)
                base = common.generate(bm, bt, messages, max_new, temp)
                del bm
    return {"base": base, "tuned": tuned, "seconds": round(time.time() - t0, 1)}
