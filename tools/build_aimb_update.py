# Builds D:\finetune-poc\deploy\aimb-final-setup-update.py: the changed Studio files (LF line endings, zlib+base64)
# plus the install steps. Same pattern as aimb-every-fact-update.py.
import base64, hashlib, zlib
from pathlib import Path

STUDIO = Path(r"D:\finetune-poc\studio")
# file -> md5 prefixes it may have on AIMB now ("missing" = a new file)
EXPECTED = {"augment.py": ["874b4928"], "convert_worker.py": ["de6aa13d"], "dataprep.py": ["d608d909"],
            "train_worker.py": ["5fe30f15"], "eval_worker.py": ["64a81b26"], "static/app.js": ["4b40c59f"],
            "static/index.html": ["360147fc"], "docfacts.py": ["missing"], "tests/test_docfacts.py": ["missing"]}

payload = {}
for f in EXPECTED:
    data = (STUDIO / f).read_bytes().replace(b"\r\n", b"\n")
    payload[f] = (hashlib.md5(data).hexdigest(), base64.b64encode(zlib.compress(data, 9)).decode())
    print(f, hashlib.md5(data).hexdigest()[:8], len(data), "bytes")

script = f'''#!/usr/bin/env python3
"""Fine-Tune Studio update for AIMB, 7 Dec 2026: the final "every fact" setup.
- Make questions (Every fact) reads the whole document in its original order (docfacts.py): every match box is read
  directly (score, scorers, stadium, attendance, referee, assistant referees, fourth official, VAR, managers, captains,
  goalkeepers, Man of the Match), each question naming its match; the rest of the text goes to the model part by
  part with its article and match; a gap check asks again about sentences no question covers; vague questions about
  officials without a team are dropped. The dataset page shows the coverage and the sentences still not covered.
- Training (Remember the data): every validation fact gets extra questions (before, only the 200 sampled for the
  loss); a held-out fact with no usable extra question is trained with its own question and left out of the test.
- Evaluation: a score for each kind of fact (result, scorers, officials, ...).
- New document datasets keep each piece's place in the document.
Run:  ~/work/.venv/bin/python ~/aimb-final-setup-update.py   (add --force to skip the version check)
Backs up every file it changes, writes an undo script, then restarts the Studio if nothing is running."""
import base64, hashlib, json, shutil, subprocess, sys, time, urllib.request, zlib
from pathlib import Path
STUDIO = Path.home() / "work" / "fine-tune-studio" / "studio"
EXPECTED = {EXPECTED!r}
FILES = {payload!r}

def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None

def have(f):
    return (md5(STUDIO / f) or "missing")[:8]

bad = [f"{{f}}: found {{have(f)}}, expected {{want}}" for f, want in EXPECTED.items()
       if have(f) not in want and md5(STUDIO / f) != FILES[f][0]]
if bad and "--force" not in sys.argv:
    print("STOP: these files are not the versions this update expects (nothing was changed):")
    print("\\n".join("  " + b for b in bad))
    sys.exit(1)
if all(md5(STUDIO / f) == FILES[f][0] for f in FILES):
    print("already installed: nothing to do")
    sys.exit(0)
stamp = time.strftime("%Y%m%d-%H%M%S")
backup = Path.home() / "work" / f"backup-finalsetup-{{stamp}}"
undo = ["#!/bin/bash", "set -e"]
for f, (want, b64) in FILES.items():
    dst = STUDIO / f
    if dst.exists():
        (backup / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, backup / f)
        undo.append(f"cp '{{backup / f}}' '{{dst}}'")
    else:
        undo.append(f"rm -f '{{dst}}'")
    data = zlib.decompress(base64.b64decode(b64))
    assert hashlib.md5(data).hexdigest() == want, f
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    print(f"updated {{f}}  {{want[:8]}}")
undo_path = Path.home() / "work" / f"revert-finalsetup-{{stamp}}.sh"
undo_path.write_text("\\n".join(undo + ["echo restored; restart the Studio: bash " + str(STUDIO / "start_gpu.sh")]) + "\\n")
print(f"backup: {{backup}}\\nundo:   bash {{undo_path}}")
for f in ("augment.py", "convert_worker.py", "dataprep.py", "train_worker.py", "eval_worker.py", "docfacts.py"):
    subprocess.run([sys.executable, "-m", "py_compile", str(STUDIO / f)], check=True)
print("python files compile")
for t in ("tests/test_docfacts.py", "tests/test_doc_questions.py"):
    r = subprocess.run([sys.executable, t], cwd=STUDIO, capture_output=True, text=True)
    print("tests", t, ":", (r.stdout.strip().splitlines() or ["no output"])[-1], "" if r.returncode == 0 else r.stdout[-1500:] + r.stderr[-800:])
busy = []
try:
    jobs = json.load(urllib.request.urlopen("http://127.0.0.1:8800/api/jobs", timeout=10))
    busy += [f"job {{j.get('name')}}" for j in jobs if j.get("status") in ("queued", "starting", "running")
             or j.get("eval_status") == "running" or j.get("hub_status") == "building"]
except Exception as exc:
    print("could not ask the Studio for its jobs:", exc)
for q in (STUDIO / "data" / "datasets").glob("*/questions.json"):
    try:
        if json.loads(q.read_text()).get("status") == "running":
            busy.append("questions for " + q.parent.name)
    except Exception:
        pass
if busy:
    print("NOT restarted, still running: " + ", ".join(busy) + ". Restart later with: bash " + str(STUDIO / "start_gpu.sh"))
else:
    subprocess.run(["bash", str(STUDIO / "start_gpu.sh")])
    print("Studio restarted. Reload the Studio page in the browser.")
'''
out = Path(r"D:\finetune-poc\deploy\aimb-final-setup-update.py")
out.write_bytes(script.encode("utf-8"))
print("wrote", out, len(script), "bytes; sha256", hashlib.sha256(script.encode("utf-8")).hexdigest())
