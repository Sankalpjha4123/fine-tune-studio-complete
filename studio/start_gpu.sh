#!/usr/bin/env bash
# Start (or restart) Fine-Tune Studio on the GPU workstation, in the background.
#
#   bash start_gpu.sh          start
#   bash start_gpu.sh stop     stop
#
# The server listens on 127.0.0.1:8800 only, so it is reachable just from inside the workstation:
# through JupyterLab's proxy (<your JupyterLab address>/proxy/8800/) or from its terminal.
set -euo pipefail

STUDIO="$(cd "$(dirname "$0")" && pwd)"
WORK=${WORK:-$(cd "$STUDIO/../.." && pwd)}   # the folder the zip was unpacked in (same as setup_gpu.sh)
VENV=${VENV:-$WORK/.venv}
PORT=${PORT:-8800}
PIDFILE="$STUDIO/studio.pid"
LOG="$STUDIO/studio.log"

stop() {
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    kill "$(cat "$PIDFILE")" && echo "Stopped the Studio (pid $(cat "$PIDFILE"))"
    sleep 2
  fi
  rm -f "$PIDFILE"
}

if [ "${1:-}" = "stop" ]; then stop; exit 0; fi
stop  # a restart stops the old server first

export TMPDIR="$WORK/tmp" HF_HOME="${HF_HOME:-$WORK/hf-cache}" PYTHONUNBUFFERED=1
# model downloads: plain HTTPS with a stall timeout (the Xet transfer stalled on the workstation)
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=30 HF_HUB_ETAG_TIMEOUT=30
[ -x "$WORK/cc/bin/gcc" ] && ! command -v gcc >/dev/null && export CC="$WORK/cc/bin/gcc"
mkdir -p "$TMPDIR"
# shellcheck disable=SC1091
. "$VENV/bin/activate"
cd "$STUDIO"
nohup python -m uvicorn app:app --host 127.0.0.1 --port "$PORT" >> "$LOG" 2>&1 &
echo $! > "$PIDFILE"

# Wait until it answers (the first start checks the GPU). Python, not curl: the workstation image has no curl.
for _ in $(seq 1 30); do
  if python - "$PORT" <<'EOF' 2>/dev/null
import json, sys, urllib.request
h = json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/api/hardware", timeout=5))
gpus = ", ".join(f"{g['name']} {g['memory_gb']} GB ({g['free_gb']} GB free)" for g in h["gpus"]) or "none"
print("GPU:", gpus, "| bitsandbytes:", h["bitsandbytes"], "| RAM free:", h["ram_free_gb"], "GB")
EOF
  then
    echo "Fine-Tune Studio is running (pid $(cat "$PIDFILE")). Log: $LOG"
    echo "Use it from this terminal: python $STUDIO/gpu_run.py --plan-only"
    echo "Or in the browser, if JupyterLab has jupyter-server-proxy: <JupyterLab address>/proxy/$PORT/"
    exit 0
  fi
  sleep 2
done
echo "The Studio did not answer within 60 s. Last lines of $LOG:"
tail -n 20 "$LOG"
exit 1
