#!/usr/bin/env bash
# Download Qwen 2.5 7B Instruct into the Studio's model cache (~/work/hf-cache).
# Plain HTTPS (Xet off: it stalled twice on this workstation). Watchdog: if the model folder stops
# growing for 60 s, the try is stopped and started again; each try resumes where the last one stopped.
set -u
export HF_HOME="$HOME/work/hf-cache" HF_HUB_DOWNLOAD_TIMEOUT=30 HF_HUB_ETAG_TIMEOUT=30 HF_HUB_DISABLE_XET=1 TMPDIR="$HOME/work/tmp"
. "$HOME/work/.venv/bin/activate"
WATCH="$HF_HOME/hub"   # only the model files; the Xet logs elsewhere in the cache grow all the time
for i in 1 2 3 4 5 6 7 8 9 10; do
  echo "=== try $i at $(date +%H:%M:%S)"
  hf download Qwen/Qwen2.5-7B-Instruct > /dev/null 2>> "$HOME/work/model_download.err" &
  pid=$!; last=-1; still=0; ticks=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 10; ticks=$((ticks + 1))
    now=$(du -sb "$WATCH" | cut -f1)
    if [ "$now" = "$last" ]; then still=$((still + 10)); else still=0; last=$now; fi
    [ $((ticks % 6)) -eq 0 ] && echo "  $(date +%H:%M:%S) model files $((now / 1000000)) MB"
    if [ "$still" -ge 60 ]; then echo "  stalled for 60 s, restarting"; kill "$pid"; sleep 3; kill -9 "$pid" 2>/dev/null; break; fi
  done
  wait "$pid"; rc=$?
  if [ "$rc" -eq 0 ]; then echo "DOWNLOAD_OK at $(date +%H:%M:%S)"; du -sh "$WATCH"; exit 0; fi
  echo "  try $i ended (code $rc)"; sleep 5
done
echo "DOWNLOAD_FAILED"; exit 1
