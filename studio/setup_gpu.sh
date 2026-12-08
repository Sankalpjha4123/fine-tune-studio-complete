#!/usr/bin/env bash
# One-time setup of Fine-Tune Studio on the AI MicroCloud GPU workstation.
#
#   bash setup_gpu.sh
#
# Unpack the zip on the workstation's PERMANENT volume (find it with: df -h). Everything this
# script creates (venv, model cache, temp files) goes next to the unpacked folder, so it survives
# restarts. In the POC, files on the temporary disk were lost when the workstation restarted.
# Safe to run again: it reuses the venv, PyTorch and GCC when they already work.
set -euo pipefail

STUDIO="$(cd "$(dirname "$0")" && pwd)"
WORK=${WORK:-$(cd "$STUDIO/../.." && pwd)}   # the folder the zip was unpacked in
VENV=${VENV:-$WORK/.venv}
# The POC workstation had an older driver (CUDA 12.2); the CUDA 12.6 build of PyTorch worked with it.
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}

step() { printf '\n==== %s\n' "$*"; }

step "1/6 Folders ($WORK)"
DISK=$(df -P "$WORK" | awk 'NR==2 {print $1}')
if [ "$DISK" = "overlay" ]; then
  echo "WARNING: $WORK is on the TEMPORARY disk (overlay) and is lost when the workstation restarts."
  echo "         Unpack the zip on the permanent volume instead (df -h shows it), then run this again."
  read -r -p "Continue anyway? [y/N] " ok; [ "$ok" = "y" ] || exit 1
else
  echo "Permanent volume: $DISK"
fi
mkdir -p "$WORK/tmp" "$WORK/hf-cache"
export TMPDIR="$WORK/tmp" HF_HOME="${HF_HOME:-$WORK/hf-cache}" PIP_CACHE_DIR="$WORK/tmp/pip-cache"
df -h "$WORK" | tail -n 1

step "2/6 GPU"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader
  nvidia-smi | grep -o "CUDA Version: [0-9.]*" || true
else
  echo "WARNING: nvidia-smi not found. This image may not see the GPU; training will fall back to the CPU."
fi

step "3/6 Python environment ($VENV)"
if [ -x "$VENV/bin/python" ]; then
  echo "Reusing the existing venv: $("$VENV/bin/python" --version)"
else
  python3 -m venv "$VENV"
  echo "Created: $("$VENV/bin/python" --version)"
fi
# shellcheck disable=SC1091
. "$VENV/bin/activate"
python -m pip install --quiet --upgrade pip

step "4/6 PyTorch with CUDA"
if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "PyTorch already works with the GPU: $(python -c 'import torch; print(torch.__version__, "CUDA", torch.version.cuda)')"
else
  echo "Installing PyTorch from $TORCH_INDEX (about 3 GB)"
  python -m pip install --quiet torch --index-url "$TORCH_INDEX"
fi

step "5/6 Studio libraries (requirements.txt)"
python -m pip install --quiet -r "$STUDIO/requirements.txt"

# One training part compiles a small kernel when training starts and needs a C compiler (POC problem).
if command -v gcc >/dev/null || command -v cc >/dev/null; then
  echo "C compiler: $(command -v gcc || command -v cc)"
elif [ -x "$WORK/cc/bin/gcc" ]; then
  echo "C compiler: $WORK/cc/bin/gcc (from the POC)"
elif command -v conda >/dev/null; then
  echo "Installing GCC with conda into $WORK/cc"
  conda create --quiet --yes -p "$WORK/cc" -c conda-forge gcc
else
  echo "WARNING: no C compiler and no conda. If training fails with a compiler error, install gcc."
fi

step "6/6 Check"
python - <<'EOF'
import importlib, torch
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| GPU visible:", torch.cuda.is_available())
for name in ("transformers", "datasets", "peft", "trl", "accelerate", "bitsandbytes", "fastapi", "pandas", "pypdf", "docx"):
    try:
        m = importlib.import_module(name)
        print(f"  {name:13} {getattr(m, '__version__', 'ok')}")
    except Exception as exc:
        print(f"  {name:13} FAILED: {type(exc).__name__}: {exc}")
if torch.cuda.is_available():
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    print("bf16 matmul on the GPU:", "OK" if torch.isfinite((x @ x).float().sum()) else "FAILED")
    try:  # a tiny 4-bit layer: proves QLoRA can load
        import bitsandbytes as bnb
        layer = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
        out = layer(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16))
        print("4-bit (NF4) layer on the GPU: OK", tuple(out.shape))
    except Exception as exc:
        print("4-bit (NF4) layer on the GPU: FAILED", type(exc).__name__, exc)
EOF

printf '\nSetup done. Start the Studio with:  bash %s/start_gpu.sh\n' "$STUDIO"
