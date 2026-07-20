#!/usr/bin/env bash
# ---------------------------------------------------------------------------------------------------
# setup_lingbot_env.sh — build an isolated venv for STUDYING and running LingBot-VA inference.
#
# Mirrors the openvla-oft study's setup_oft_env.sh. Produces .venv-lingbot (Python 3.10) with:
#   - torch 2.9.0 (cu126)  + the diffusers/transformers stack the model needs
#   - a self-healing flash-attn step (see note below)
#   - (optional) the LIBERO closed-loop eval client deps, reusing ~/Desktop/LIBERO
#
# WHY a separate venv: the vanilla openvla / oft envs pin torch 2.2 + a transformers FORK; LingBot-VA
# needs torch 2.9 + diffusers 0.36 + transformers 4.55. Keep them apart.
#
# NOTE on flash-attn: model.py does `from flash_attn import flash_attn_func` at import time, but the
# inference server loads the transformer with attn_mode="torch" (SDPA) and training uses attn_mode=
# "flex" (torch-native flex_attention). NEITHER path actually CALLS flash_attn_func. So for a study /
# inference setup we only need `import flash_attn` to SUCCEED. We try the real wheel first; if it would
# have to build from source (slow, and finicky on torch 2.9), we drop in a tiny stub that satisfies the
# import. Flip WANT_REAL_FLASH_ATTN=1 to force the real source build (needs nvcc; ~30-90 min).
# ---------------------------------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"
export UV_HTTP_TIMEOUT=600

VENV=.venv-lingbot
PY=3.10
WANT_REAL_FLASH_ATTN="${WANT_REAL_FLASH_ATTN:-0}"

echo "=== [0/5] system build/runtime deps ==="
# On a fresh container these are often absent and each causes a confusing downstream failure:
#   cmake/build-essential — some LIBERO deps have no wheel and build from source
#   libegl1/libgles2      — PyOpenGL's EGL platform (MUJOCO_GL=egl) needs libEGL.so.1, else you get
#                           "AttributeError: 'NoneType' object has no attribute 'eglQueryString'"
NEED_SYS=""
command -v cmake >/dev/null || NEED_SYS="$NEED_SYS cmake build-essential"
ldconfig -p 2>/dev/null | grep -q "libEGL.so.1" || NEED_SYS="$NEED_SYS libegl1 libgles2"
if [ -n "$NEED_SYS" ]; then
  if sudo -n true 2>/dev/null; then
    echo "  installing:$NEED_SYS"
    sudo apt-get update -qq && sudo apt-get install -y -qq $NEED_SYS
  else
    echo "  !! missing system packages:$NEED_SYS"
    echo "  !! install them manually (needs root), else LIBERO deps / EGL rendering will fail."
  fi
else
  echo "  ok (cmake + libEGL present)"
fi

echo "=== [1/5] create venv ($PY) ==="
uv venv --python $PY $VENV

echo "=== [2/5] torch 2.9.0 (cu126) ==="
uv pip install --python $VENV/bin/python \
  torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu126

echo "=== [3/5] model + inference deps (README list + requirements.txt) ==="
uv pip install --python $VENV/bin/python \
  diffusers==0.36.0 transformers==4.55.2 accelerate \
  einops easydict numpy==1.26.4 tqdm "imageio[ffmpeg]" imageio-ffmpeg \
  websockets msgpack opencv-python matplotlib ftfy safetensors Pillow

echo "=== [4/5] flash-attn (self-healing: real wheel if available, else import stub) ==="
if [ "$WANT_REAL_FLASH_ATTN" = "1" ]; then
  echo "  building real flash-attn from source (MAX_JOBS=8)…"
  MAX_JOBS=8 uv pip install --python $VENV/bin/python flash-attn --no-build-isolation || true
fi
if ! $VENV/bin/python -c "import flash_attn" 2>/dev/null; then
  echo "  flash_attn not importable — trying a prebuilt wheel (no source build)…"
  MAX_JOBS=8 uv pip install --python $VENV/bin/python --only-binary=:all: flash-attn 2>/dev/null || true
fi
if ! $VENV/bin/python -c "import flash_attn" 2>/dev/null; then
  echo "  installing a minimal flash_attn STUB (import-only; never called under attn_mode=torch/flex)"
  SP=$($VENV/bin/python -c "import site; print(site.getsitepackages()[0])")
  cat > "$SP/flash_attn.py" <<'PY'
"""Minimal stub so `from flash_attn import flash_attn_func` succeeds in the LingBot-VA study env.
LingBot-VA inference uses attn_mode='torch' (SDPA); training uses attn_mode='flex' (torch flex_attention).
Neither calls flash_attn_func, so this stub only needs to exist for the module-load-time import."""
def flash_attn_func(*args, **kwargs):  # pragma: no cover
    raise NotImplementedError(
        "flash_attn is stubbed in this study env. Use attn_mode='torch' (default in the server) "
        "or install real flash-attn: WANT_REAL_FLASH_ATTN=1 ./setup_lingbot_env.sh")
PY
fi
echo "  flash_attn import check:"; $VENV/bin/python -c "import flash_attn; print('   ok:', flash_attn.__file__)"

echo "=== [5/5] (optional) LIBERO closed-loop eval client deps ==="
# The eval client (evaluation/libero/client.py) needs the LIBERO sim + lerobot's write_json. It talks
# to the model server over a websocket, so it can share this venv. lerobot is installed --no-deps to
# avoid it dragging in a conflicting torch (README does the same).
LIBERO_DIR="${LIBERO_DIR:-/home/albert/Desktop/LIBERO}"
if [ -d "$LIBERO_DIR" ]; then
  uv pip install --python $VENV/bin/python "lerobot==0.3.3" scipy --no-deps || true
  uv pip install --python $VENV/bin/python -e "$LIBERO_DIR" --no-deps || true
  # LIBERO runtime deps (robosuite/mujoco/bddl etc.) — mirror what $LIBERO_DIR needs.
  # Installed ONE AT A TIME on purpose: as a single batch, one package that fails to build takes
  # the whole set down with it (a missing cmake used to silently cost us all 12).
  # `future` is an undeclared bddl dependency.
  # mujoco is PINNED: robosuite 1.4.1 calls the old mj_fullM(m, dst, qM) signature. mujoco 3.x changed
  # it to mj_fullM(m, d, dst), so an unpinned install (now resolving to 3.10) dies mid-episode with
  # "TypeError: mj_fullM(): incompatible function arguments".
  for p in "robosuite==1.4.1" "bddl==1.0.1" "mujoco==2.3.7" "gym==0.25.2" "hydra-core" "termcolor" \
           "cloudpickle" "thop" "robomimic" "draccus" "jsonlines" "deepdiff" "future"; do
    printf "  %-20s " "$p"
    uv pip install --python $VENV/bin/python "$p" >/dev/null 2>&1 && echo "ok" || echo "FAILED"
  done

  # LIBERO's top-level `libero/` has no __init__.py (implicit namespace package), but its setup.py
  # uses find_packages() rather than find_namespace_packages() — so the editable install registers
  # ZERO packages and `import libero` fails. Put the repo root on sys.path so it resolves.
  SP=$($VENV/bin/python -c "import site; print(site.getsitepackages()[0])")
  echo "$LIBERO_DIR" > "$SP/libero_root.pth"

  # `import libero.libero` prompts interactively on first run to create ~/.libero/config.yaml, which
  # hangs any unattended/headless run (EOFError). Answer "N" (accept default paths) up front.
  if [ ! -f "$HOME/.libero/config.yaml" ]; then
    echo "  bootstrapping ~/.libero/config.yaml (default paths)"
    echo "N" | $VENV/bin/python -c "import libero.libero" >/dev/null 2>&1 || true
  fi
fi

echo ""
echo "=== sanity import ==="
$VENV/bin/python - <<'PY'
import torch, diffusers, transformers, einops, imageio
print("torch       ", torch.__version__, "| cuda?", torch.cuda.is_available())
print("diffusers   ", diffusers.__version__)
print("transformers", transformers.__version__)
try:
    from diffusers import AutoencoderKLWan
    print("AutoencoderKLWan importable: yes")
except Exception as e:
    print("AutoencoderKLWan import FAILED:", e)
PY

# The LIBERO sim stack fails in more ways than the model stack (EGL, namespace package, first-run
# prompt), and each failure only shows up minutes into an eval. Check it here instead.
echo ""
echo "=== sanity import (LIBERO eval stack) ==="
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 $VENV/bin/python - <<'PY' 2>&1 | grep -vE "robosuite WARNING|^\[info\]"
try:
    import robosuite
    from libero.libero import benchmark
    b = benchmark.get_benchmark_dict()["libero_10"]()
    print("robosuite   ", robosuite.__version__)
    print("libero_10   ", b.n_tasks, "tasks | EGL + sim stack OK")
except Exception as e:
    print("LIBERO eval stack FAILED:", type(e).__name__, e)
    print("  (model-only inference still works; this only blocks closed-loop eval)")
PY
echo "=== DONE — env at $VENV ==="
