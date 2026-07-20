# Setup & reproduction log — the env, the run recipes, and expected numbers

This records exactly how `.venv-lingbot` was built, the gotchas hit on this RTX 3090, every run recipe,
and the paper's expected numbers. Sibling of the openvla-oft `04_SETUP_AND_REPRO.md`.

## 1. Why a separate `.venv-lingbot`

LingBot-VA pins **torch 2.9.0 (cu126), diffusers 0.36.0, transformers 4.55.2** and uses upstream Wan2.2
classes (`AutoencoderKLWan`, `UMT5EncoderModel`, `WanTransformer3DModel`). Your openvla / openvla-oft
envs pin torch 2.2 + a transformers fork — incompatible. Keep this isolated.

Build (automated): `./setup_lingbot_env.sh` → `.venv-lingbot` (Python 3.10). It installs torch, the
diffusers/transformers stack, a `flash_attn` shim, and (optionally) the LIBERO eval client deps.

### 1a. Rebuilding in a fresh container (2026-07-20)

The venv does **not** survive an OS/Docker reinstall: `.venv-lingbot/bin/python` is a symlink to the
host's `/usr/bin/python3.10`, and Ubuntu 24.04 ships 3.12, so every entry point dies with
"No such file or directory". The checkpoints, the `attn_mode: "torch"` edits, and the absolute config
paths in `wan_va/configs/` all survive — only the venv needs rebuilding. Re-run `./setup_lingbot_env.sh`.

Four container-specific breakages, now all handled by the setup script:

| Symptom | Cause | Fix (in script) |
|---|---|---|
| `uv: command not found` | uv lived in the host home | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| `RuntimeError: CMake must be installed` — and **all 12 LIBERO deps missing** | a source-built dep needs cmake; they were installed as ONE batch, so one failure dropped the whole set | step 0 apt-installs `cmake`/`build-essential`; deps now install one-at-a-time |
| `AttributeError: 'NoneType' object has no attribute 'eglQueryString'` | `libEGL.so.1` absent — PyOpenGL can't init the EGL platform | step 0 apt-installs `libegl1 libgles2` |
| `ModuleNotFoundError: No module named 'libero'` despite a clean editable install | LIBERO's top-level `libero/` has no `__init__.py`, and its `setup.py` uses `find_packages()` (not `find_namespace_packages()`) → editable finder maps **zero** packages | write `libero_root.pth` pointing at the LIBERO root |
| `EOFError: EOF when reading a line` on `import libero.libero` | first-run interactive prompt to create `~/.libero/config.yaml`; hangs unattended runs | pipe `N` (accept default paths) during setup |
| `TypeError: mj_fullM(): incompatible function arguments` — **mid-episode**, after the model loads | `mujoco` was unpinned and now resolves to 3.10; mujoco 3.x changed `mj_fullM(m, dst, qM)` → `mj_fullM(m, d, dst)`, which robosuite 1.4.1 does not use | pin `mujoco==2.3.7` |

Note the last one is a *time-bomb* class of bug, not a container bug: the pin was always missing, and it
only broke now because a fresh resolve picked up a new major. Anything unpinned here can do this again.

Harmless noise you can ignore: `OpenGL.raw.EGL._errors.EGLError: <exception str() failed>` printed
under "Exception ignored in: `<function EGLGLContext.__del__>`" at interpreter shutdown. That is
robosuite's EGL context destructor running after teardown; rendering already succeeded.

The script now ends with a second sanity block that imports the LIBERO/EGL sim stack, so these fail at
setup time rather than minutes into an eval.

## 2. `attn_mode` (load-bearing)

The transformer reads `attn_mode` from `transformer/config.json`:
- **inference** → `"torch"` (SDPA) or `"flashattn"`. The server also passes `attn_mode="torch"`
  explicitly, but the shipped checkpoint's config says `"flex"`, so we **edited it to `"torch"`** to be
  safe.
- **training** → `"flex"` (FlexAttention applies the block mask). `"torch"`/`"flashattn"` do NOT build
  that mask, so you can't train with them.

## 3. flash-attn is stubbed (and why that's fine)

`model.py` does `from flash_attn import flash_attn_func` at import, but that function is only used when
`attn_mode="flashattn"`. Our inference is `attn_mode="torch"` and training is `attn_mode="flex"`
(torch-native `flex_attention`), so `flash_attn_func` is **never called**. The setup script installs a
tiny import-only stub. For the real kernel: `WANT_REAL_FLASH_ATTN=1 ./setup_lingbot_env.sh` (needs
nvcc; ~30–90 min build).

## 4. Two real gotchas hit on the 3090 (fixed in the study scripts)

1. **Offload is mandatory on 24 GB.** `shared_config.py` ships `enable_offload=False`, which puts the
   UMT5 text encoder (~11 GB) + Wan VAE (~2.8 GB) + DiT (~10 GB) all on GPU ⇒ **OOM** (it surfaces as a
   cryptic NCCL "failed to CUDA calloc" if a process group is up). The study scripts set
   `enable_offload=True` (text-enc + VAE on CPU); peak VRAM then ~13 GB (build) to ~18 GB (decode).
2. **bf16 on CPU is pathologically slow.** With offload, the UMT5 text encoder runs on CPU; in **bf16**
   a single prompt encode took *minutes* (CPU emulates bf16). The fix: cast the offloaded text encoder
   to **fp32** (`server.text_encoder.float()`) → ~13 s/prompt (×2 for CFG ≈ 26 s per reset). The study
   scripts do this automatically.
3. **Single-GPU: don't init `torch.distributed`.** The server's FSDP path calls `dist.barrier()`; with
   one GPU we skip `init_distributed` entirely, so `_configure_model` takes the plain `model.to(device)`
   branch. (The multi-GPU launch scripts use `torchrun` + FSDP as intended.)

## 5. Checkpoints

| Checkpoint | Size | Enables |
|---|---|---|
| `checkpoints/lingbot-va-posttrain-libero-long` | 24.4 GB | LIBERO i2av demo + LIBERO closed-loop eval (paper 98.5) |
| `checkpoints/lingbot-va-posttrain-robotwin` | 24.4 GB | RoboTwin i2av demo (README showcase) |
| `robbyant/lingbot-va-base` | 24.4 GB | the shared-backbone base, for post-training |

Each dir has `transformer/` (~10 GB, the ~5 B DiT), `text_encoder/` (~11 GB UMT5), `vae/` (~2.8 GB Wan
VAE), `tokenizer/`. Download: `hf download <repo> --local-dir checkpoints/<name>`, then set
`attn_mode="torch"` in `transformer/config.json`.

## 6. Run recipes

**Anatomy / mask (instant, no GPU):**
```bash
.venv-lingbot/bin/python study_scripts/02_va_anatomy.py --config libero_i2av
.venv-lingbot/bin/python study_scripts/03_attention_mask_viz.py
```

**i2av generation (imagine video + actions; uses the shipped example frames):**
```bash
.venv-lingbot/bin/python study_scripts/01_va_minimal_i2av.py \
  --config libero_i2av --checkpoint checkpoints/lingbot-va-posttrain-libero-long --num_chunks 4
# robotwin: --config robotwin_i2av --checkpoint checkpoints/lingbot-va-posttrain-robotwin
```
Or the repo's own launcher (torchrun, multi-GPU-style): `NGPU=1 CONFIG_NAME=robotwin_i2av bash
script/run_launch_va_server_sync.sh` (needs the config's `enable_offload` + fp32 text-encoder fixes to
fit 24 GB — the study scripts bake these in).

**LIBERO closed-loop eval** (reuses `~/Desktop/LIBERO`, EGL headless, single-process direct-call):
```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  .venv-lingbot/bin/python study_scripts/06_libero_eval.py \
    --checkpoint checkpoints/lingbot-va-posttrain-libero-long \
    --benchmark libero_10 --num_tasks 1 --trials_per_task 1
```
The repo's own path is server↔client over a websocket (`evaluation/libero/launch_server.sh` +
`launch_client.sh`); the single-process script avoids the torchrun/NCCL + websocket dance for study.

**RoboTwin eval** is heavy (SAPIEN + Vulkan + asset downloads, server↔client) and not reproduced here;
follow the README's RoboTwin section on a machine with the sim installed.

## 7. Expected numbers (paper)

| Benchmark | Metric | LingBot-VA |
|---|---|---|
| RoboTwin-2.0 (avg 50 tasks) | Easy / Hard SR | **92.9 / 91.6** (first >90) |
| LIBERO | Spatial / Object / Goal / Long / **Avg** | 98.5 / 99.6 / 97.2 / 98.5 / **98.5** |
| Real-world (6 tasks) | PS / SR | SOTA vs π₀.₅ with 50 trials/task |

## 8. Measured on this RTX 3090

See [06_HEAD_TO_HEAD.md](06_HEAD_TO_HEAD.md) — latency, VRAM, and a reduced LIBERO success number are
filled in there by `run_overnight_study.sh`. Note this is a **single 3090**; the paper's throughput and
full-suite eval use a multi-GPU inference node, so per-chunk latency here is far higher than deployment.
