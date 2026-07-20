# START HERE — Your LingBot-VA Study Package

Hi Albert. You've already studied **OpenVLA** (`~/Desktop/openvla`) and **OpenVLA-OFT**
(`~/Desktop/openvla-oft`). Those are *discriminative* VLAs: an image+instruction goes in, an action
comes out. **LingBot-VA is a different animal** — it is a **generative world model that acts**. From a
single frame and a language goal it **imagines the future video AND the actions that produce it**, in
one autoregressive-diffusion rollout.

This package sets the repo up end-to-end on your RTX 3090 and teaches the ideas that are *new* relative
to the VLAs you already know — nothing is re-explained that transfers directly.

> **The one-sentence thesis.** LingBot-VA welds a **video diffusion transformer** (Wan2.2) and an
> **action diffusion head** into a **single dual-stream Mixture-of-Transformers**, and runs it
> **autoregressively over time with a KV cache** — so "predict the next bit of video" and "predict the
> next chunk of actions" become the *same* causal generation problem. That shared world model is why it
> tops RoboTwin-2.0 (first method past 90%) and LIBERO (98.5 avg). Full story in
> [02_LINGBOT_VS_STANDARD_VLA.md](02_LINGBOT_VS_STANDARD_VLA.md).

---

## 📖 Reading order (this is your course)

1. **`00_START_HERE.md`** — you are here.
2. **[`01_STUDY_PLAN.md`](01_STUDY_PLAN.md)** — the phased plan (read → run → self-test). *Read second.*
3. **[`02_LINGBOT_VS_STANDARD_VLA.md`](02_LINGBOT_VS_STANDARD_VLA.md)** — the conceptual delta vs
   OpenVLA/π₀-style VLAs: world-modeling, AR-diffusion, the dual-stream MoT. **Your main text.**
4. **[`03_CODE_WALKTHROUGH.md`](03_CODE_WALKTHROUGH.md)** — trace ONE image-to-video-action chunk
   through `wan_va_server.py` and `model.py`, with exact shapes. Read with the debugger.
5. **[`04_SETUP_AND_REPRO.md`](04_SETUP_AND_REPRO.md)** — how `.venv-lingbot` was built and *why*, every
   run recipe (i2av, LIBERO eval, RoboTwin eval), and the paper's expected numbers.
6. **[`05_TRAINING_DEEP_DIVE.md`](05_TRAINING_DEEP_DIVE.md)** — the flow-matching objective, the
   FlexAttention mask that defines the model, and the LeRobot→latent data pipeline (reading, not
   running — training needs a multi-GPU node).
7. **[`06_HEAD_TO_HEAD.md`](06_HEAD_TO_HEAD.md)** — measured latency/VRAM/success on **this** machine
   (filled in by the overnight run).
8. **[`09_MODEL_STRUCTURE.md`](09_MODEL_STRUCTURE.md)** — component-by-component reference with shapes,
   for when you want the ground truth.

Open [`lingbot_dashboard.html`](lingbot_dashboard.html) in a browser for the visual one-pager.

---

## 🧠 The delta in one table (vs the VLAs you already know)

| Axis | OpenVLA / OpenVLA-OFT | **LingBot-VA** | Why it matters |
|---|---|---|---|
| What the model *is* | VLM → action head (discriminative) | **video + action diffusion world model** (generative) | learns physics/dynamics, not just a policy |
| Backbone | Llama-2-7B (language) | **Wan2.2 DiT** (video), ~5B, + UMT5 text encoder + Wan VAE | pretrained on video ⇒ strong visual dynamics prior |
| Output per query | 1 action / K-action chunk | **a chunk of future VIDEO *and* a chunk of ACTIONS** | co-prediction regularizes the policy |
| Action representation | discrete tokens (OpenVLA) / L1 or diffusion (OFT) | **flow-matching diffusion** on a 30-D action grid | continuous, multimodal, smooth |
| Time axis | single forward (OFT) | **autoregressive across chunks + KV cache** | streaming, long-horizon, bounded cost/step |
| Two modalities share… | n/a | **one transformer backbone** (dual-stream MoT) | one set of weights models pixels *and* controls |
| Coupling mechanism | n/a | a **FlexAttention block mask**: causal across chunks, bidirectional within a chunk | *the* core idea — see script 03 |

Everything you learned about **action chunking**, **q01/q99 normalization**, **center-cropped image
preprocessing**, and **LIBERO closed-loop eval** still applies. What's new is the generative,
world-modeling core.

---

## ✅ What was set up for you (on this RTX 3090, 24 GB)

| Thing | Status |
|---|---|
| Isolated `.venv-lingbot` (py3.10, torch 2.9 cu126, diffusers 0.36, transformers 4.55) | ✅ via `setup_lingbot_env.sh` |
| `lingbot-va-posttrain-libero-long` checkpoint (24.4 GB) in `checkpoints/` | ✅ |
| `flash_attn` import satisfied (stub — never called under `attn_mode=torch`; see §04) | ✅ |
| Study docs + runnable scripts + one-click `.vscode/launch.json` | ✅ this folder, `study_scripts/` |
| **i2av verified** — LIBERO (~5.5 s/chunk, 13.4 GB) **and** RoboTwin (~7.5 s/chunk, 20.9 GB) | ✅ `study_outputs/va_i2av_*.mp4` |
| **Closed-loop LIBERO-Long eval** (single-process, reuses `~/Desktop/LIBERO`, EGL) | ✅ **6/6 = 100%** (3 tasks × 2 trials) → [06](06_HEAD_TO_HEAD.md) |

*(⏳ items are produced/updated by `run_overnight_study.sh`; measured numbers land in
[06_HEAD_TO_HEAD.md](06_HEAD_TO_HEAD.md).)*

---

## ▶️ How to run things

**One-click:** Run and Debug panel (Ctrl/Cmd+Shift+D) → pick a config. They use `.venv-lingbot/bin/python`
and set the right env vars. `justMyCode:false` lets you step into `wan_va`.

Configs: `01 · VA minimal i2av` · `02 · VA anatomy` · `03 · attention-mask viz` ·
`04 · latency benchmark` · `05 · AR world-model rollout` · `06 · i2av server (libero)` ·
`07 · LIBERO eval client`.

**Shell:**
```bash
cd /home/albert/Desktop/lingbot-va
.venv-lingbot/bin/python study_scripts/02_va_anatomy.py --config libero_i2av   # fast, no GPU
.venv-lingbot/bin/python study_scripts/01_va_minimal_i2av.py \
    --config libero_i2av --checkpoint checkpoints/lingbot-va-posttrain-libero-long --num_chunks 4
```

---

## 🗂️ Where everything lives

```
lingbot-va/
├── docs/                              ← this study package (00..09 + dashboard)
├── study_scripts/
│   ├── 01_va_minimal_i2av.py          (image → imagined video + action chunks; timing+VRAM+MP4)
│   ├── 02_va_anatomy.py               (dual-stream MoT layout + params, on meta device; no GPU)
│   ├── 03_attention_mask_viz.py       (reconstructs THE mask: causal world-model + within-chunk diffuse)
│   ├── 04_latency_benchmark.py        (ms/chunk, effective Hz, async video-truncation knob)
│   └── 05_kv_cache_ar_rollout.py      (longer rollout: imagined filmstrip + streaming latency)
├── setup_lingbot_env.sh               ← builds .venv-lingbot
├── run_overnight_study.sh             ← unattended: i2av demos + LIBERO eval + benchmarks → results.md
├── study_outputs/                     ← generated figures / MP4s / JSON (+ overnight/results.md)
├── checkpoints/                       ← downloaded model(s)
├── .vscode/launch.json                ← one-click run configs
│
├── wan_va/                            ← THE REPO. Read these:
│   ├── wan_va_server.py               (inference engine: _encode_obs, _infer, _compute_kv_cache, generate)
│   ├── modules/model.py               (WanTransformer3DModel: the dual-stream MoT + FlexAttention mask)
│   ├── train.py                       (FSDP training loop)
│   ├── configs/                       (per-env: robotwin / libero / franka / demo, + *_i2va, *_train)
│   └── utils/scheduler.py             (FlowMatchScheduler — the diffusion/flow schedule)
└── evaluation/{libero,robotwin}/      ← closed-loop eval clients (sim side)
```

Sibling studies on this machine: `~/Desktop/openvla` and `~/Desktop/openvla-oft` (your prior work),
`~/Desktop/LIBERO` (the simulator, reused here for eval).

---

## ⚠️ Three things to know before you touch anything
1. **`attn_mode` is load-bearing.** The model reads `attn_mode` from `transformer/config.json`. Use
   `"torch"` (or `"flashattn"`) for **inference**, `"flex"` for **training**. The server passes
   `attn_mode="torch"` explicitly, so i2av/eval already do the right thing; if you hand-run training,
   set `"flex"`. (Details: [04](04_SETUP_AND_REPRO.md) §attn_mode.)
2. **Offloading is why it fits 24 GB.** `enable_offload=True` keeps the UMT5 text encoder (~11 GB) and
   Wan VAE on CPU, streaming them in as needed; only the ~5 B DiT lives on the GPU.
3. **This is a Wan2.2 fork.** The transformer, VAE, tokenizer, and text encoder are Wan2.2 components.
   If a class looks unfamiliar (`AutoencoderKLWan`, `UMT5EncoderModel`), it's upstream Wan, not new.

Start with [`01_STUDY_PLAN.md`](01_STUDY_PLAN.md), keep
[`02_LINGBOT_VS_STANDARD_VLA.md`](02_LINGBOT_VS_STANDARD_VLA.md) open, and run config **02** (instant,
no GPU) to print the architecture, then **01** to watch the model dream a rollout.
