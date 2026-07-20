# Head to head — LingBot-VA measured on THIS RTX 3090

What the model actually does on your machine, with numbers you produced (not the paper's cluster).
The `run_overnight_study.sh` job refreshes the tables below and writes the raw logs to
`study_outputs/overnight/results.md`.

> **Setup that made it fit + fast (see [04](04_SETUP_AND_REPRO.md) §4):** `attn_mode="torch"`,
> `enable_offload=True` but with the **text encoder in fp32 on CPU** and the **VAE moved back to GPU**.
> Without the VAE-on-GPU move, chunk-0 ran the Wan VAE in **bf16 on CPU** and took ~**4 minutes**;
> with it, ~**5.5 seconds**. bf16-on-CPU was the whole story.

## ✅ Verified: image-to-video-action (`01_va_minimal_i2av.py`, LIBERO checkpoint)

| Metric | Value |
|---|---|
| Model load (VAE+UMT5+DiT) | ~6.5 s |
| Reset + prompt encode (fp32 CPU UMT5, ×2 for CFG) | ~26 s (one-time per episode) |
| **Latency per chunk** (video 20 + action 50 flow steps) | **~5.5 s/chunk** (5.66 / 5.33 / 5.39 …) |
| **Peak VRAM** | **13.4 GB** (of 24) |
| Output per chunk | 4 latent frames + `(7, 4, 4)` actions (7 used DoF × 4 frames × 4 substeps) |
| Decoded video | 8 latent frames → **29 RGB frames** (128×256 = 2 cameras) via Wan VAE |

**What you see** (`study_outputs/va_i2av_libero_i2av.png/.mp4`): from one input frame + the prompt
*"put both the alphabet soup and the tomato sauce in the basket"*, the model **imagines** the arm
reaching into the scene and predicts a coherent 7-DoF trajectory — the **gripper channel snaps closed
around t≈4** and the EEF traces a reach-and-return. It is literally dreaming the rollout and reading the
actions off its own dream. Frames get progressively more "imagined" (blurrier) the further ahead it
predicts open-loop, which is exactly why closed-loop eval re-grounds every chunk (§ below).

## ✅ Verified: RoboTwin i2av (README showcase, `--config robotwin_i2av`)

| Metric | Value |
|---|---|
| Latency per chunk (video 25 + action 50) | **~7.5 s/chunk** |
| Peak VRAM | **20.9 GB** (256×320, 3 cams, "T-shape" dual VAE) |
| Output | 6 chunks → 45 RGB frames; **16** bimanual action channels |

Prompt *"Grab the medium-sized white mug, rotate it, place it on the table, and hook it onto the smooth
dark gray rack."* → the model imagines the **bimanual (ALOHA-style) arms reaching for the mug**, with
clear gripper open/close cycles on the two gripper channels. → `study_outputs/va_i2av_robotwin_i2av.*`.
This reproduces the repo's headline i2av config end-to-end on a single 3090.

## Architecture (from `02_va_anatomy.py`)

| | |
|---|---|
| Total params | **5.089 B** |
| Shared backbone (30 blocks) | 4.910 B |
| Per-stream seams (embedders, 2 conditioners, heads) | ~0.18 B |
| inner dim / heads / ffn | 3072 / 24×128 / 14336 |
| video tokens / action tokens per chunk (LIBERO) | 128 / 16 |

## ✅ Latency knobs (`04_latency_benchmark.py`, measured)

| Setting (video/action denoise) | ms/chunk | effective |
|---|---|---|
| **baseline** (20 / 50) | 5421 | ~3.0 actions/s, 13.49 GB |
| video_steps=10 | 4411 | video-denoise cost scales ~linearly |
| video_steps=20 | 5462 | |
| video_steps=30 | 6452 | |
| **video_exec_step=5** (async: stop video early) | **3797** | **~30% faster than baseline** |
| video_exec_step=10 | 4296 | |

The **asynchronous-execution** knob (`video_exec_step`) is the win: the action stream only needs a few
clean video tokens in the KV cache to condition on, so truncating the video denoise loop early cuts
~1.5 s/chunk for little quality loss. Figure: `study_outputs/latency_benchmark_libero_i2av.png`.

## ✅ AR streaming (`05_kv_cache_ar_rollout.py`, measured)

An 8-chunk rollout: per-chunk latency stays ~flat (~5.5 s, std ≈ 0.1 s) because the KV-cache window is
bounded (~2160 tokens/layer at `attn_window=30`) ⇒ **streaming, O(1) per chunk** even as the horizon
grows. The filmstrip (`study_outputs/ar_rollout_libero_i2av.png`) shows the imagined arm lowering toward
the objects across the whole rollout, with the action trajectory continuous across chunk boundaries.

## ✅ Closed-loop LIBERO-Long eval (`06_libero_eval.py`, measured)

**6/6 = 100% success** on a reduced sample (LIBERO-Long, 3 tasks × 2 trials, **reduced** denoise steps
10/20, EGL headless, single 3090):

| Task | Trials | Sim steps (≈) |
|---|---|---|
| put alphabet soup + tomato sauce in basket | ✅ ✅ | ~275 |
| put cream cheese box + butter in basket | ✅ ✅ | ~265 |
| turn on the stove and put the moka pot on it | ✅ ✅ | ~250 |

Each episode ran the full loop: predict a chunk → execute every low-level action in the sim → feed the
**observed** keyframes back via `compute_kv_cache` (this overwrites the imagined history with reality,
grounding the world model) → repeat until `done`. ~50 s/episode. Videos:
`study_outputs/libero_eval/libero_10_task*_success.mp4`.

This is a **genuine closed-loop reproduction** of the paper's headline LIBERO-Long benchmark
(paper: **98.5%**) — 6/6 on a small sample is consistent with it and even survives the reduced
denoise-step budget. It is a small sample (a single 3090 can't afford the full 50-trials × 10-tasks × 3
seeds cheaply), so read it as "the mechanism works and solves real tasks," not a full statistical run.

## Paper numbers for reference

| Benchmark | LingBot-VA (paper) |
|---|---|
| RoboTwin-2.0 Easy / Hard SR | 92.9 / 91.6 (first > 90) |
| LIBERO Spatial/Object/Goal/Long/Avg | 98.5 / 99.6 / 97.2 / 98.5 / **98.5** |

## Honest takeaways for a single-3090 study
- **i2av and the analyses run great** (~5.5 s/chunk, 13 GB) — this is the best way to *see* the model.
- **Full benchmark reproduction is a cluster job.** The paper's throughput and 50-trial suites assume a
  multi-GPU inference node; here we reproduce the *mechanism* and a small eval sample, and read the
  headline numbers from the paper.
- The biggest practical lesson isn't in the paper: **never run these Wan bf16 modules on CPU** — offload
  the big text encoder (fp32) but keep the small VAE on GPU.
