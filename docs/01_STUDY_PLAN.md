# LingBot-VA Study Plan — a world-model VLA, on top of what you know

> Prerequisite: you've done the `~/Desktop/openvla` and `~/Desktop/openvla-oft` studies (VLM backbone,
> action chunking, q01/q99 normalization, LIBERO closed-loop eval, LoRA on the 3090). This plan does
> **not** re-teach those. It teaches what is genuinely new: LingBot-VA is a **generative video+action
> world model**, not a discriminative policy.
>
> Everything runs in the isolated `.venv-lingbot` (built by `setup_lingbot_env.sh`); one-click configs
> live in `.vscode/launch.json`.

## The delta in one line
`LingBot-VA = Wan2.2 video-diffusion DiT + action-diffusion head, fused into ONE dual-stream
Mixture-of-Transformers, run autoregressively over time with a KV cache.` It predicts the **future
video and the future actions together**, which is why it generalizes and does long horizons well. See
[02_LINGBOT_VS_STANDARD_VLA.md](02_LINGBOT_VS_STANDARD_VLA.md).

## What transfers vs what's new

| You already know | In LingBot-VA it's… | Net new to learn |
|---|---|---|
| A VLM (DINO/SigLIP + Llama) as the backbone | **a Wan2.2 video DiT** as the backbone | video-diffusion transformers, VAE latents, flow matching |
| Action = discrete tokens / L1 / small diffusion head | **flow-matching diffusion over a 30-D action "video"** | actions as a denoised latent stream, co-generated with pixels |
| One forward → one action / one chunk | **two diffusion loops → a chunk of future VIDEO + ACTIONS** | the model is a *simulator* you read actions off of |
| Closed-loop = re-query every step/chunk | **autoregressive rollout with a KV cache across chunks** | streaming inference, bounded per-step cost, causal masking |
| Single model does vision→action | **one backbone does BOTH pixels and controls** (dual-stream MoT) | modality-shared transformer, modality-specific I/O seams |
| Per-dataset action normalization | **same idea** (q01/q99), plus per-env used-channel masks | 30-D bimanual action layout, channel subsetting |

**Bridge from your background:** you've seen DETR-style parallel decode (OFT) and diffusion policies.
LingBot-VA is the *world-model* generalization: instead of regressing actions from a frozen encoding,
it **denoises a short film of the future and the joint action trajectory at once**, conditioned on the
denoised history in its KV cache. The FlexAttention mask is where "causal in time, bidirectional in
diffusion" is encoded — that mask *is* the model.

---

## Phased plan (read → run → verify-you-understand)

### Phase 0 — Environment ✅ (automated)
- `setup_lingbot_env.sh` built `.venv-lingbot` (torch 2.9 cu126, diffusers 0.36, transformers 4.55).
- **Checkpoint:** `checkpoints/lingbot-va-posttrain-libero-long` (24.4 GB: transformer + Wan VAE + UMT5
  text encoder + tokenizer). Set `transformer/config.json`'s `attn_mode` to `"torch"` for inference.
- **Self-check:** why can't this reuse the openvla-oft env? (torch 2.2 vs 2.9; diffusers/transformers
  pins; the Wan classes.) Why is `enable_offload=True` needed on a 3090? (text encoder ~11 GB + VAE
  ~2.8 GB + DiT ~10 GB > 24 GB if all resident.)

### Phase 1 — See it dream (½ hr)
- Read: [02_LINGBOT_VS_STANDARD_VLA.md](02_LINGBOT_VS_STANDARD_VLA.md) §0–§2.
- Run config **"02 · VA anatomy"** (instant, no GPU): prints the 5.09 B dual-stream layout and the
  interleaved-sequence math for your env.
- Run config **"01 · VA minimal i2av"**: from `example/libero/*.png` + a prompt it rolls out a few
  chunks and writes `study_outputs/va_i2av_libero_i2av.mp4` (imagined video) + the action trajectory.
- **Checkpoint:** how many diffusion forward passes make ONE chunk? (video `num_inference_steps` +
  action `action_num_inference_steps`.) What are the two outputs of a chunk, and what shape is each?

### Phase 2 — The mask that defines the model (1–2 hr, the crux)
- Run config **"03 · attention-mask viz"** → `study_outputs/attention_mask.png`. Then read
  `FlexAttnFunc._get_mask_mod` in [model.py](../wan_va/modules/model.py) with the figure next to you.
- **Checkpoint:** state, in words, the three regimes (clean→clean causal, noise→clean history,
  noise→noise within-chunk) and what each one buys. Where does the sliding `attn_window` come in, and
  why does a *finite* window make streaming inference O(1) per chunk?

### Phase 3 — One chunk, end to end, in the code (½ day)
- Read: [03_CODE_WALKTHROUGH.md](03_CODE_WALKTHROUGH.md) with the debugger on
  `VA_Server._infer` (breakpoint at the video loop and the action loop) and `WanTransformer3DModel.forward`.
- **Checkpoint:** trace the shapes: video latents `(1,48,F,h,w)` and actions `(1,30,F,16,1)` through
  patch-embed → 30 blocks → `proj_out`/`action_proj_out`. What does `update_cache ∈ {0,1,2}` do, and
  which value commits a chunk's K/V as "clean history"?

### Phase 4 — Autoregression & the KV cache (½ day)
- Run config **"05 · AR world-model rollout"** (8 chunks) → filmstrip + per-chunk latency plot. Read
  `create_empty_cache` / `WanAttention.update_cache` / `allocate_slots` in model.py.
- **Checkpoint:** how big is the KV pool per layer, and how are old tokens evicted when the window
  fills? Why does per-chunk latency stay ~flat as the horizon grows?

### Phase 5 — Closed-loop eval (1 day, optional heavy)
- Read: [04_SETUP_AND_REPRO.md](04_SETUP_AND_REPRO.md) §Eval and `evaluation/libero/client.py`.
- Run the LIBERO server↔client (reuses `~/Desktop/LIBERO`, EGL headless): the model **server** streams
  action chunks; the sim **client** executes them and feeds observed keyframes back via
  `compute_kv_cache`. Compare success to the paper's **98.5** on LIBERO-Long.
- **Checkpoint:** how does the client's `compute_kv_cache` call close the loop (real observations
  replace imagined ones in the cache)? Why must the server and client run on the same machine?

### Phase 6 — Training recipe (reading, ½ day)
- Read: [05_TRAINING_DEEP_DIVE.md](05_TRAINING_DEEP_DIVE.md), `wan_va/train.py`,
  `WanTransformer3DModel.forward_train`, and the data pipeline in the README (LeRobot → `action_config`
  → VAE latents). Training uses FSDP across 8 GPUs + `attn_mode="flex"`; understand the objective and
  the data format rather than reproducing it on one 3090.
- **Checkpoint:** what is the flow-matching target (`noise - sample`), and how are the video stream and
  action stream weighted/scheduled differently (two SNR shifts, two step counts)?

---

## Self-test (spans the whole delta)
1. LingBot-VA predicts two things per chunk — what are they, and why co-predict them?
2. What are the three attention regimes, and which one is the "world model" and which is "diffusion"?
3. For one chunk: how many transformer forward passes for video vs action? (hint: the two `*_num_inference_steps`.)
4. Where does autoregression live — inside a chunk, or across chunks? What carries the context?
5. Dual-stream MoT "shared backbone": what is shared, what is duplicated per modality, and how many params each?
6. Why `enable_offload`, and what exactly moves to CPU?
7. If deploying a real bimanual robot, which knobs (chunk size, denoise steps, `video_exec_step`,
   guidance) would you touch to hit a control-rate target, and what do you trade away?

(Answers are distributed across [02](02_LINGBOT_VS_STANDARD_VLA.md), [03](03_CODE_WALKTHROUGH.md),
[09](09_MODEL_STRUCTURE.md), and the code.)
