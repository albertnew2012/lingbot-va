# LingBot-VA vs a standard VLA — the architecture, component by component

This is your main text. It assumes OpenVLA/OFT/π₀-style VLAs as the baseline and explains what
LingBot-VA does differently, with exact shapes from the LIBERO checkpoint. Keep
[09_MODEL_STRUCTURE.md](09_MODEL_STRUCTURE.md) open for the ground-truth module tree.

Constants for the running example (LIBERO checkpoint, `va_libero_cfg`):
`inner_dim=3072` (24 heads × 128) · `num_layers=30` · `ffn_dim=14336` · latent `in/out=48` ch ·
`patch=(1,2,2)` · `action_dim=30` (7 used) · `text_dim=4096` · image `128×128` · `frame_chunk_size=4`
· `action_per_frame=4` · total **5.09 B params**.

---

## §0 — Discriminative policy vs generative world model

A standard VLA is a **function** `π(action | image, instruction)`: encode the present, emit an action.
It never represents *what happens next in pixels*.

LingBot-VA is a **conditional generative model of the near future**:

```
                given: 1 observed frame(s) + language goal + denoised history (KV cache)
LingBot-VA:     produce a short clip of FUTURE VIDEO (latents)  AND  the ACTION trajectory,
                by running two coupled diffusion (flow-matching) processes through ONE transformer.
```

Because it must *predict the pixels that its own actions cause*, the action head is regularized by a
learned model of dynamics. That is the paper's core bet — and empirically it pays: RoboTwin-2.0 first
past 90%, LIBERO 98.5 avg. The cost is generative-model inference (two denoising loops per step),
which the design then optimizes away with chunking, a KV cache, offloading, and async execution.

---

## §1 — The backbone is a video diffusion transformer (Wan2.2), not an LLM

Instead of Llama over text tokens, the trunk is **`WanTransformer3DModel`**, a Wan2.2 DiT operating on
**video VAE latents**:

- **Video VAE** (`AutoencoderKLWan`, ~2.8 GB): compresses RGB video to a latent grid. Spatial /16;
  the code computes `latent_h = H//16`, `latent_w = (W//16)*num_cameras` (cameras are tiled
  horizontally in latent space; RoboTwin uses a special "T-shape" tiling). Latent channels **48**.
- **Text encoder** (`UMT5EncoderModel`, ~11 GB): encodes the instruction to `(≤512, 4096)`, consumed
  by **cross-attention** in every block (exactly like a text-to-video model conditions on a prompt).
- **DiT blocks** (30×, shared — see §2): each is `self-attn → cross-attn(text) → FFN`, with
  **AdaLN-Zero** modulation from the diffusion timestep (`scale_shift_table`, 6 chunks: shift/scale/gate
  for attn and FFN). **3D RoPE** over (frame, height, width) positions gives spatio-temporal structure.
- **Flow-matching** (`FlowMatchScheduler`): rectified-flow objective, target = `noise - sample`, Euler
  step `x ← x + v·(σ_next − σ)`. An **SNR "shift"** warps the noise schedule (video shift 5.0 vs action
  shift small) — the two streams are scheduled differently on purpose.

If you've only seen VLAs, the mental upgrade is: *the backbone was pretrained to imagine video*, so it
carries a strong physical-dynamics prior that a language LLM does not.

---

## §2 — Dual-stream Mixture-of-Transformers (the "shared backbone" release)

LingBot-VA runs **two token streams** through the model: the **video-latent stream** and the
**action stream**. What makes it a *Mixture-of-Transformers* is that the streams are treated as
distinct modalities with their own entry/exit weights, but (in this released "shared backbone" version)
they **share the same 30 transformer blocks**. From `study_scripts/02_va_anatomy.py`:

| role | VIDEO stream | ACTION stream |
|---|---|---|
| input embedder | `patch_embedding_mlp` (Linear, 0.59 M) | `action_embedder` (Linear, 0.10 M) |
| time+text conditioner | `condition_embedder` (88.9 M) | `condition_embedder_action` (88.9 M, a `deepcopy`) |
| output head | `proj_out` (0.59 M) | `action_proj_out` (0.09 M) |
| **the 30 blocks** | **shared — 4.91 B** | **shared — 4.91 B** |

So ~4.9 B of the 5.09 B is one backbone that processes *both* pixels and controls; only the thin I/O
"seams" and the timestep/text conditioners are modality-specific. (The paper's forthcoming *separated*
version duplicates the blocks too → a full MoT. The README's news line "stay tuned for our separated
version" refers to exactly this.)

**How the streams are laid out.** At training time the four sub-sequences are concatenated in one
sequence (`forward_train`):

```
[ latent_noisy | latent_clean | action_noisy | action_clean ]
   ^video being denoised   ^clean video context   ^actions being denoised   ^clean action context
```

Each token carries `(frame_id, noise_id, seq_id)` bookkeeping. The interleaving trick: a latent frame
`f` gets `frame_id = (f//chunk)*2`, an action frame `f` gets `(f//chunk)*2 + 1` — so **action(f) sits
one step after latent(f)** in "time", giving the causal order `latent₀ → action₀ → latent₁ → action₁ …`.

At **inference** the server does not build one big sequence; it runs the video stream and the action
stream as **two separate forward passes** (`action_mode=False` then `True`), coupled through a shared
KV cache. Same weights, same mask semantics, streamed.

---

## §3 — The FlexAttention mask *is* the model (the one thing to really get)

All the structure above is enforced by a single block-sparse attention mask
(`FlexAttnFunc._get_mask_mod`). A query token may attend to a key token iff **one** of three regimes
holds, AND they're in the same sample, AND within the sliding window:

```
clean → clean   AND  frame_k ≤ frame_q       # a CAUSAL world model over clean history
noise → clean   AND  frame_k <  frame_q       # denoise while reading STRICTLY-earlier clean context
noise → noise   AND  frame_k == frame_q       # denoise BIDIRECTIONALLY, but only within your own frame
                AND  |frame_q − frame_k| ≤ W  # finite attention window (cfg.attn_window)
```

Read that as: **causal in time, bidirectional in diffusion.**
- The *clean* tokens form a lower-triangular (causal) graph — that's the autoregressive world model /
  the KV-cache history.
- The *noisy* tokens (the thing you're currently generating) may look **back** at clean history but may
  only **mix among themselves within the current frame** — that's a normal bidirectional diffusion
  denoiser, scoped to one chunk so it can't cheat by attending to future clean frames.

Run `study_scripts/03_attention_mask_viz.py` to see this as a colored matrix. Everything else in the
paper (streaming, long horizon, co-prediction) is a consequence of this mask.

---

## §4 — Autoregression + KV cache = streaming, bounded-cost inference

Across chunks, LingBot-VA is autoregressive: chunk *t+1* is generated conditioned on the **clean K/V of
chunks ≤ t**, held in a per-layer cache pool (`WanAttention.init_kv_cache` / `update_cache` /
`allocate_slots`). Mechanics:

- `create_empty_cache` sizes a pool of `(attn_window/2)·latent_tok + (attn_window/2)·action_tok` slots
  per self-attention layer.
- During a chunk's denoise loop, transformer calls pass `update_cache`:
  - `0` → this is a *scratch* prediction; the K/V are used for this step then **restored/freed**.
  - `1` → **last denoise step**: keep this chunk's K/V, marked `is_pred` (its final, near-clean state
    becomes the context the next chunk reads).
  - `2` → **commit observed context** (used by `_compute_kv_cache` in closed-loop eval, when a *real*
    observation replaces the imagined one).
- When the pool is full, `allocate_slots` **evicts the oldest ids** — a sliding window. This is why the
  window is finite and why **per-chunk latency stays flat as the horizon grows** (see
  `study_scripts/05_kv_cache_ar_rollout.py`). Contrast a full-attention model whose cost grows with T.

In closed-loop eval the loop is: server predicts a chunk → client executes it in the sim → client sends
the *observed* keyframes back (`compute_kv_cache=True`) → those clean observations overwrite the
imagined history in the cache → next chunk. So the world model is **grounded by reality every chunk**.

---

## §5 — Inference-time machinery (how it fits a 3090 and stays fast)

- **Two diffusion loops per chunk** (`VA_Server._infer`): video (`num_inference_steps`, e.g. 20) then
  action (`action_num_inference_steps`, e.g. 50). Each loop is a flow-matching Euler integration.
- **Classifier-free guidance**: video uses `guidance_scale` (e.g. 5) — the batch is duplicated
  (cond/uncond); action typically `action_guidance_scale=1` (off).
- **Offloading** (`enable_offload`): the UMT5 text encoder (~11 GB) and Wan VAE (~2.8 GB) live on CPU;
  only the ~10 GB DiT is resident on GPU. Text is encoded once per reset; the VAE is moved to GPU only
  for the final decode. This is what keeps peak VRAM to ~13–18 GB.
- **Asynchronous execution** (`video_exec_step`): you can **truncate the video denoise loop early** —
  the action stream only needs a few clean video tokens in the cache to condition on, so you don't
  always pay for a fully denoised frame just to act. `study_scripts/04_latency_benchmark.py` sweeps this.

---

## §6 — Action representation: a 30-D bimanual "action video"

Actions are not tokens and not a small MLP output — they are a **latent video** the model denoises,
shape `(B, action_dim=30, frame_chunk, action_per_frame, 1)`. The 30 channels are a **standard
bimanual layout** (see README "Custom Dataset Preparation"):

```
0..6   left-arm EEF (7)      7..13  right-arm EEF (7)
14..20 left-arm joints (7)   21..27 right-arm joints (7)
28     left gripper (1)      29     right gripper (1)
```

Each env uses a **subset** via `used_action_channel_ids` and zeros the rest (`action_mask`):
- **LIBERO** (single 7-DoF arm): channels `0..6` only.
- **RoboTwin** (bimanual): `0..6` + `28` + `7..13` + `29` (both EEFs + both grippers).

Normalization is the familiar **q01/q99 quantile** scaling to `[-1,1]` (`preprocess_action` /
`postprocess_action`), per-env `norm_stat`. Same idea you learned in OpenVLA; the twist is the action
trajectory is generated by diffusion, jointly with the video.

---

## §7 — The knobs, and what each buys

| Knob (per-env config) | Effect | Trade |
|---|---|---|
| `frame_chunk_size` | frames generated per AR step | bigger = fewer AR steps, more latency/step |
| `num_inference_steps` (video) | video denoise quality | speed ↔ imagined-frame fidelity |
| `action_num_inference_steps` | action denoise quality | speed ↔ action precision |
| `video_exec_step` | truncate video loop early (async) | big speedup ↔ weaker video conditioning |
| `attn_window` | KV history length (chunks) | longer context ↔ more cache/compute |
| `guidance_scale` / `action_guidance_scale` | CFG strength | prompt adherence ↔ diversity/compute (2× batch) |
| `snr_shift` / `action_snr_shift` | noise-schedule warp per stream | matches each modality's difficulty |
| `enable_offload` | text-enc + VAE on CPU | fits 24 GB ↔ some latency |

---

## One-table summary

| | Standard VLA (OpenVLA/OFT) | **LingBot-VA** |
|---|---|---|
| Model class | discriminative policy | **generative video+action world model** |
| Backbone | language LLM (Llama-2-7B) | **Wan2.2 video DiT (~5 B)** + UMT5 + Wan VAE |
| Per-step output | action(s) | **future video latents + action trajectory** |
| Action head | discrete / L1 / small diffusion | **flow-matching diffusion over a 30-D action grid** |
| Time | one forward (chunk) | **autoregressive + KV cache (streaming)** |
| Attention | causal (LLM) / bidirectional block (OFT) | **causal-in-time + bidirectional-in-diffusion mask** |
| Two modalities | n/a | **one shared backbone (dual-stream MoT)** |
| Headline | ~76→97% LIBERO (OFT) | **98.5 LIBERO avg; first >90% on RoboTwin-2.0** |

Next: [03_CODE_WALKTHROUGH.md](03_CODE_WALKTHROUGH.md) traces one chunk through the actual code.
