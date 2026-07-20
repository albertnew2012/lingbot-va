# Training deep dive (read, don't run) — the flow-matching objective and the data pipeline

Full training runs on an 8-GPU node with FSDP; a single 3090 can't reproduce it. This doc gets you to
*understand* the recipe from [`wan_va/train.py`](../wan_va/train.py),
[`WanTransformer3DModel.forward_train`](../wan_va/modules/model.py), and the README's data pipeline —
enough to modify or post-train it, without burning GPU-months.

---

## 1. The objective: joint flow-matching on video + action

LingBot-VA is trained with **rectified-flow / flow-matching** (not ε-prediction diffusion, not
cross-entropy). For a clean sample `x₀` (a video-latent chunk or an action chunk) and noise `ε`:

```
noisy = (1 − σ_t)·x₀ + σ_t·ε          # FlowMatchScheduler.add_noise
target = ε − x₀                        # FlowMatchScheduler.training_target  (the flow "velocity")
loss  = weight(t) · MSE(model(noisy, t, context), target)
```

The **total loss is `latent_loss + action_loss`** (`Trainer.compute_loss`), each an MSE against its own
flow target, **timestep-weighted** (`training_weight`, a bell-shaped emphasis on mid-noise) and
**frame-normalized**. The action loss is additionally **masked to the used channels**
(`actions_mask`), so unused arms/joints contribute nothing. Video and action use **separate schedulers**
with different `snr_shift` (`snr_shift` vs `action_snr_shift`) — the two modalities are noised on
different schedules on purpose.

Key `_add_noise` details (`train.py:167`):
- **Per-frame timesteps.** Each frame in the chunk samples its **own** timestep
  (`sample_timestep_id(batch_size=F)`) — frames are at *different* noise levels within one forward. This
  is what teaches the model to denoise a partially-known future (some frames cleaner than others), the
  training-time analogue of the KV-cache history at inference.
- **Noisy conditioning** (`noisy_cond_prob=0.5` for video, `0.0` for action). Half the time the "clean"
  conditioning frames are themselves lightly re-noised (timesteps in `[0.5,1.0]`). This robustifies the
  model against its own imperfect predictions during autoregressive rollout (exposure-bias fix).

---

## 2. `forward_train` — how the four streams become one sequence

`forward_train` (`model.py:702`) concatenates, in order:

```
hidden = [ latent_noisy | latent_clean(cond) | action_noisy | action_clean(cond) ]
```

then builds the coupling mask with `FlexAttnFunc.init_mask(...)` (the `attn_mode="flex"` path — this is
why **training requires `attn_mode="flex"`**; `torch`/`flashattn` don't apply the block mask). The
mask uses the `(seq_id, frame_id, noise_id)` bookkeeping described in
[02 §3](02_LINGBOT_VS_STANDARD_VLA.md) and drawn by `study_scripts/03_attention_mask_viz.py`. After the
30 shared blocks, the sequence is split back into video vs action and sent through `proj_out` /
`action_proj_out`.

Two randomized curriculum knobs per step (`_prepare_input_dict`, `train.py:242`):
- `chunk_size = randint(1,5)` — the model sees chunk sizes 1–4, so inference can pick any.
- `window_size = randint(4,65)` — random attention window, so the model is robust to the eval
  `attn_window` (30 for LIBERO, 72 for RoboTwin).

This randomization is why one checkpoint works across `frame_chunk_size`/`attn_window` settings.

---

## 3. The systems recipe (`Trainer.__init__`)

| Piece | Choice | Note |
|---|---|---|
| params | transformer only (VAE + text encoder frozen) | load fp32 on CPU → FSDP shard → bf16 compute |
| sharding | `fully_shard` per attn/ffn/block (`distributed/fsdp.py`) | + activation checkpointing (`apply_ac`) |
| precision | `MixedPrecisionPolicy(param=bf16, reduce=fp32)` | reduce in fp32 for stable grads |
| optimizer | AdamW (fused), grad-clip 2.0 | `betas`, `weight_decay` from config |
| schedule | warmup→constant (`warmup_constant_lambda`) | `warmup_steps` from config |
| batching | `MultiLatentLeRobotDataset` + `DistributedSampler` | `batch_size` per GPU × `world_size` |
| accumulation | `gradient_accumulation_steps` | README suggests global batch 32–64 |
| checkpoint | rank-0 saves `transformer/` in diffusers bf16 format | same layout as the released checkpoints |

Launch (README): `NGPU=8 CONFIG_NAME='libero_train' bash script/run_va_posttrain.sh` (or
`robotwin_train`). It's `torchrun --nproc_per_node=NGPU -m wan_va.train`.

---

## 4. The data pipeline (why you can't just point it at raw MP4s)

Training consumes **pre-extracted latents**, not pixels. Per the README "Custom Dataset Preparation":

```
Raw episodes ──(1)──▶ LeRobot dataset (videos/ + meta/episodes.jsonl + actions)
             ──(2)──▶ add `action_config` (start/end frame + action_text) to episodes.jsonl
             ──(3)──▶ Wan2.2 VAE-encode each clip → latents/…/episode_{i}_{start}_{end}.pth
             ──(4)──▶ MultiLatentLeRobotDataset serves {latents, actions, actions_mask, text_emb}
```

Each `.pth` stores the flattened VAE `latent [N,C]` (bf16), its `latent_num_frames/height/width`, the
source `video_*` dims, the **UMT5 `text_emb [L,D]`** of the action description, `frame_ids`, and the
`start/end` frame — so **both the video VAE encode and the text encode are done offline**, and training
only does the DiT forward/backward. The **30-D action layout** (bimanual EEF+joints+grippers; missing
dims zero-padded) and the `used_action_channel_ids`/`norm_stat` per env are exactly what
[02 §6](02_LINGBOT_VS_STANDARD_VLA.md) describes.

---

## 5. Post-training on your own robot (the realistic path)

You would: convert to LeRobot format → annotate `action_config` → VAE-encode to `latents/` → set an env
config (`used_action_channel_ids`, `norm_stat` from your data's quantiles, camera keys, sizes) →
`resume_from` the released `lingbot-va-base` or a posttrain checkpoint → run `run_va_posttrain.sh`.
Memory: with FSDP + activation checkpointing the ~5 B model trains on 8×(40–80 GB); a single 24 GB card
is not enough for full fine-tuning (understand the recipe; don't attempt it here).

**Self-test:** (1) Why is the flow target `ε − x₀` and not `ε`? (2) Why per-frame timesteps within a
chunk, and how does that mirror inference? (3) What does `noisy_cond_prob=0.5` defend against?
(4) Why must training use `attn_mode="flex"` but inference `attn_mode="torch"`?
