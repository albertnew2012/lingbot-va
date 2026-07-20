# Model structure reference (ground truth, with shapes)

The exact module tree of `WanTransformer3DModel` (wan_va/modules/model.py) and how data flows, for when
you want to check a claim against the code. Numbers are the LIBERO checkpoint (5.09 B params).

## Top-level config (`transformer/config.json` + defaults)

```
patch_size=[1,2,2]  num_attention_heads=24  attention_head_dim=128  => inner_dim=3072
in_channels=48  out_channels=48   action_dim=30   text_dim=4096
freq_dim=256  ffn_dim=14336  num_layers=30  cross_attn_norm=True  rope_max_seq_len=1024
attn_mode: "torch" (inference) | "flex" (training) | "flashattn"
```

## Module tree (with param counts from `02_va_anatomy.py`)

```
WanTransformer3DModel                                    5.089 B total
├── rope: WanRotaryPosEmbed                              (buffers; 3D RoPE over f,h,w — split 42/43/43 of 128)
├── patch_embedding_mlp: Linear(48*1*2*2=192 → 3072)     0.59 M   [VIDEO input embedder]
├── action_embedder:     Linear(30 → 3072)              0.10 M   [ACTION input embedder]
├── condition_embedder:        WanTimeTextImageEmbedding 88.9 M   [VIDEO time+text conditioner]
│   ├── timesteps_proj: Timesteps(256)                            (sinusoidal)
│   ├── time_embedder: TimestepEmbedding(256→3072)
│   ├── time_proj: Linear(3072 → 3072*6)                          (6 = AdaLN shift/scale/gate ×2)
│   └── text_embedder: PixArtAlphaTextProjection(4096→3072)       (bulk of the 88.9 M)
├── condition_embedder_action: WanTimeTextImageEmbedding 88.9 M   [ACTION conditioner — deepcopy]
├── blocks: 30 × WanTransformerBlock                     4.910 B  [SHARED BACKBONE]
│   └── each block (~163 M):
│       ├── norm1: FP32LayerNorm(3072, no affine)
│       ├── attn1: WanAttention (SELF, has KV cache)              q,k,v,out Linear(3072→3072) + RMSNorm q,k
│       ├── norm2: FP32LayerNorm(3072, affine if cross_attn_norm)
│       ├── attn2: WanAttention (CROSS to text, no cache)
│       ├── norm3: FP32LayerNorm(3072, no affine)
│       ├── ffn: FeedForward(3072 → 14336 → 3072, gelu-approx)    (~2/3 of block params)
│       └── scale_shift_table: Parameter(1,6,3072)                (AdaLN-Zero modulation)
├── norm_out: FP32LayerNorm(3072, no affine)
├── proj_out:        Linear(3072 → 48*prod(patch)=192)   0.59 M   [VIDEO output head]
├── action_proj_out: Linear(3072 → 30)                  0.09 M   [ACTION output head]
└── scale_shift_table: Parameter(1,2,3072)                        (final AdaLN)
```

**Shared vs separate:** the 30 blocks (4.91 B) are shared across the video and action streams. Separate
per stream: the input embedder, the time+text conditioner (`condition_embedder` vs
`condition_embedder_action`, a `deepcopy` ⇒ independent weights), and the output head. That is the
"shared backbone" design; the future "separated" version duplicates the blocks too (full MoT).

## `WanAttention.forward` (self-attn, model.py:414) — the KV cache

```
q,k,v = to_q(q), to_k(k), to_v(v)          # Linear 3072→3072
q = RMSNorm(q); k = RMSNorm(k)             # per-head-flattened RMS norm
q,k → (B, S, heads, head_dim);  rotary applied to q,k (self-attn only)
if kv_cache active:
    slots = update_cache(k, v, is_pred=(update_cache==1))   # allocate_slots evicts oldest if full
    key,value = pool[:, valid_slots]                        # gather all live cache K/V
out = attn_op(q, key, value)               # attn_op = custom_sdpa (torch) / flash / flex
if update_cache==0: restore_cache(slots)   # scratch step: free the slots again
out = to_out(out.flatten_heads)
```

Cache pool per self-attn layer: `total = (attn_window//2)*latent_tok + (attn_window//2)*action_tok`
slots, each `[batch, total, heads, head_dim]` for k and v, plus `id/mask/is_pred` bookkeeping arrays.

## `forward()` inference dispatch (model.py:800)

```
action_mode=False (VIDEO):  rearrange latents (b c (f p1)(h p2)(w p3) -> b (f h w)(c p1 p2 p3))
                            → patch_embedding_mlp → 30 blocks → norm_out+AdaLN → proj_out
                            → rearrange back to latent grid
action_mode=True  (ACTION): rearrange actions (b c f h w -> b (f h w) c)
                            → action_embedder → 30 blocks → norm_out+AdaLN → action_proj_out
text: condition_embedder.text_embedder(text_emb) → cross-attn context in every block
time: repeat_interleave(timesteps) → condition_embedder(_action) → AdaLN modulation (temb, timestep_proj)
rope: WanRotaryPosEmbed(grid_id) → per-token 3D rotary
```

## `forward_train()` (model.py:702) — training only

Concatenates `[latent_noisy | latent_clean | action_noisy | action_clean]`, pads to a multiple of 128,
builds `FlexAttnFunc.init_mask(...)` (the block-sparse mask; needs `attn_mode="flex"`), runs the 30
blocks once, splits the outputs, applies `proj_out`/`action_proj_out`. See
[05_TRAINING_DEEP_DIVE.md](05_TRAINING_DEEP_DIVE.md).

## Per-env sequence sizes (from the configs)

| | LIBERO | RoboTwin |
|---|---|---|
| image H×W | 128×128 | 256×320 |
| cameras | 2 (agentview, eye-in-hand) | 3 (high + L/R wrist, "T-shape") |
| latent grid / chunk | 4 × 8 × 16 | 2 × 24 × 20 (T-shape tiling) |
| video tokens / chunk | 128 | 240 |
| frame_chunk_size | 4 | 2 |
| action_per_frame | 4 | 16 |
| action tokens / chunk | 16 | 32 |
| used action channels | 7 (single arm) | 16 (bimanual EEF+grip) |
| attn_window | 30 | 72 |
| denoise steps (video/action) | 20 / 50 | 25 / 50 |
| CFG (video/action) | 5 / 1 | 5 / 1 |

## The surrounding pipeline (`AutoencoderKLWan`, `UMT5EncoderModel`)

- **VAE** compresses RGB video → 48-ch latents, spatial /16 (temporal handled by the streaming wrapper's
  causal-conv feature cache, `WanVAEStreamingWrapper`). `latents_mean/std` normalize/denormalize.
- **UMT5** encodes the instruction → `(≤512, 4096)`; consumed by cross-attn. Offloaded to CPU (fp32 for
  speed) in the study setup.
- **FlowMatchScheduler** provides `add_noise` / `step` (Euler on the rectified-flow velocity) /
  `training_target` (`ε − x₀`) / `training_weight`.
