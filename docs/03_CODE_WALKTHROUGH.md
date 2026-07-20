# Code walkthrough: one image-to-video-action chunk, end to end

Read this with [wan_va_server.py](../wan_va/wan_va_server.py) and
[model.py](../wan_va/modules/model.py) open in the debugger (config **"01 · VA minimal i2av"**,
`justMyCode:false`). Shapes are for the **LIBERO** checkpoint (`va_libero_cfg`): `128×128`, 2 cameras,
`frame_chunk_size=4`, `action_per_frame=4`, latent channels 48, `patch=(1,2,2)`, `inner_dim=3072`.

Derived per-chunk sizes (from `02_va_anatomy.py`):
`latent grid = 4 × 8 × 16` → **128 video tokens/chunk** (after /16 VAE and 1×2×2 patch);
`action = 4 × 4` → **16 action tokens/chunk**.

---

## Stage 0 — server construction (`VA_Server.__init__`, wan_va_server.py:43)

Loads four Wan2.2 pieces from the checkpoint dir: `vae` (`AutoencoderKLWan`), `tokenizer`
(`T5TokenizerFast`), `text_encoder` (`UMT5EncoderModel`), `transformer` (`WanTransformer3DModel`, with
`attn_mode="torch"`). With `enable_offload=True`, VAE + text encoder are placed on **CPU**; the
transformer goes to **GPU**. `_configure_model` then either FSDP-shards (multi-GPU, dist initialized) or
just `.to(device)` (single-GPU study path). Two `FlowMatchScheduler`s are created — one for video, one
for action — with different `snr_shift`.

---

## Stage 1 — reset (`_reset`, :377)

1. `use_cfg = guidance_scale>1 or action_guidance_scale>1`. For LIBERO video `guidance_scale=5` ⇒ CFG on.
2. Clear the transformer KV cache and the streaming-VAE cache; `frame_st_id = 0`.
3. Compute latent geometry: `latent_h = H//16 = 8`, `latent_w = (W//16)*num_cameras = 8*2 = 16`.
4. **Size the KV pool** (`create_empty_cache`): `total = (attn_window/2)·latent_tok + (attn_window/2)·
   action_tok` slots per self-attn layer (`init_kv_cache` allocates `k,v` of
   `[batch, total, heads, head_dim]` plus id/mask/is_pred bookkeeping).
5. Build the **action mask** (`used_action_channel_ids`; LIBERO = channels 0..6) and the q01/q99
   normalization tensors.
6. **Encode the prompt** (`encode_prompt` → `_get_t5_prompt_embeds`): tokenize to 512, run UMT5 on CPU,
   produce `prompt_embeds (1, 512, 4096)` (+ a zeroed `negative_prompt_embeds` for CFG). *This is the
   slow, one-time CPU step you see before chunk 0.*

---

## Stage 2 — one chunk (`_infer`, :443)

### 2a. Encode the first observation (only when `frame_st_id==0`)
`_encode_obs` (:325) stacks the camera PNGs → `(1,3,1,H,W)`, bilinearly resizes, scales to `[-1,1]`,
runs the **streaming VAE encoder** (`WanVAEStreamingWrapper.encode_chunk`) → `mu` (48-ch latent),
normalizes with the VAE's `latents_mean/std`, tiles cameras along width. Saved as `self.init_latent`
(shape `(1,48,1,8,16)`), used as the **first-frame condition**.

### 2b. Initialize the chunk's noise
```python
latents = randn(1, 48, frame_chunk_size, 8, 16)        # the future VIDEO to denoise
actions = randn(1, action_dim=30, frame_chunk_size, action_per_frame=4, 1)  # the future ACTIONS
```

### 2c. Video denoise loop (`for t in timesteps`, ~20 steps)
Per step:
1. `_prepare_latent_input` (:265) packs `noisy_latents`, a per-token `timesteps` vector, a **`grid_id`**
   (3D positions via `get_mesh_id`), and the cached `text_emb`. When `frame_st_id==0`, the first latent
   frame is pinned to `init_latent` (its timestep set to 0 — a clean condition).
2. `_repeat_input_for_cfg` duplicates the batch for classifier-free guidance (cond + uncond text).
3. `self.transformer(..., update_cache=1 if last_step else 0, action_mode=False)` →
   `forward()` (:800): `patch_embedding_mlp` embeds latents to `(1, L, 3072)`, 3D-RoPE from `grid_id`,
   AdaLN from the timestep, 30 blocks (`self-attn` reads/writes the **KV cache**, `cross-attn` on the
   text), `proj_out` → velocity prediction reshaped back to latent grid.
4. Off the last step, apply **CFG** (`pred = uncond + scale·(cond − uncond)`), then
   `scheduler.step` (flow-matching Euler) updates `latents`. On the last step, `update_cache=1` **keeps**
   this chunk's near-clean K/V in the pool (its context for the next chunk).

### 2d. Action denoise loop (`for t in action_timesteps`, ~50 steps)
Same structure with `action_mode=True`: `action_embedder` embeds `(1,16,3072)`, `condition_embedder_
action` supplies the timestep/text conditioning, blocks run (attending — through the shared cache — to
the just-committed *clean video* tokens of this chunk **and** the clean history of prior chunks),
`action_proj_out` → action velocity. `action_guidance_scale=1` ⇒ no CFG for actions here. Last step
commits action K/V. Finally unused channels are zeroed (`actions[:, ~action_mask] *= 0`).

### 2e. Post-process
`postprocess_action` un-normalizes q01/q99 → physical units and selects `used_action_channel_ids`.
`_infer` returns `(actions_np, latents)`. Latents are saved for later VAE decode.

---

## Stage 3 — the rollout (`generate`, :647) / closed loop

**i2av** (`generate`): loop `num_chunks_to_infer` times calling `_infer(init_obs,
frame_st_id=chunk*frame_chunk_size)`. Each chunk's last-step `update_cache=1` extends the world model,
so later chunks are conditioned on earlier *imagined* frames — a pure open-loop dream. After the loop,
free the transformer/text encoder, move the VAE to GPU, `decode_one_video(all_latents)` → `demo.mp4`.

**closed-loop eval** (server mode + `evaluation/libero/client.py`): the client executes the predicted
chunk in the simulator, then calls `infer(dict(obs=keyframes, compute_kv_cache=True, state=action))`.
`_compute_kv_cache` (:572) runs the **real observed** video+action through with `update_cache=2`,
**overwriting the imagined history with reality** before the next chunk. That's the only structural
difference from i2av: grounding.

---

## The three `update_cache` values (WanAttention.forward, model.py:414)

| value | meaning | when |
|---|---|---|
| `0` | scratch: use K/V for this attention, then `restore_cache` (free the slots) | every denoise step except the last |
| `1` | prediction: **keep** this chunk's K/V (marked `is_pred`) as next-chunk context | last denoise step of each loop (i2av) |
| `2` | commit **observed** context (not a prediction) | `_compute_kv_cache`, closed-loop only |

`allocate_slots` (:366) evicts the **oldest ids** when the pool is full ⇒ a sliding window of size
`attn_window`. This is the mechanism behind flat per-chunk latency (see `05_kv_cache_ar_rollout.py`).

---

## Debugging tips
- Breakpoint at the top of the **video** loop and the **action** loop in `_infer`; watch `latents` and
  `actions` shapes and `t` decreasing. One chunk = (video steps + action steps) transformer calls.
- Inspect `self.transformer.blocks[0].attn1.attn_caches['pos']` after chunk 0 — `mask.sum()` is how many
  cache slots are live; it grows to the window size then plateaus.
- In `forward()`, print `latent_hidden_states.shape` right after the embedder to confirm 128 (video) vs
  16 (action) tokens. If your read-out is off, check `action_mode` routing (embedder + head + conditioner
  all switch on it).
- The `patch_embedding.{weight,bias}` "unused weights" warning is expected: the model uses
  `patch_embedding_mlp` (Linear), not the Wan conv `patch_embedding`.
