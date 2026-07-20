"""
05_kv_cache_ar_rollout.py — watch the world model "dream": a longer autoregressive rollout, and the
evidence that inference is STREAMING (bounded cost per chunk) thanks to the finite KV-cache window.

The story this script makes concrete:
  * Each chunk's LAST denoise step commits its (clean) K/V into a fixed-size cache pool
    (`WanAttention.update_cache`, `allocate_slots` evicts the oldest when full — cfg.attn_window).
  * The next chunk denoises while ATTENDING to that cached history => autoregressive world modeling.
  * Because the cache window is bounded, per-chunk latency stays ~flat as the horizon grows (unlike
    full-sequence attention which would grow with T). We plot that.

Artifacts:
  * a filmstrip of the imagined video (frames sampled across the whole rollout)
  * the action trajectory with chunk boundaries marked (continuity across chunks)
  * per-chunk latency vs chunk index (streaming = flat)

Run:
    cd /home/albert/Desktop/lingbot-va
    .venv-lingbot/bin/python study_scripts/05_kv_cache_ar_rollout.py \
        --config libero_i2av --checkpoint checkpoints/lingbot-va-posttrain-libero-long --num_chunks 8
Outputs: study_outputs/ar_rollout_<config>.{png,mp4,json}
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "study_outputs"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "wan_va"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="libero_i2av")
    ap.add_argument("--checkpoint", default="checkpoints/lingbot-va-posttrain-libero-long")
    ap.add_argument("--num_chunks", type=int, default=8)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29597")
    for k, v in [("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")]:
        os.environ.setdefault(k, v)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from diffusers.utils import export_to_video
    from diffusers.video_processor import VideoProcessor

    from wan_va.configs import VA_CONFIGS
    from wan_va.wan_va_server import VA_Server

    cfg = VA_CONFIGS[args.config]
    cfg.wan22_pretrained_model_name_or_path = args.checkpoint
    cfg.num_chunks_to_infer = args.num_chunks
    cfg.save_root = str(OUT)
    cfg.rank, cfg.local_rank, cfg.world_size = 0, 0, 1
    cfg.enable_offload = True   # 24 GB: text-enc on CPU; VAE moved to GPU below (see docs/04 §4)

    server = VA_Server(cfg)
    if server.enable_offload:
        server.text_encoder = server.text_encoder.float()        # fp32 CPU encode (fast)
        server.vae = server.vae.to(server.device).to(server.dtype)  # VAE on GPU (fast encode/decode)
    server.video_processor = VideoProcessor(vae_scale_factor=1)
    server._reset(cfg.prompt)
    init_obs = server.load_init_obs()

    # cache pool size (per attention layer): how many tokens the window holds
    lat_tok = None
    try:
        pool = server.transformer.blocks[0].attn1.attn_caches[server.cache_name]
        pool_tokens = int(pool["k"].shape[1])
    except Exception:
        pool_tokens = None

    latents_lst, action_lst, chunk_ms = [], [], []
    for c in range(cfg.num_chunks_to_infer):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        actions, latents = server._infer(init_obs, frame_st_id=c * cfg.frame_chunk_size)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        chunk_ms.append((time.time() - t) * 1000)
        latents_lst.append(latents)
        action_lst.append(torch.from_numpy(actions))
        print(f"[chunk {c}] {chunk_ms[-1]:7.1f} ms")

    pred_latent = torch.cat(latents_lst, dim=2)
    pred_action = torch.cat(action_lst, dim=1).flatten(1).cpu().numpy()
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0

    # decode imagined video
    server.transformer.clear_cache(server.cache_name)
    del server.transformer, server.text_encoder
    torch.cuda.empty_cache()
    if server.enable_offload:
        server.vae = server.vae.to(server.device).to(server.dtype)
    with torch.no_grad():
        video = server.decode_one_video(pred_latent, "np")[0]
    mp4 = OUT / f"ar_rollout_{args.config}.mp4"
    export_to_video(video, str(mp4), fps=args.fps)

    # ---- figure ----
    fig = plt.figure(figsize=(15, 8))
    # (a) filmstrip
    k = 6
    idxs = np.linspace(0, len(video) - 1, k).astype(int)
    for i, fi in enumerate(idxs):
        ax = fig.add_subplot(3, k, i + 1)
        ax.imshow((video[fi] * 255).astype(np.uint8)); ax.axis("off")
        ax.set_title(f"t={fi}", fontsize=8)
    fig.text(0.5, 0.955, f"Imagined rollout (world model) — {args.config} — {cfg.prompt}",
             ha="center", fontsize=11)

    # (b) action trajectory with chunk boundaries
    ax2 = fig.add_subplot(3, 1, 2)
    T = pred_action.shape[1]
    per_chunk = T / cfg.num_chunks_to_infer
    for d in range(min(pred_action.shape[0], 8)):
        ax2.plot(range(T), pred_action[d], lw=1, marker=".", ms=2, label=f"ch{d}")
    for c in range(1, cfg.num_chunks_to_infer):
        ax2.axvline(c * per_chunk, color="grey", ls="--", lw=0.6)
    ax2.set_title("action trajectory (dashed = chunk boundaries; note continuity across chunks)", fontsize=10)
    ax2.set_xlabel("timestep"); ax2.set_ylabel("value"); ax2.legend(fontsize=6, ncol=4)

    # (c) per-chunk latency (streaming => flat)
    ax3 = fig.add_subplot(3, 1, 3)
    ax3.plot(range(len(chunk_ms)), chunk_ms, marker="o", color="#c44e52")
    ax3.set_ylim(0, max(chunk_ms) * 1.3)
    ax3.set_title(f"per-chunk latency (flat => bounded KV window, streaming inference) · peak {peak:.1f} GB",
                  fontsize=10)
    ax3.set_xlabel("chunk index"); ax3.set_ylabel("ms")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    png = OUT / f"ar_rollout_{args.config}.png"
    fig.savefig(png, dpi=110)
    print(f"[saved] {png}")
    print(f"[saved] {mp4}  ({len(video)} frames)")

    (OUT / f"ar_rollout_{args.config}.json").write_text(json.dumps(dict(
        config=args.config, num_chunks=cfg.num_chunks_to_infer, attn_window=cfg.attn_window,
        kv_pool_tokens_per_layer=pool_tokens, peak_vram_gb=round(peak, 2),
        ms_per_chunk=[round(x, 1) for x in chunk_ms], video_frames=int(len(video)),
        action_shape=list(pred_action.shape)), indent=2))
    print(f"[saved] {OUT / f'ar_rollout_{args.config}.json'}")
    print(f"\nKV pool holds ~{pool_tokens} tokens/layer (window {cfg.attn_window}); "
          f"latency std across chunks = {np.std(chunk_ms):.1f} ms (small => streaming).")


if __name__ == "__main__":
    main()
