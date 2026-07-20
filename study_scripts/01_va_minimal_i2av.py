"""
01_va_minimal_i2av.py — the "see it run" script: from a single frame + a text prompt, LingBot-VA
imagines a short video AND predicts the action chunks that would produce it (image-to-video-action).

This is the self-contained analogue of the OpenVLA-OFT `01_minimal_inference` study script, but the
output is much richer: a VLA here is literally a *world model*, so one forward rollout gives you both
(a) a predicted video of the future and (b) the low-level action trajectory, chunk by chunk.

It drives the same code path as `wan_va/wan_va_server.py::generate()` (the README's
`CONFIG_NAME=..._i2av` recipe) but in a single process (no torchrun) so it is debuggable, and it adds
per-chunk latency, peak-VRAM, an action-trajectory plot, and a decoded MP4.

Run (needs the checkpoint downloaded and cfg.wan22_pretrained_model_name_or_path pointing at it):
    cd /home/albert/Desktop/lingbot-va
    .venv-lingbot/bin/python study_scripts/01_va_minimal_i2av.py \
        --config libero_i2av \
        --checkpoint checkpoints/lingbot-va-posttrain-libero-long \
        --num_chunks 4

Outputs (under study_outputs/):
    va_i2av_<config>.mp4    — the imagined video (all chunks, VAE-decoded)
    va_i2av_<config>.png    — first frame, last imagined frame, and the action trajectory
    va_i2av_<config>.json   — timing, VRAM, shapes, and the raw action array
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


def maybe_setup_dist():
    """Single-GPU: we deliberately DO NOT init torch.distributed. When dist is uninitialized,
    the server's `_configure_model` takes the plain `model.to(device)` path (no FSDP, no NCCL
    barrier). The multi-GPU launch scripts (torchrun) init dist and FSDP-shard instead."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="libero_i2av",
                    choices=["libero_i2av", "robotwin_i2av", "franka_i2av", "demo_i2av"])
    ap.add_argument("--checkpoint", default="checkpoints/lingbot-va-posttrain-libero-long")
    ap.add_argument("--num_chunks", type=int, default=4, help="chunks to roll out (each ~a few frames)")
    ap.add_argument("--prompt", default=None, help="override the config's default task prompt")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--no_offload", action="store_true",
                    help="keep VAE+text-encoder on GPU (needs >24GB; default offloads them to CPU)")
    args = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    maybe_setup_dist()

    from diffusers.utils import export_to_video
    from diffusers.video_processor import VideoProcessor

    from wan_va.configs import VA_CONFIGS
    from wan_va.wan_va_server import VA_Server

    cfg = VA_CONFIGS[args.config]
    cfg.wan22_pretrained_model_name_or_path = args.checkpoint
    cfg.num_chunks_to_infer = args.num_chunks
    cfg.save_root = str(OUT)
    cfg.rank, cfg.local_rank, cfg.world_size = 0, 0, 1
    # 24 GB card: keep the UMT5 text encoder (~11 GB) and Wan VAE (~2.8 GB) on CPU, stream them in.
    # (shared_config.py ships enable_offload=False, which only fits a multi-GPU / bigger card.)
    cfg.enable_offload = not args.no_offload
    if args.prompt:
        cfg.prompt = args.prompt

    t0 = time.time()
    server = VA_Server(cfg)
    server.video_processor = VideoProcessor(vae_scale_factor=1)
    # Two CPU-offload speed fixes (bf16 matmul/conv on CPU is emulated => ~50x slower than GPU):
    #  (a) text encoder: fp32 on CPU (~13s/prompt vs MINUTES in bf16). Used once per reset.
    #  (b) VAE: move back to GPU (only 2.8 GB). _encode_obs / decode are otherwise bf16-on-CPU and
    #      were the real "4 minutes per chunk-0" bottleneck. 10 GB DiT + 2.8 GB VAE fits 24 GB easily.
    if server.enable_offload:
        server.text_encoder = server.text_encoder.float()
        server.vae = server.vae.to(server.device).to(server.dtype)
        # RoboTwin's "T-shape" env loads a SECOND VAE (streaming_vae_half) for the wrist cameras;
        # move it to GPU too, else _encode_obs runs it in bf16 on CPU (minutes/chunk).
        if getattr(server, "streaming_vae_half", None) is not None:
            server.streaming_vae_half.vae = server.streaming_vae_half.vae.to(server.device).to(server.dtype)
    print(f"[load] server + Wan2.2 VAE/text-encoder/transformer ready in {time.time()-t0:.1f}s")
    print(f"[load] offload text_encoder->CPU(fp32); VAE->GPU: {server.enable_offload}")

    torch.cuda.reset_peak_memory_stats()
    server._reset(cfg.prompt)
    init_obs = server.load_init_obs()
    print(f"[task] {cfg.prompt!r}")
    print(f"[input] {len(cfg.obs_cam_keys)} camera(s): {', '.join(k.split('.')[-1] for k in cfg.obs_cam_keys)}")

    latents_lst, action_lst, chunk_ms = [], [], []
    for chunk_id in range(cfg.num_chunks_to_infer):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tc = time.time()
        actions, latents = server._infer(init_obs, frame_st_id=chunk_id * cfg.frame_chunk_size)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = (time.time() - tc) * 1000
        chunk_ms.append(dt)
        latents_lst.append(latents)
        action_lst.append(torch.from_numpy(actions))
        print(f"[chunk {chunk_id}] {dt:7.1f} ms  | latents {tuple(latents.shape)}  actions {actions.shape}")

    pred_latent = torch.cat(latents_lst, dim=2)
    pred_action = torch.cat(action_lst, dim=1).flatten(1).cpu().numpy()  # (used_dims, T)
    peak_vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"\n[vram] peak {peak_vram:.2f} GB during rollout")
    print(f"[latency] mean {np.mean(chunk_ms):.1f} ms/chunk over {len(chunk_ms)} chunks "
          f"(video {cfg.num_inference_steps} + action {cfg.action_num_inference_steps} denoise steps each)")
    print(f"[actions] full trajectory shape {pred_action.shape}  (channels x timesteps)")

    # ---- free the transformer/text-encoder, move VAE to GPU, decode the imagined video ----
    server.transformer.clear_cache(server.cache_name)
    server.streaming_vae.clear_cache()
    if getattr(server, "streaming_vae_half", None):
        server.streaming_vae_half.clear_cache()
    del server.transformer, server.text_encoder
    torch.cuda.empty_cache()
    if server.enable_offload:
        server.vae = server.vae.to(server.device).to(server.dtype)
    with torch.no_grad():
        video = server.decode_one_video(pred_latent, "np")[0]  # (T, H, W, 3) in [0,1]
    mp4 = OUT / f"va_i2av_{args.config}.mp4"
    export_to_video(video, str(mp4), fps=args.fps)
    print(f"[saved] {mp4}   ({len(video)} frames)")

    # ---- figure: first input frame, last imagined frame, action trajectory ----
    fig = plt.figure(figsize=(15, 4.5))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(init_obs["obs"][0][cfg.obs_cam_keys[0]]); ax1.set_title("input frame (t=0)"); ax1.axis("off")
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow((video[-1] * 255).astype(np.uint8)); ax2.set_title(f"imagined frame (t={len(video)-1})"); ax2.axis("off")
    ax3 = fig.add_subplot(1, 3, 3)
    T = pred_action.shape[1]
    for d in range(min(pred_action.shape[0], 8)):
        ax3.plot(range(T), pred_action[d], marker=".", ms=3, lw=1, label=f"ch{d}")
    ax3.set_xlabel("timestep"); ax3.set_ylabel("action value")
    ax3.set_title(f"predicted action trajectory ({pred_action.shape[0]} used channels)")
    ax3.legend(fontsize=7, ncol=2)
    fig.suptitle(f"LingBot-VA i2av · {args.config} · {cfg.prompt}", fontsize=11)
    fig.tight_layout()
    png = OUT / f"va_i2av_{args.config}.png"
    fig.savefig(png, dpi=110); print(f"[saved] {png}")

    summary = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "prompt": cfg.prompt,
        "num_chunks": cfg.num_chunks_to_infer,
        "frame_chunk_size": cfg.frame_chunk_size,
        "video_denoise_steps": cfg.num_inference_steps,
        "action_denoise_steps": cfg.action_num_inference_steps,
        "peak_vram_gb": round(peak_vram, 2),
        "ms_per_chunk_mean": round(float(np.mean(chunk_ms)), 1),
        "ms_per_chunk_all": [round(x, 1) for x in chunk_ms],
        "video_frames": int(len(video)),
        "action_shape": list(pred_action.shape),
    }
    js = OUT / f"va_i2av_{args.config}.json"
    js.write_text(json.dumps(summary, indent=2)); print(f"[saved] {js}")


if __name__ == "__main__":
    main()
