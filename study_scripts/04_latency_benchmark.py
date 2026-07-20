"""
04_latency_benchmark.py — how fast is one LingBot-VA control step, and which knobs move it?

A VLA-as-world-model pays for TWO diffusion loops per chunk: a video-latent denoise
(cfg.num_inference_steps) and an action denoise (cfg.action_num_inference_steps). This script measures
the per-chunk wall-clock on THIS GPU and sweeps the speed knobs the paper calls "asynchronous
execution":

  * video denoise steps        (cfg.num_inference_steps)
  * video_exec_step            (truncate the video loop early — the KV cache only needs a few clean
                                video tokens to condition the action stream; you don't always need a
                                fully denoised frame to ACT)

For each setting it reports ms/chunk and the effective control rate. One chunk emits
`frame_chunk_size * action_per_frame` low-level actions, so:
      effective control Hz  ~=  (frame_chunk_size * action_per_frame) / chunk_seconds

Run:
    cd /home/albert/Desktop/lingbot-va
    .venv-lingbot/bin/python study_scripts/04_latency_benchmark.py \
        --config libero_i2av --checkpoint checkpoints/lingbot-va-posttrain-libero-long
Outputs:
    study_outputs/latency_benchmark_<config>.json / .png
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


def time_chunks(server, cfg, init_obs, n_warmup=1, n_timed=3):
    """Reset the AR cache, run a few chunks, return mean ms over the timed ones."""
    server._reset(cfg.prompt)
    ms = []
    for i in range(n_warmup + n_timed):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        server._infer(init_obs, frame_st_id=i * cfg.frame_chunk_size)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if i >= n_warmup:
            ms.append((time.time() - t) * 1000)
    return float(np.mean(ms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="libero_i2av")
    ap.add_argument("--checkpoint", default="checkpoints/lingbot-va-posttrain-libero-long")
    args = ap.parse_args()

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29598")
    for k, v in [("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")]:
        os.environ.setdefault(k, v)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from wan_va.configs import VA_CONFIGS
    from wan_va.wan_va_server import VA_Server

    cfg = VA_CONFIGS[args.config]
    cfg.wan22_pretrained_model_name_or_path = args.checkpoint
    cfg.save_root = str(OUT)
    cfg.rank, cfg.local_rank, cfg.world_size = 0, 0, 1
    cfg.enable_offload = True   # 24 GB: text-enc on CPU; VAE moved to GPU below (see docs/04 §4)

    server = VA_Server(cfg)
    if server.enable_offload:
        server.text_encoder = server.text_encoder.float()
        server.vae = server.vae.to(server.device).to(server.dtype)
    from diffusers.video_processor import VideoProcessor
    server.video_processor = VideoProcessor(vae_scale_factor=1)
    init_obs = server.load_init_obs()

    actions_per_chunk = cfg.frame_chunk_size * cfg.action_per_frame
    base_video_steps = cfg.num_inference_steps
    base_action_steps = cfg.action_num_inference_steps

    results = []

    # 1) baseline (paper defaults for this env)
    ms = time_chunks(server, cfg, init_obs)
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    results.append(dict(name="baseline", video_steps=base_video_steps, action_steps=base_action_steps,
                        video_exec_step=-1, ms=ms))
    print(f"[baseline] video {base_video_steps} + action {base_action_steps} steps: {ms:.1f} ms/chunk, "
          f"peak {peak:.2f} GB, ~{1000*actions_per_chunk/ms:.1f} actions/s")

    # 2) sweep video denoise steps (action fixed)
    for vs in sorted({max(4, base_video_steps // 2), base_video_steps, base_video_steps + 10}):
        cfg.num_inference_steps = vs
        cfg.video_exec_step = -1
        ms = time_chunks(server, cfg, init_obs)
        results.append(dict(name=f"video_steps={vs}", video_steps=vs, action_steps=base_action_steps,
                            video_exec_step=-1, ms=ms))
        print(f"[video_steps={vs}] {ms:.1f} ms/chunk")
    cfg.num_inference_steps = base_video_steps

    # 3) async: truncate the video loop early (video_exec_step) — the action stream still runs full
    for ves in [max(2, base_video_steps // 4), max(4, base_video_steps // 2)]:
        cfg.video_exec_step = ves
        ms = time_chunks(server, cfg, init_obs)
        results.append(dict(name=f"video_exec_step={ves}", video_steps=base_video_steps,
                            action_steps=base_action_steps, video_exec_step=ves, ms=ms))
        print(f"[video_exec_step={ves}] {ms:.1f} ms/chunk  (async: stop video denoise early)")
    cfg.video_exec_step = -1

    for r in results:
        r["effective_action_hz"] = round(1000 * actions_per_chunk / r["ms"], 2)
        r["ms"] = round(r["ms"], 1)

    summary = dict(config=args.config, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                   actions_per_chunk=actions_per_chunk, peak_vram_gb=round(peak, 2), results=results)
    (OUT / f"latency_benchmark_{args.config}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[saved] {OUT / f'latency_benchmark_{args.config}.json'}")

    names = [r["name"] for r in results]
    msv = [r["ms"] for r in results]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(range(len(names)), msv, color="#4c72b0")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("ms per chunk"); ax.set_title(f"LingBot-VA per-chunk latency · {args.config} · {summary['gpu']}")
    for b, r in zip(bars, results):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r['effective_action_hz']:.0f} Hz",
                ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    (fig.savefig(OUT / f"latency_benchmark_{args.config}.png", dpi=110))
    print(f"[saved] {OUT / f'latency_benchmark_{args.config}.png'}")


if __name__ == "__main__":
    main()
