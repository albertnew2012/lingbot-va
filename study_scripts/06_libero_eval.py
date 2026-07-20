"""
06_libero_eval.py — closed-loop LIBERO evaluation, single process, direct server calls.

This reproduces the paper's LIBERO number-generating loop, but WITHOUT the websocket server/client
split and WITHOUT torchrun: we build the VA_Server in-process (offload + fp32 text encoder, the fixes
from docs/04) and call `server.infer(...)` directly. The control loop is copied faithfully from the
shipped `evaluation/libero/client.py::run_one` so the semantics match the repo.

The loop each episode:
    server.infer(reset=True, prompt)                              # clear KV cache, encode prompt
    while not done and t < 800:
        action = server.infer(obs=first_obs, prompt)['action']    # predict a chunk (uses KV cache)
        step every low-level action in the sim, collect keyframes
        server.infer(obs=keyframes, compute_kv_cache=True, state=action)  # GROUND the world model

Needs the LIBERO sim (reuses ~/Desktop/LIBERO) and EGL headless rendering:
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
      .venv-lingbot/bin/python study_scripts/06_libero_eval.py \
        --checkpoint checkpoints/lingbot-va-posttrain-libero-long \
        --benchmark libero_10 --num_tasks 1 --trials_per_task 1

Writes videos + a JSON success summary under study_outputs/libero_eval/.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# LIBERO's init-state .pt files contain numpy arrays; torch>=2.6 defaults weights_only=True and rejects
# them. LIBERO predates that, so restore the old behavior for this eval process.
_orig_torch_load = torch.load
def _patched_torch_load(*a, **k):
    k.setdefault("weights_only", False)
    return _orig_torch_load(*a, **k)
torch.load = _patched_torch_load

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "study_outputs" / "libero_eval"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "wan_va"))


def build_server(checkpoint, video_steps=None, action_steps=None):
    from diffusers.video_processor import VideoProcessor
    from wan_va.configs import VA_CONFIGS
    from wan_va.wan_va_server import VA_Server
    cfg = VA_CONFIGS["libero"]            # server-mode LIBERO config (128x128, 2 cams, single arm)
    cfg.wan22_pretrained_model_name_or_path = checkpoint
    cfg.save_root = str(OUT)
    cfg.rank, cfg.local_rank, cfg.world_size = 0, 0, 1
    cfg.enable_offload = True
    if video_steps:  cfg.num_inference_steps = video_steps
    if action_steps: cfg.action_num_inference_steps = action_steps
    server = VA_Server(cfg)
    # Same offload speed fixes as the i2av scripts (see docs/04 §4): text encoder fp32 on CPU, and
    # crucially move the VAE to GPU — closed-loop eval calls _encode_obs EVERY chunk (compute_kv_cache),
    # and a bf16 VAE on CPU makes each encode take minutes.
    server.text_encoder = server.text_encoder.float()
    server.vae = server.vae.to(server.device).to(server.dtype)
    server.video_processor = VideoProcessor(vae_scale_factor=1)
    return server, cfg


def _extract_obs(obs):
    agentview = np.ascontiguousarray(obs["agentview_image"][::-1])
    eye = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
    return {"observation.images.agentview_rgb": agentview, "observation.images.eye_in_hand_rgb": eye}


def run_one(server, benchmark_name, task_idx, episode_idx, max_t=800):
    from libero.libero import benchmark as libero_benchmark
    from libero.libero.envs import OffScreenRenderEnv
    bench = libero_benchmark.get_benchmark_dict()[benchmark_name]()
    prompt = bench.get_task(task_idx).language
    env_args = {"bddl_file_name": bench.get_task_bddl_file_path(task_idx),
                "camera_heights": 128, "camera_widths": 128}
    init_states = bench.get_task_init_states(task_idx)

    env = OffScreenRenderEnv(**env_args)
    env.reset()
    env.set_init_state(init_states[episode_idx % init_states.shape[0]])
    for _ in range(5):
        obs, _, _, _ = env.step([0.] * 7)
    first_obs = _extract_obs(obs)

    server.infer(dict(reset=True, prompt=prompt))
    frames, done, first = [], False, True
    t0 = time.time()
    while env.env.timestep < max_t and not done:
        action = server.infer(dict(obs=first_obs, prompt=prompt))["action"]  # (7, F, H)
        assert action.shape[2] % 4 == 0
        apf = action.shape[2] // 4
        key_frames = []
        for i in range(1 if first else 0, action.shape[1]):
            for j in range(action.shape[2]):
                obs, _, done, _ = env.step(action[:, i, j])
                if done:
                    break
                if (j + 1) % apf == 0:
                    o = _extract_obs(obs)
                    frames.append(o["observation.images.agentview_rgb"])
                    key_frames.append(o)
            if done:
                break
        first = False
        if not done:
            server.infer(dict(obs=key_frames, compute_kv_cache=True, imagine=False, state=action))
    dt = time.time() - t0
    nsteps = env.env.timestep      # capture BEFORE close (env.env is gone after close)
    env.close()

    # save rollout video
    try:
        import imageio
        vid = OUT / f"{benchmark_name}_task{task_idx}_ep{episode_idx}_{'success' if done else 'fail'}.mp4"
        if frames:
            imageio.mimsave(vid, [f.astype(np.uint8) for f in frames], fps=30)
    except Exception as e:
        print(f"[warn] video save failed: {e}")
    print(f"[task {task_idx} ep {episode_idx}] {'SUCCESS' if done else 'fail'}  "
          f"({nsteps} sim steps, {dt:.0f}s)  «{prompt}»", flush=True)
    return bool(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/lingbot-va-posttrain-libero-long")
    ap.add_argument("--benchmark", default="libero_10",
                    choices=["libero_10", "libero_goal", "libero_spatial", "libero_object"])
    ap.add_argument("--num_tasks", type=int, default=1)
    ap.add_argument("--trials_per_task", type=int, default=1)
    ap.add_argument("--video_steps", type=int, default=None, help="override video denoise steps (speed)")
    ap.add_argument("--action_steps", type=int, default=None, help="override action denoise steps")
    ap.add_argument("--max_t", type=int, default=800)
    args = ap.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    server, cfg = build_server(args.checkpoint, args.video_steps, args.action_steps)

    results = {}
    n_succ = n_tot = 0
    for task_idx in range(args.num_tasks):
        task_succ = 0
        for ep in range(args.trials_per_task):
            ok = run_one(server, args.benchmark, task_idx, ep, args.max_t)
            n_tot += 1; n_succ += int(ok); task_succ += int(ok)
            results[f"task{task_idx}_ep{ep}"] = ok
            (OUT / f"results_{args.benchmark}.json").write_text(json.dumps(
                {"success_rate": n_succ / n_tot, "n_success": n_succ, "n_total": n_tot,
                 "detail": results}, indent=2))
        print(f"[task {task_idx}] {task_succ}/{args.trials_per_task}", flush=True)
    print(f"\n=== {args.benchmark}: {n_succ}/{n_tot} = {100*n_succ/max(1,n_tot):.1f}% "
          f"(paper libero_10/Long: 98.5) ===", flush=True)


if __name__ == "__main__":
    main()
