"""
02_va_anatomy.py — print LingBot-VA's dual-stream MoT anatomy, the interleaved sequence layout,
and per-component parameter counts. Fast: the transformer is instantiated on the META device
(no weights loaded, no VRAM), so this runs in a couple of seconds even without the checkpoint on GPU.

What you should take away:
  * ONE set of transformer blocks (`blocks`, shared "backbone") processes BOTH the video-latent
    stream and the action stream — this is the "shared backbone" release. What is *separated* per
    stream is the thin stuff at the edges: input embedder, time/text conditioner, and output head.
    (The forthcoming "separated" version duplicates the blocks too => full Mixture-of-Transformers.)
  * At TRAIN time all four sub-sequences are concatenated and one FlexAttention mask couples them
    (see 03_attention_mask_viz.py). At INFERENCE the video and action streams are two separate
    forward passes joined through a shared KV cache (see wan_va_server.py `_infer`/`_compute_kv_cache`).

Run:
    cd /home/albert/Desktop/lingbot-va
    .venv-lingbot/bin/python study_scripts/02_va_anatomy.py --config libero_i2av
    .venv-lingbot/bin/python study_scripts/02_va_anatomy.py --config robotwin_i2av
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "wan_va"))


def count(m):
    return sum(p.numel() for p in m.parameters())


def fmt(n):
    return f"{n/1e6:8.2f}M" if n < 1e9 else f"{n/1e9:8.3f}B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="libero_i2av")
    ap.add_argument("--checkpoint", default=None,
                    help="path to a checkpoint dir (reads transformer/config.json for exact dims)")
    args = ap.parse_args()

    from wan_va.configs import VA_CONFIGS
    cfg = VA_CONFIGS[args.config]

    ckpt = args.checkpoint or cfg.get("wan22_pretrained_model_name_or_path", "")
    tcfg_path = os.path.join(ckpt, "transformer", "config.json")
    if os.path.exists(tcfg_path):
        with open(tcfg_path) as f:
            tcfg = json.load(f)
        tcfg = {k: v for k, v in tcfg.items() if not k.startswith("_")}
        print(f"[config] read transformer dims from {tcfg_path}")
    else:
        # Defaults from model.py __main__ (the shared-backbone 5B config).
        tcfg = dict(patch_size=[1, 2, 2], num_attention_heads=24, attention_head_dim=128,
                    in_channels=48, out_channels=48, action_dim=30, text_dim=4096, freq_dim=256,
                    ffn_dim=14336, num_layers=30, cross_attn_norm=True, eps=1e-6,
                    rope_max_seq_len=1024, pos_embed_seq_len=None, attn_mode="torch")
        print("[config] checkpoint config.json not found — using model.py default dims")
    tcfg["attn_mode"] = "torch"  # avoid flex/flash paths for a pure structure print

    from wan_va.modules.model import WanTransformer3DModel
    # keep only kwargs the constructor accepts (the checkpoint config.json carries extra Wan keys
    # like added_kv_proj_dim / qk_norm / image_dim that from_pretrained filters out for us).
    import inspect
    valid = set(inspect.signature(WanTransformer3DModel.__init__).parameters)
    tcfg = {k: v for k, v in tcfg.items() if k in valid}
    with torch.device("meta"):
        model = WanTransformer3DModel(**tcfg)
    # model.config carries every constructor arg incl. defaults not present in config.json (e.g. action_dim=30)
    tcfg = dict(model.config)

    inner = tcfg["num_attention_heads"] * tcfg["attention_head_dim"]
    print("\n" + "=" * 78)
    print("LingBot-VA transformer (WanTransformer3DModel) — dual-stream MoT, shared backbone")
    print("=" * 78)
    print(f"inner dim (heads x head_dim)  : {inner}  ({tcfg['num_attention_heads']} x {tcfg['attention_head_dim']})")
    print(f"transformer blocks (SHARED)   : {tcfg['num_layers']}   ffn_dim {tcfg['ffn_dim']}")
    print(f"video latent channels (in/out): {tcfg['in_channels']}/{tcfg['out_channels']}   patch {tuple(tcfg['patch_size'])}")
    print(f"action dim                    : {tcfg['action_dim']}   text/cross dim {tcfg['text_dim']}")
    print(f"TOTAL parameters              : {fmt(count(model))}")

    print("\n--- what is SHARED across the two streams ---")
    print(f"  blocks (30x WanTransformerBlock)      {fmt(count(model.blocks))}   <- the backbone")
    print(f"  norm_out + scale_shift_table          {fmt(count(model.norm_out) + model.scale_shift_table.numel())}")

    print("\n--- what is SEPARATE per stream (the 'mixture' seams) ---")
    print(f"{'role':<24}{'VIDEO stream':<28}{'ACTION stream':<28}")
    print(f"{'-'*24}{'-'*28}{'-'*28}")
    def row(role, vname, vmod, aname, amod):
        v = f"{vname} {fmt(count(vmod)).strip()}"
        a = f"{aname} {fmt(count(amod)).strip()}"
        print(f"{role:<24}{v:<28}{a:<28}")
    row("input embedder", "patch_embedding_mlp", model.patch_embedding_mlp, "action_embedder", model.action_embedder)
    row("time+text conditioner", "condition_embedder", model.condition_embedder,
        "condition_embedder_action", model.condition_embedder_action)
    row("output head", "proj_out", model.proj_out, "action_proj_out", model.action_proj_out)
    print("  (condition_embedder_action is a deepcopy of condition_embedder — separate weights;")
    print("   the 30 transformer BLOCKS are shared — that is what 'shared backbone' means.)")

    # ---- sequence math for THIS env config ----
    ps = tcfg["patch_size"]
    H, W = cfg.height, cfg.width
    fcs = cfg.frame_chunk_size
    ncam = len(cfg.obs_cam_keys)
    if cfg.env_type == "robotwin_tshape":
        lat_h = ((H // 16) * 3) // 2
        lat_w = W // 16
    else:
        lat_h = H // 16
        lat_w = (W // 16) * ncam
    lat_tok = (fcs * lat_h * lat_w) // (ps[0] * ps[1] * ps[2])
    act_tok = fcs * cfg.action_per_frame

    print("\n" + "=" * 78)
    print(f"INTERLEAVED SEQUENCE (env='{args.config}', env_type='{cfg.env_type}')")
    print("=" * 78)
    print(f"image size                 : {H} x {W}   cameras {ncam}  ({', '.join(k.split('.')[-1] for k in cfg.obs_cam_keys)})")
    print(f"latent grid per chunk      : {fcs} frames x {lat_h} x {lat_w}  (VAE /16, patch {tuple(ps)})")
    print(f"  -> video tokens / chunk  : {lat_tok}")
    print(f"action layout per chunk    : {fcs} frames x {cfg.action_per_frame} action-steps/frame, dim {cfg.action_dim}")
    print(f"  -> action tokens / chunk : {act_tok}   (used channels: {len(cfg.used_action_channel_ids)}/{cfg.action_dim})")
    print(f"attention window (chunks)  : {cfg.attn_window}")
    print(f"denoising steps            : video {cfg.num_inference_steps} (snr_shift {cfg.snr_shift}) | "
          f"action {cfg.action_num_inference_steps} (snr_shift {cfg.action_snr_shift})")
    print(f"guidance (CFG)             : video {cfg.guidance_scale} | action {cfg.action_guidance_scale}")

    print("\ntrain-time concat order   : [latent_noisy | latent_clean | action_noisy | action_clean]")
    print("infer-time (server)       : denoise video pass -> denoise action pass, both reading a shared")
    print("                            KV cache of CLEAN past chunks (autoregressive world model).")
    print("\nSee 03_attention_mask_viz.py for the mask that couples these four blocks.")


if __name__ == "__main__":
    main()
