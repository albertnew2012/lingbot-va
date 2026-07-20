"""
03_attention_mask_viz.py — draw the AR-diffusion attention mask that IS LingBot-VA.

The single most important idea in this repo lives in `WanTransformer3DModel`'s FlexAttention mask
(`FlexAttnFunc._get_mask_mod` in wan_va/modules/model.py). It is what makes ONE transformer do
"causal world modeling + within-chunk diffusion" at the same time. This script reconstructs that mask
in pure numpy (no GPU, no checkpoint) for a tiny toy sequence and renders it, so you can SEE the four
rules the paper's dual-stream MoT enforces.

Reconstructed sequence layout (exactly the order the model concatenates in `forward_train`):

    [ latent_noisy | latent_clean | action_noisy | action_clean ]

Per-token bookkeeping (mirrors the repo):
  * seq_ids   : batch element (all 0 here — single sample)
  * frame_ids : latent -> (frame // chunk_size)*2 ,  action -> (frame // chunk_size)*2 + 1
                => within one chunk, the action block sits ONE step AFTER its latent block, so the
                   interleaving is  latent_0 -> action_0 -> latent_1 -> action_1 -> ...
  * noise_ids : 0 for the noisy (being-denoised) tokens, 1 for the clean (context / KV-cache) tokens

The mask (query q may attend to key k) is the OR of three regimes, AND-ed with same-sample and a
sliding window:

  clean2clean  & block_causal          : clean tokens build a CAUSAL world-model history (f_k <= f_q)
  noise2clean  & block_causal_exclude   : noisy tokens read STRICTLY-earlier clean history (f_k <  f_q)
  noise2noise  & block_self             : noisy tokens denoise BIDIRECTIONALLY but only within their
                                          own frame (f_k == f_q)
  ... & block_window(|f_q - f_k| <= W)  : the finite attention window (cfg.attn_window)

Run:
    cd /home/albert/Desktop/lingbot-va
    .venv-lingbot/bin/python study_scripts/03_attention_mask_viz.py
Outputs:
    study_outputs/attention_mask.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "study_outputs"
OUT.mkdir(exist_ok=True)


def build_tokens(num_chunks, chunk_size, latent_tokens_per_frame, action_tokens_per_frame):
    """Return per-token (modality, noise, frame_id, chunk) arrays in the repo's concat order."""
    n_lat_frames = num_chunks * chunk_size
    n_act_frames = num_chunks * chunk_size

    def latent_frame_id(f):   # matches: latent_frame_id // chunk_size * 2
        return (f // chunk_size) * 2

    def action_frame_id(f):   # matches: action_frame_id // chunk_size * 2 + 1
        return (f // chunk_size) * 2 + 1

    toks = []  # (label, modality, noise, frame_id)
    # order in forward_train: latent_noisy, latent_clean, action_noisy, action_clean
    for noise, tag in [(0, "Ln"), (1, "Lc")]:      # latent noisy then clean
        for f in range(n_lat_frames):
            for _ in range(latent_tokens_per_frame):
                toks.append((tag, "latent", noise, latent_frame_id(f), f // chunk_size))
    for noise, tag in [(0, "An"), (1, "Ac")]:      # action noisy then clean
        for f in range(n_act_frames):
            for _ in range(action_tokens_per_frame):
                toks.append((tag, "action", noise, action_frame_id(f), f // chunk_size))

    frame_ids = np.array([t[3] for t in toks])
    noise_ids = np.array([t[2] for t in toks])
    return toks, frame_ids, noise_ids


def build_mask(frame_ids, noise_ids, window):
    """Vectorized reconstruction of FlexAttnFunc._get_mask_mod (single sample => seq_mask always True)."""
    fq = frame_ids[:, None]
    fk = frame_ids[None, :]
    nq = noise_ids[:, None]
    nk = noise_ids[None, :]

    clean2clean = (nq == 1) & (nk == 1) & (fk <= fq)                 # causal world model
    noise2clean = (nq == 0) & (nk == 1) & (fk < fq)                 # read earlier clean history
    noise2noise = (nq == 0) & (nk == 0) & (fk == fq)               # within-frame bidirectional denoise
    mask = clean2clean | noise2clean | noise2noise
    mask &= (np.abs(fq - fk) <= window)                             # sliding window
    return mask, clean2clean, noise2clean, noise2noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_chunks", type=int, default=3)
    ap.add_argument("--chunk_size", type=int, default=1)
    ap.add_argument("--latent_tokens_per_frame", type=int, default=4)
    ap.add_argument("--action_tokens_per_frame", type=int, default=2)
    ap.add_argument("--window", type=int, default=8, help="in frame_id units (2 per chunk)")
    args = ap.parse_args()

    toks, frame_ids, noise_ids = build_tokens(
        args.num_chunks, args.chunk_size,
        args.latent_tokens_per_frame, args.action_tokens_per_frame)
    mask, c2c, n2c, n2n = build_mask(frame_ids, noise_ids, args.window)
    N = len(toks)

    # Console summary
    print(f"toy sequence: {N} tokens "
          f"({args.num_chunks} chunks x chunk_size {args.chunk_size}; "
          f"{args.latent_tokens_per_frame} latent + {args.action_tokens_per_frame} action tok/frame)")
    print("concat order: [latent_noisy | latent_clean | action_noisy | action_clean]")
    print(f"allowed attention pairs: {int(mask.sum())}/{N*N} "
          f"({100*mask.mean():.1f}% dense)")
    print(f"  clean->clean (causal world model): {int(c2c.sum())}")
    print(f"  noise->clean (history readout)   : {int(n2c.sum())}")
    print(f"  noise->noise (within-chunk diff) : {int(n2n.sum())}")

    # ---- Figure: a color-coded mask (which RULE lets each pair through) ----
    # 0 = blocked, 1 = clean2clean, 2 = noise2clean, 3 = noise2noise
    coded = np.zeros((N, N), dtype=int)
    coded[c2c & mask] = 1
    coded[n2c & mask] = 2
    coded[n2n & mask] = 3

    cmap = matplotlib.colors.ListedColormap(["#f2f2f2", "#1f77b4", "#ff7f0e", "#2ca02c"])
    fig, ax = plt.subplots(figsize=(9, 8.2))
    ax.imshow(coded, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")

    # segment boundaries between the four blocks
    counts = {}
    for lbl, *_ in toks:
        counts[lbl] = counts.get(lbl, 0) + 1
    order = ["Ln", "Lc", "An", "Ac"]
    names = {"Ln": "latent noisy", "Lc": "latent clean",
             "An": "action noisy", "Ac": "action clean"}
    bounds, acc = [], 0
    for k in order:
        acc += counts.get(k, 0)
        bounds.append(acc)
    for b in bounds[:-1]:
        ax.axhline(b - 0.5, color="k", lw=1.2)
        ax.axvline(b - 0.5, color="k", lw=1.2)
    ticks, acc = [], 0
    for k in order:
        c = counts.get(k, 0)
        ticks.append((acc + c / 2 - 0.5, names[k]))
        acc += c
    ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], rotation=20, ha="right", fontsize=9)
    ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=9)
    ax.set_xlabel("KEY (attended to)"); ax.set_ylabel("QUERY (attending)")
    ax.set_title("LingBot-VA attention mask — one transformer, three regimes\n"
                 f"(toy: {args.num_chunks} chunks, window={args.window} frame-ids)", fontsize=11)

    legend = [
        mpatches.Patch(color="#1f77b4", label="clean→clean  (causal world-model history)"),
        mpatches.Patch(color="#ff7f0e", label="noise→clean  (condition on earlier clean context)"),
        mpatches.Patch(color="#2ca02c", label="noise→noise  (within-chunk bidirectional denoise)"),
        mpatches.Patch(color="#f2f2f2", label="blocked"),
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    png = OUT / "attention_mask.png"
    fig.savefig(png, dpi=120, bbox_inches="tight")
    print(f"\n[saved] {png}")
    print("\nRead the figure: the CLEAN blocks form a lower-triangular (causal) world model; the noisy\n"
          "action/latent tokens can look back at clean history but only denoise against their OWN chunk.\n"
          "At inference this 'clean history' is exactly what lives in the KV cache across chunks.")


if __name__ == "__main__":
    main()
