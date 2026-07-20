#!/usr/bin/env bash
# ---------------------------------------------------------------------------------------------------
# run_overnight_study.sh — unattended LingBot-VA study compute on ONE RTX 3090.
# Sequential, robust jobs; each logs to study_outputs/overnight/ and appends to results.md so partial
# progress survives a crash. Mirrors the openvla-oft overnight script.
#
# Jobs (skip any with SKIP_*=1):
#   1. anatomy + attention-mask figures            (instant, no GPU)
#   2. LIBERO i2av demo (imagined video+actions)   (~1 min)
#   3. latency benchmark (ms/chunk, async knobs)   (~3 min)
#   4. AR world-model rollout (8 chunks, filmstrip)(~1 min)
#   5. download RoboTwin ckpt + RoboTwin i2av demo (download ~24 GB, then ~2 min)
#   6. LIBERO closed-loop eval, reduced            (minutes/episode; only if LIBERO importable)
#
# Tunables (env): LIBERO_TASKS, LIBERO_TRIALS, EVAL_VIDEO_STEPS, EVAL_ACTION_STEPS, SKIP_ROBOTWIN,
#                 SKIP_EVAL, ROLLOUT_CHUNKS, DEMO_CHUNKS.
# ---------------------------------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")"
REPO="$PWD"
PY="$REPO/.venv-lingbot/bin/python"
CKPT_LIBERO="$REPO/checkpoints/lingbot-va-posttrain-libero-long"
CKPT_ROBOTWIN="$REPO/checkpoints/lingbot-va-posttrain-robotwin"

export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$REPO:/home/albert/Desktop/LIBERO"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0

OUTDIR="$REPO/study_outputs/overnight"; mkdir -p "$OUTDIR"
RES="$OUTDIR/results.md"
DEMO_CHUNKS="${DEMO_CHUNKS:-6}"
ROLLOUT_CHUNKS="${ROLLOUT_CHUNKS:-8}"
LIBERO_TASKS="${LIBERO_TASKS:-3}"
LIBERO_TRIALS="${LIBERO_TRIALS:-2}"
# Reduced denoise steps for eval so a small sample fits overnight on ONE 3090 (paper uses 20/50;
# each full-step episode is ~10-12 min). This is a pipeline check + rough sample, not a stat reproduction.
EVAL_VIDEO_STEPS="${EVAL_VIDEO_STEPS:-10}"
EVAL_ACTION_STEPS="${EVAL_ACTION_STEPS:-20}"
EVAL_MAX_T="${EVAL_MAX_T:-520}"

log(){ echo "[$(date +%H:%M:%S)] $*"; }
{ echo "# LingBot-VA overnight study — measured on this machine"; echo;
  echo "_Started: $(date)_ · GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) · offload on (text-enc CPU fp32, VAE GPU)."; echo; } > "$RES"

########################################################################################## 1
log "JOB 1: anatomy + attention-mask (no GPU)"
$PY study_scripts/02_va_anatomy.py --config libero_i2av > "$OUTDIR/01_anatomy.log" 2>&1 || log "job1a failed"
$PY study_scripts/03_attention_mask_viz.py > "$OUTDIR/01_mask.log" 2>&1 || log "job1b failed"
{ echo "## 1. Architecture"; echo '```';
  grep -aE "TOTAL param|blocks \(30|inner dim|video tokens|action tokens|denoising steps" "$OUTDIR/01_anatomy.log" 2>/dev/null;
  echo '```'; echo "Figures: study_outputs/attention_mask.png"; echo; } >> "$RES"

########################################################################################## 2
log "JOB 2: LIBERO i2av demo ($DEMO_CHUNKS chunks)"
$PY study_scripts/01_va_minimal_i2av.py --config libero_i2av --checkpoint "$CKPT_LIBERO" \
    --num_chunks "$DEMO_CHUNKS" > "$OUTDIR/02_i2av_libero.log" 2>&1 || log "job2 failed"
{ echo "## 2. LIBERO i2av (imagined video + actions)"; echo '```';
  grep -aE "chunk [0-9]|vram|latency|saved" "$OUTDIR/02_i2av_libero.log" | tr -d '\r';
  echo '```'; echo "Video: study_outputs/va_i2av_libero_i2av.mp4 · Fig: va_i2av_libero_i2av.png"; echo; } >> "$RES"

########################################################################################## 3
log "JOB 3: latency benchmark"
$PY study_scripts/04_latency_benchmark.py --config libero_i2av --checkpoint "$CKPT_LIBERO" \
    > "$OUTDIR/03_latency.log" 2>&1 || log "job3 failed"
{ echo "## 3. Latency (per chunk)"; echo '```';
  grep -aE "baseline|video_steps|video_exec_step|actions/s|ms/chunk" "$OUTDIR/03_latency.log" | tr -d '\r' | tail -12;
  echo '```'; echo "Fig: study_outputs/latency_benchmark_libero_i2av.png"; echo; } >> "$RES"

########################################################################################## 4
log "JOB 4: AR world-model rollout ($ROLLOUT_CHUNKS chunks)"
$PY study_scripts/05_kv_cache_ar_rollout.py --config libero_i2av --checkpoint "$CKPT_LIBERO" \
    --num_chunks "$ROLLOUT_CHUNKS" > "$OUTDIR/04_rollout.log" 2>&1 || log "job4 failed"
{ echo "## 4. AR rollout / KV-cache streaming"; echo '```';
  grep -aE "chunk [0-9]|KV pool|latency std|peak" "$OUTDIR/04_rollout.log" | tr -d '\r' | tail -12;
  echo '```'; echo "Fig: study_outputs/ar_rollout_libero_i2av.png · Video: ar_rollout_libero_i2av.mp4"; echo; } >> "$RES"

########################################################################################## 5
if [ "${SKIP_ROBOTWIN:-0}" != "1" ]; then
  FREE_GB=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc '0-9')
  if [ ! -d "$CKPT_ROBOTWIN/transformer" ] && [ "${FREE_GB:-0}" -lt 30 ]; then
    log "JOB 5: SKIP robotwin download (only ${FREE_GB}GB free, need ~30)"
    echo "## 5. RoboTwin i2av — skipped (low disk: ${FREE_GB}GB)"$'\n' >> "$RES"
  else
    log "JOB 5: robotwin checkpoint + i2av demo"
    if [ ! -d "$CKPT_ROBOTWIN/transformer" ]; then
      hf download robbyant/lingbot-va-posttrain-robotwin --local-dir "$CKPT_ROBOTWIN" \
        > "$OUTDIR/05_download.log" 2>&1 || log "robotwin download failed"
    fi
    # set attn_mode -> torch for inference
    $PY - "$CKPT_ROBOTWIN/transformer/config.json" <<'PYCFG' 2>/dev/null || true
import json,sys
p=sys.argv[1]; d=json.load(open(p)); d["attn_mode"]="torch"; json.dump(d,open(p,"w"),indent=2)
print("attn_mode set to torch")
PYCFG
    $PY study_scripts/01_va_minimal_i2av.py --config robotwin_i2av --checkpoint "$CKPT_ROBOTWIN" \
        --num_chunks "$DEMO_CHUNKS" > "$OUTDIR/05_i2av_robotwin.log" 2>&1 || log "job5 demo failed"
    { echo "## 5. RoboTwin i2av (README showcase)"; echo '```';
      grep -aE "chunk [0-9]|vram|latency|saved" "$OUTDIR/05_i2av_robotwin.log" | tr -d '\r';
      echo '```'; echo "Video: study_outputs/va_i2av_robotwin_i2av.mp4"; echo; } >> "$RES"
  fi
fi

########################################################################################## 6
if [ "${SKIP_EVAL:-0}" != "1" ]; then
  log "JOB 6: LIBERO closed-loop eval ($LIBERO_TASKS tasks x $LIBERO_TRIALS trials)"
  if $PY -c "import libero, robosuite" 2>/dev/null; then
    $PY study_scripts/06_libero_eval.py --checkpoint "$CKPT_LIBERO" --benchmark libero_10 \
        --num_tasks "$LIBERO_TASKS" --trials_per_task "$LIBERO_TRIALS" \
        --video_steps "$EVAL_VIDEO_STEPS" --action_steps "$EVAL_ACTION_STEPS" --max_t "$EVAL_MAX_T" \
        > "$OUTDIR/06_libero_eval.log" 2>&1 || log "job6 eval failed (see log)"
    { echo "## 6. LIBERO closed-loop eval (reduced: $LIBERO_TASKS tasks x $LIBERO_TRIALS trials)"; echo '```';
      grep -aE "task [0-9].*ep|SUCCESS|fail|===" "$OUTDIR/06_libero_eval.log" | tr -d '\r' | tail -20;
      echo '```'; echo "Paper LIBERO-Long: 98.5%. Videos under study_outputs/libero_eval/."; echo; } >> "$RES"
  else
    log "JOB 6: SKIP (libero/robosuite not importable in .venv-lingbot)"
    { echo "## 6. LIBERO eval — skipped (sim deps not installed in .venv-lingbot)";
      echo "Install with the LIBERO block in setup_lingbot_env.sh, then re-run with SKIP_EVAL=0."; echo; } >> "$RES"
  fi
fi

echo "_Finished: $(date)_" >> "$RES"
log "ALL DONE → $RES"
