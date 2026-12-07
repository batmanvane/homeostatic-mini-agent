#!/usr/bin/env bash
# Phase 3 hybrid S11 on the desktop (7.12.2026): S10 (32 episodes, entropy_coef 0.01) with noisy heat steps (heat_noise 8);
# two evals: fixed start as S10, and exploring starts on held-out seeds.
# Safe to start again after an interruption: a finished training run (adapter_it16) is skipped, an interrupted one
# continues from its resume.pt (after the last finished iteration), the eval runs once (marker .done), and the chain
# exits at once when everything is done. Waits for a free GPU (< 2.5 GB used, three checks in a row) before training.
# Usage (Task Scheduler, no console window):
#   conhost.exe --headless wsl.exe -d Ubuntu -- bash -lc 'cd /home/alwin/homeo && bash scripts/desktop_phase3_hy_s11.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:/usr/lib/wsl/lib:$PATH" UV_NO_SYNC=1 HF_HUB_OFFLINE=1
LOG=runs/phase3_hy_s11.log
F='MatMul8bitLt\|Loading weights'
EVAL_DONE=runs/eval_homeo_hy_s11/.done

wait_gpu() {
  local free=0 used
  while [ "$free" -lt 3 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$used" -lt 2500 ]; then free=$((free + 1)); else free=0; fi
    [ "$free" -ge 3 ] || sleep 60
  done
}

# train <label> <config> <out_dir>: skip if finished, resume if interrupted, else start fresh
train() {
  local last
  last=$(ls -d "$3"/2026* 2>/dev/null | tail -1 || true)
  if [ -n "$last" ] && [ -d "$last/adapter_it16" ]; then
    echo "== S11 $1 already finished: $last"
    return
  fi
  wait_gpu
  if [ -n "$last" ] && [ -f "$last/resume.pt" ]; then
    echo "== S11 $1 resume $last $(date)"
    uv run python scripts/train_homeo_mem.py "$2" --resume "$last" 2>&1 | grep --line-buffered -v "$F"
  else
    echo "== S11 $1 fresh $(date)"
    uv run python scripts/train_homeo_mem.py "$2" 2>&1 | grep --line-buffered -v "$F"
  fi
}

{
  if [ -f "$EVAL_DONE" ]; then echo "== S11 already done, nothing to do $(date)"; exit 0; fi
  echo "== S11 chain started $(date)"
  train trained configs/train_homeo_hy_s21_s11_noise.yaml runs/train_homeo_hy_s11_noise
  train shuffle configs/train_homeo_hy_shuffle_s21_s11_noise.yaml runs/train_homeo_hy_s11_noise_shuffle
  T=$(ls -d runs/train_homeo_hy_s11_noise/2026* | tail -1)
  S=$(ls -d runs/train_homeo_hy_s11_noise_shuffle/2026* | tail -1)
  wait_gpu
  if [ ! -f runs/eval_homeo_hy_s11/.fixed_done ]; then  # an interrupted eval starts again from scratch
    echo "== S11 eval fixed start $(date): $T $S"
    uv run python scripts/eval_homeo_mem.py configs/eval_homeo_hy_s11.yaml "$T" "$S" 2>&1 | grep --line-buffered -v "$F"
    touch runs/eval_homeo_hy_s11/.fixed_done
  fi
  echo "== S11 eval exploring starts $(date)"
  uv run python scripts/eval_homeo_mem.py configs/eval_homeo_hy_s11_starts.yaml "$T" "$S" 2>&1 | grep --line-buffered -v "$F"
  EVAL=$(ls -d runs/eval_homeo_hy_s11/2026* | tail -1)
  EVAL2=$(ls -d runs/eval_homeo_hy_s11_starts/2026* | tail -1)
  touch "$EVAL_DONE"
  echo "== S11 readout $(date)"
  uv run python scripts/analyze_mem.py "$EVAL"
  uv run python scripts/analyze_mem.py "$EVAL2"
  uv run python scripts/analyze_s6.py "$T/steps.jsonl" "$S/steps.jsonl" "$EVAL/steps.jsonl"
  uv run python scripts/analyze_s6.py "$T/steps.jsonl" "$S/steps.jsonl" "$EVAL2/steps.jsonl"
  uv run python scripts/analyze_advantage_by_heat.py "$T/steps.jsonl"
  uv run python scripts/analyze_rhythm.py "$T/steps.jsonl" "$EVAL/steps.jsonl" "$EVAL2/steps.jsonl"
  echo "== S11 done $(date)"
} >> "$LOG" 2>&1
