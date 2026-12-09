#!/usr/bin/env bash
# Capacity diagnostic continued to 32 iterations on the desktop (9.12.2026, pre-registered "in between" rule):
# resume the SFT run (about 6 h), eval adapter_it32 (about 35 min), teacher-played probe histories, heat probe for
# it16/it32 on own and teacher histories plus base on teacher histories (about 1.5 h), readout. Safe to start again:
# training continues from resume.pt, eval and probe run once each (markers). A lock keeps a second start out.
# Usage: bash scripts/desktop_sft32.sh (held ssh session, or Task Scheduler with an interactive login)
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:/usr/lib/wsl/lib:$PATH" UV_NO_SYNC=1 HF_HUB_OFFLINE=1
LOG=runs/sft32.log
F='MatMul8bitLt\|Loading weights'
T=runs/train_homeo_hy_sft/20261209-081542_Qwen3.5-9B
mkdir -p runs/eval_homeo_hy_sft32_starts runs/probe_heat_sft32
exec 9>runs/sft32.lock
if ! flock -n 9; then echo "== SFT32 chain already running, exit $(date)" >> "$LOG"; exit 0; fi

wait_gpu() {
  local free=0 used
  while [ "$free" -lt 3 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$used" -lt 2500 ]; then free=$((free + 1)); else free=0; fi
    [ "$free" -ge 3 ] || sleep 60
  done
}

{
  if [ -f runs/probe_heat_sft32/.done ]; then echo "== SFT32 already done, nothing to do $(date)"; exit 0; fi
  echo "== SFT32 chain started $(date)"
  [ -f "$T/config_it16.yaml" ] || cp "$T/config.yaml" "$T/config_it16.yaml"
  [ -f "$T/iterations_it16.jsonl" ] || cp "$T/iterations.jsonl" "$T/iterations_it16.jsonl"
  if [ ! -d "$T/adapter_it32" ]; then
    wait_gpu
    echo "== SFT32 train resume $T $(date)"
    uv run python scripts/train_homeo_sft.py configs/train_homeo_hy_sft32.yaml --resume "$T" 2>&1 | grep --line-buffered -v "$F"
  fi
  if [ ! -f runs/eval_homeo_hy_sft32_starts/.done ]; then
    wait_gpu
    echo "== SFT32 eval $(date)"
    uv run python scripts/eval_homeo_mem.py configs/eval_homeo_hy_sft32_starts.yaml "$T" 2>&1 | grep --line-buffered -v "$F"
    touch runs/eval_homeo_hy_sft32_starts/.done
  fi
  E=$(ls -d runs/eval_homeo_hy_sft32_starts/2026* | tail -1)
  uv run python scripts/train_homeo_sft.py configs/train_homeo_hy_sft32.yaml --teacher-steps runs/probe_heat_sft32/teacher_steps.jsonl 99 10
  sed -e "s#SFT_EVAL32#$E#" configs/probe_heat_sft32.yaml > runs/probe_heat_sft32/config_resolved.yaml
  wait_gpu
  echo "== SFT32 probe $(date)"
  uv run python scripts/probe_heat_counterfactual.py runs/probe_heat_sft32/config_resolved.yaml 2>&1 | grep --line-buffered -v "$F"
  P=$(ls -d runs/probe_heat_sft32/2026* | tail -1)
  touch runs/probe_heat_sft32/.done
  echo "== SFT32 readout $(date)"
  cat "$T/iterations.jsonl"
  uv run python scripts/analyze_mem.py "$E"
  uv run python scripts/analyze_rhythm.py "$E/steps.jsonl"
  uv run python scripts/analyze_heat_probe.py "$P/probe.jsonl"
  echo "== SFT32 done $(date)"
} >> "$LOG" 2>&1
