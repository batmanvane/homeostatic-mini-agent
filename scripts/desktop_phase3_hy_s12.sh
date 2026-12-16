#!/usr/bin/env bash
# Phase 3 hybrid S12 on the desktop (14.12.2026): S11 setup in a world with action-independent heat disturbance.
# Order puts the main answer first: trained (about 20 h), eval trained + base (number, memory none/full), probe base +
# trained, readout 1; then shuffle (about 8 h), eval shuffle, probe shuffle, readout 2.
# Safe to start again: finished training runs (adapter_it16) are skipped, interrupted ones resume from resume.pt;
# evals and probes run once each (markers; an interrupted one starts again from scratch). Waits for a free GPU before
# each stage. A lock (flock on runs/phase3_hy_s12.lock) keeps a second start out.
# Usage: bash scripts/desktop_phase3_hy_s12.sh (held ssh session; see scripts/watch_desktop_s12.sh on the Mac)
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:/usr/lib/wsl/lib:$PATH" UV_NO_SYNC=1 HF_HUB_OFFLINE=1
LOG=runs/phase3_hy_s12.log
F='MatMul8bitLt\|Loading weights'
mkdir -p runs/eval_homeo_hy_s12_starts runs/eval_homeo_hy_s12_starts_shuffle runs/probe_heat_s12 runs/probe_heat_s12_shuffle
exec 9>runs/phase3_hy_s12.lock
if ! flock -n 9; then echo "== S12 chain already running, exit $(date)" >> "$LOG"; exit 0; fi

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
  if [ -n "$last" ] && [ -d "$last/adapter_it16" ]; then echo "== S12 $1 already finished: $last"; return; fi
  wait_gpu
  if [ -n "$last" ] && [ -f "$last/resume.pt" ]; then
    echo "== S12 $1 resume $last $(date)"
    uv run python scripts/train_homeo_mem.py "$2" --resume "$last" 2>&1 | grep --line-buffered -v "$F"
  else
    echo "== S12 $1 fresh $(date)"
    uv run python scripts/train_homeo_mem.py "$2" 2>&1 | grep --line-buffered -v "$F"
  fi
}

# evaluate <marker_dir> <config> <run>: once, marker .done
evaluate() {
  if [ ! -f "$1/.done" ]; then
    wait_gpu
    echo "== S12 eval $(date): $3"
    uv run python scripts/eval_homeo_mem.py "$2" "$3" 2>&1 | grep --line-buffered -v "$F"
    touch "$1/.done"
  fi
}

# probe <out_dir> <config> <sed expression>: once, marker .done
probe() {
  if [ ! -f "$1/.done" ]; then
    sed -e "$3" "$2" > "$1/config_resolved.yaml"
    wait_gpu
    echo "== S12 probe $(date): $1"
    uv run python scripts/probe_heat_counterfactual.py "$1/config_resolved.yaml" 2>&1 | grep --line-buffered -v "$F"
    touch "$1/.done"
  fi
}

{
  if [ -f runs/probe_heat_s12_shuffle/.done ]; then echo "== S12 already done, nothing to do $(date)"; exit 0; fi
  echo "== S12 chain started $(date)"
  train trained configs/train_homeo_hy_s21_s12_dist.yaml runs/train_homeo_hy_s12_dist
  T=$(ls -d runs/train_homeo_hy_s12_dist/2026* | tail -1)
  evaluate runs/eval_homeo_hy_s12_starts configs/eval_homeo_hy_s12_starts.yaml "$T"
  E=$(ls -d runs/eval_homeo_hy_s12_starts/2026* | tail -1)
  probe runs/probe_heat_s12 configs/probe_heat_s12.yaml "s#S12_EVAL#$E#;s#S12_RUN#$T#"
  P=$(ls -d runs/probe_heat_s12/2026* | tail -1)
  if [ ! -f runs/probe_heat_s12/.readout ]; then
    echo "== S12 readout 1 (trained) $(date)"
    uv run python scripts/analyze_mem.py "$E"
    uv run python scripts/analyze_rhythm.py "$T/steps.jsonl" "$E/steps.jsonl"
    uv run python scripts/analyze_advantage_by_heat.py "$T/steps.jsonl"
    uv run python scripts/analyze_heat_probe.py "$P/probe.jsonl" 30 40 50
    touch runs/probe_heat_s12/.readout
    echo "== S12 part 1 done $(date)"
  fi
  train shuffle configs/train_homeo_hy_shuffle_s21_s12_dist.yaml runs/train_homeo_hy_s12_dist_shuffle
  S=$(ls -d runs/train_homeo_hy_s12_dist_shuffle/2026* | tail -1)
  sed -e "s#out_dir: runs/eval_homeo_hy_s12_starts#out_dir: runs/eval_homeo_hy_s12_starts_shuffle#" \
    configs/eval_homeo_hy_s12_starts.yaml > runs/eval_homeo_hy_s12_starts_shuffle/config_resolved.yaml
  evaluate runs/eval_homeo_hy_s12_starts_shuffle runs/eval_homeo_hy_s12_starts_shuffle/config_resolved.yaml "$S"
  E2=$(ls -d runs/eval_homeo_hy_s12_starts_shuffle/2026* | tail -1)
  probe runs/probe_heat_s12_shuffle configs/probe_heat_s12_shuffle.yaml "s#S12_EVAL2#$E2#;s#S12_SHUF#$S#"
  P2=$(ls -d runs/probe_heat_s12_shuffle/2026* | tail -1)
  echo "== S12 readout 2 (shuffle) $(date)"
  uv run python scripts/analyze_mem.py "$E2"
  uv run python scripts/analyze_s6.py "$T/steps.jsonl" "$S/steps.jsonl" "$E2/steps.jsonl"
  uv run python scripts/analyze_rhythm.py "$S/steps.jsonl" "$E2/steps.jsonl"
  uv run python scripts/analyze_heat_probe.py "$P2/probe.jsonl" 30 40 50
  echo "== S12 done $(date)"
} >> "$LOG" 2>&1
