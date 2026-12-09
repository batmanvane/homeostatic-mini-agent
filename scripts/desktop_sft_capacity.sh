#!/usr/bin/env bash
# Supervised capacity diagnostic on the desktop (9.12.2026): SFT training (about 6 h, resumable), exploring-starts eval
# (number, memory none and full), heat probe with offsets (about 1.5 h), readout. Safe to start again: a finished
# training (adapter_it16) is skipped, an interrupted one continues from resume.pt; eval and probe run once each
# (markers); an interrupted eval or probe starts again from scratch. Waits for a free GPU before each stage. A lock
# (flock on runs/sft_capacity.lock) keeps a second start (Task Scheduler while an ssh-started run is going) out.
# Usage (Task Scheduler, no console window):
#   conhost.exe --headless wsl.exe -d Ubuntu -- bash -lc 'cd /home/alwin/homeo && bash scripts/desktop_sft_capacity.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:/usr/lib/wsl/lib:$PATH" UV_NO_SYNC=1 HF_HUB_OFFLINE=1
LOG=runs/sft_capacity.log
F='MatMul8bitLt\|Loading weights'
mkdir -p runs/eval_homeo_hy_sft_starts runs/probe_heat_sft
exec 9>runs/sft_capacity.lock
if ! flock -n 9; then echo "== SFT chain already running, exit $(date)" >> "$LOG"; exit 0; fi

wait_gpu() {
  local free=0 used
  while [ "$free" -lt 3 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$used" -lt 2500 ]; then free=$((free + 1)); else free=0; fi
    [ "$free" -ge 3 ] || sleep 60
  done
}

{
  if [ -f runs/probe_heat_sft/.done ]; then echo "== SFT already done, nothing to do $(date)"; exit 0; fi
  echo "== SFT chain started $(date)"
  last=$(ls -d runs/train_homeo_hy_sft/2026* 2>/dev/null | tail -1 || true)
  if [ -z "$last" ] || [ ! -d "$last/adapter_it16" ]; then
    wait_gpu
    if [ -n "$last" ] && [ -f "$last/resume.pt" ]; then
      echo "== SFT train resume $last $(date)"
      uv run python scripts/train_homeo_sft.py configs/train_homeo_hy_sft.yaml --resume "$last" 2>&1 | grep --line-buffered -v "$F"
    else
      echo "== SFT train fresh $(date)"
      uv run python scripts/train_homeo_sft.py configs/train_homeo_hy_sft.yaml 2>&1 | grep --line-buffered -v "$F"
    fi
  fi
  T=$(ls -d runs/train_homeo_hy_sft/2026* | tail -1)
  if [ ! -f runs/eval_homeo_hy_sft_starts/.done ]; then
    wait_gpu
    echo "== SFT eval $(date): $T"
    uv run python scripts/eval_homeo_mem.py configs/eval_homeo_hy_sft_starts.yaml "$T" 2>&1 | grep --line-buffered -v "$F"
    touch runs/eval_homeo_hy_sft_starts/.done
  fi
  E=$(ls -d runs/eval_homeo_hy_sft_starts/2026* | tail -1)
  sed -e "s#SFT_RUN#$T#" -e "s#SFT_EVAL#$E#" configs/probe_heat_sft.yaml > runs/probe_heat_sft/config_resolved.yaml
  wait_gpu
  echo "== SFT probe $(date)"
  uv run python scripts/probe_heat_counterfactual.py runs/probe_heat_sft/config_resolved.yaml 2>&1 | grep --line-buffered -v "$F"
  P=$(ls -d runs/probe_heat_sft/2026* | tail -1)
  touch runs/probe_heat_sft/.done
  echo "== SFT readout $(date)"
  cat "$T/iterations.jsonl"
  uv run python scripts/analyze_mem.py "$E"
  uv run python scripts/analyze_rhythm.py "$E/steps.jsonl"
  uv run python scripts/analyze_heat_probe.py "$P/probe.jsonl"
  echo "== SFT done $(date)"
} >> "$LOG" 2>&1
