#!/usr/bin/env bash
# Counterfactual heat probe after S11 on the desktop (9.12.2026); about 3 h. Runs once (marker .done); an interrupted
# run starts again from scratch. Waits for a free GPU (< 2.5 GB used, three checks in a row).
# Usage (Task Scheduler, no console window):
#   conhost.exe --headless wsl.exe -d Ubuntu -- bash -lc 'cd /home/alwin/homeo && bash scripts/desktop_probe_heat_s11.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:/usr/lib/wsl/lib:$PATH" UV_NO_SYNC=1 HF_HUB_OFFLINE=1
LOG=runs/probe_heat_s11.log
F='MatMul8bitLt\|Loading weights'
DONE=runs/probe_heat_s11/.done

wait_gpu() {
  local free=0 used
  while [ "$free" -lt 3 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$used" -lt 2500 ]; then free=$((free + 1)); else free=0; fi
    [ "$free" -ge 3 ] || sleep 60
  done
}

{
  if [ -f "$DONE" ]; then echo "== probe already done, nothing to do $(date)"; exit 0; fi
  echo "== probe started $(date)"
  wait_gpu
  uv run python scripts/probe_heat_counterfactual.py configs/probe_heat_s11.yaml 2>&1 | grep --line-buffered -v "$F"
  OUT=$(ls -d runs/probe_heat_s11/2026* | tail -1)
  touch "$DONE"
  echo "== probe readout $(date)"
  uv run python scripts/analyze_heat_probe.py "$OUT/probe.jsonl"
  echo "== probe done $(date)"
} >> "$LOG" 2>&1
