#!/usr/bin/env bash
# Mac-side watcher for S12 (14.12.2026): waits until the desktop answers over ssh, syncs the S12 files (tar over
# ssh, md5 compared), runs the world and memory tests there, then holds an ssh session with the chain
# scripts/desktop_phase3_hy_s12.sh. If the session drops (network, Windows restart), it waits for the desktop again
# and restarts the chain, which resumes. Stops when the log shows "== S12 done", after a failed sync or test, or
# after MAX_HOURS, or after three failures of the chain itself in a row. Jobs started over ssh die with the session,
# so the Mac must stay awake while this runs.
# Usage (on the Mac, from the repo): caffeinate -i bash scripts/watch_desktop_s12.sh
#   SKIP_SETUP=1 ... skips sync and tests (restart of the watcher while the chain runs)
set -uo pipefail
cd "$(dirname "$0")/.."
MAX_HOURS=${MAX_HOURS:-96}
FILES="src/homeo/world.py tests/test_world.py scripts/analyze_heat_probe.py scripts/sim_disturbance.py
scripts/desktop_phase3_hy_s12.sh configs/train_homeo_hy_s21_s12_dist.yaml configs/train_homeo_hy_shuffle_s21_s12_dist.yaml
configs/eval_homeo_hy_s12_starts.yaml configs/probe_heat_s12.yaml configs/probe_heat_s12_shuffle.yaml"
REMOTE="wsl -d Ubuntu -- bash -s"
TMP=$(mktemp -d)
end=$(( $(date +%s) + MAX_HOURS * 3600 ))
log() { echo "[watch $(date '+%d.%m. %H:%M')] $*"; }

wait_up() {
  until ssh -o ConnectTimeout=20 -o BatchMode=yes desktop "echo up" >/dev/null 2>&1; do
    [ "$(date +%s)" -ge "$end" ] && { log "desktop not reachable, giving up"; exit 1; }
    sleep 300
  done
}

remote() { ssh -o ConnectTimeout=20 desktop "$REMOTE" 2>&1 | grep -v 'screen size is bogus'; }

log "waiting for the desktop"
wait_up
if [ -n "${SKIP_SETUP:-}" ]; then log "SKIP_SETUP set: no sync, no tests"; else
log "desktop up, syncing"
# shellcheck disable=SC2086
B=$(tar czf - $FILES 2>/dev/null | base64)
# shellcheck disable=SC2086
printf 'cd /home/alwin/homeo && echo %s | base64 -d | tar xzf - 2>/dev/null && md5sum %s\n' "$B" "$(echo $FILES)" | remote > "$TMP/remote.md5"
# shellcheck disable=SC2086
for f in $FILES; do echo "$(md5 -q "$f")  $f"; done > "$TMP/local.md5"
if ! diff -q "$TMP/local.md5" "$TMP/remote.md5" >/dev/null; then log "sync mismatch"; diff "$TMP/local.md5" "$TMP/remote.md5"; exit 1; fi
log "sync ok, testing"
printf 'cd /home/alwin/homeo && export PATH=$HOME/.local/bin:/usr/lib/wsl/lib:$PATH UV_NO_SYNC=1 HF_HUB_OFFLINE=1 && timeout 900 uv run pytest -q tests/test_world.py tests/test_memory.py 2>&1 | tail -1\n' | remote | tee "$TMP/test.out"
grep -q " passed" "$TMP/test.out" && ! grep -q "failed\|error" "$TMP/test.out" || { log "tests failed on the desktop"; exit 1; }
fi

fails=0
while :; do
  log "starting chain (resumes if interrupted)"
  # a chain that survived a dropped session keeps the lock: hold the session until it ends, then start (resume or
  # nothing to do) instead of bouncing off the lock every few minutes
  printf 'cd /home/alwin/homeo && while pgrep -f desktop_phase3_hy_s12.sh >/dev/null; do sleep 60; done; bash scripts/desktop_phase3_hy_s12.sh; echo "chain exit $?"\n' |
    ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=20 desktop "$REMOTE" 2>&1 | grep -v 'screen size is bogus' |
    tee "$TMP/session.out"
  # the chain itself failed (not a dropped session): stop after three failures in a row instead of looping
  if grep -q "chain exit [1-9]" "$TMP/session.out"; then
    fails=$((fails + 1)); log "chain failed ($fails)"
    [ "$fails" -ge 3 ] && { log "three chain failures in a row, stopping; see runs/phase3_hy_s12.log"; exit 1; }
  else
    fails=0
  fi
  sleep 60
  wait_up
  if printf 'grep -q "== S12 done" /home/alwin/homeo/runs/phase3_hy_s12.log && echo DONE\n' | remote | grep -q DONE; then
    log "S12 done"
    printf 'grep "^== \\|^it " /home/alwin/homeo/runs/phase3_hy_s12.log | tail -8\n' | remote
    exit 0
  fi
  [ "$(date +%s)" -ge "$end" ] && { log "time limit reached"; exit 1; }
  log "session ended before the chain was done, restarting in 2 min"
  sleep 120
done
