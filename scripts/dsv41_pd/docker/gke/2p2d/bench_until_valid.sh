#!/usr/bin/env bash
# Run AgentX on the 2P1D as it is (check_2p1d.sh: wait for P/D, smoke, PD logprob, c1024 3600 s) until one run is
# clean, and print its summary. Clean = aiperf rc 0, < 0.5% errors, > 30k requests, and no P/D pod re-created or
# restarted during the run: a Spot P lost mid-run does not always show up as errors (the EPP sends everything to the
# other P), but it bends the numbers.
#   bash bench_until_valid.sh <label> [retries]
set -uo pipefail
NAME=${1:?label}; RETRIES=${2:-8}; NS=default; HERE=$(cd "$(dirname "$0")" && pwd)
LOG=/zzlfs/temu/results/bench-$NAME-$(date +%m%d-%H%M).txt
PODS="ds2p2d-p-0 ds2p2d-p-1 ds2p2d-d16-0 ds2p2d-d16-1"
log() { echo "[$(date +%T)] $*" | tee -a "$LOG"; }
fingerprint() {   # uid + total restarts per pod
  for p in $PODS; do kubectl -n $NS get pod "$p" -o jsonpath='{.metadata.uid}:{range .status.containerStatuses[*]}{.restartCount}+{end} ' 2>/dev/null || echo -n "missing "; done
}
for i in $(seq 1 "$RETRIES"); do
  cl=/zzlfs/temu/logs/gke-2p1d-check-$NAME-$(date +%m%d-%H%M).log
  CONC=${CONC:-1024} DURATION=${DURATION:-3600} BENCH=1 bash "$HERE/check_2p1d.sh" > "$cl" 2>&1
  if ! grep -q "BENCH STARTED" "$cl"; then log "attempt $i: bench not started ($(tail -1 "$cl")); retrying in 5 min"; sleep 300; continue; fi
  before=$(fingerprint)
  out=$(grep -oE "out=[^ ]+" "$cl" | head -1 | cut -d= -f2); bl=$(grep -oE "log=[^ ]+" "$cl" | head -1 | cut -d= -f2)
  log "attempt $i: running -> $out"
  until grep -q "aiperf rc=" "$bl" 2>/dev/null; do
    sleep 60
    if [[ "$(fingerprint)" != "$before" ]]; then   # lost a pod: stop now instead of finishing a useless hour
      log "attempt $i: a P/D pod was re-created or restarted mid-run; aborting this run"
      kubectl -n $NS exec dsv41-bench -- pkill -f "[a]iperf profile" >/dev/null 2>&1
      until grep -q "aiperf rc=" "$bl" 2>/dev/null; do sleep 10; done
      continue 2
    fi
  done
  after=$(fingerprint)
  ok=$(python3 - "$out" <<'EOF'
import json, sys
try:
    j = json.load(open(f"{sys.argv[1]}/artifacts/profile_export_aiperf.json"))
    err = (j.get("request_error_rate") or {}).get("avg", 100.0); n = (j.get("request_count") or {}).get("avg", 0)
    print(f"{n:.0f} requests, {err:.2f}% errors", "OK" if err < 0.5 and n > 30000 else "BAD")
except Exception as e:
    print(f"no summary ({e}) BAD")
EOF
)
  if [[ "$ok" == *OK && "$before" == "$after" ]]; then
    log "attempt $i: clean ($ok)"
    log "RESULT $NAME: $(python3 /zzlfs/tmp/claude-state/tools/agx_report.py "$out" | tail -1)"
    log "  $(python3 "$HERE/warmup_report.py" "$out" | head -1)"
    echo "$out" > "$LOG.out"
    exit 0
  fi
  log "attempt $i: not clean ($ok; pods $([[ "$before" == "$after" ]] && echo unchanged || echo changed)); retrying"
done
log "no clean run after $RETRIES attempts"; exit 1
