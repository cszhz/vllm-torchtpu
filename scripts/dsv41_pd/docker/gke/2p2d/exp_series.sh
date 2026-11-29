#!/usr/bin/env bash
# The D-side EPLB series on the 2P1D, unattended, with validation and retries (Spot P preemptions abort AgentX runs):
#   E1b  Dynamic EPLB with the clean-step gate at 0.1 (exp_d16.sh dyn-eplb-relaxed; started separately)
#   E1c  the same plus the whole run's cumulative expert loads (EPLB_DUMP_EVERY): Dynamic EPLB itself solves from ~3 s
#        of windows and freezes, too little for a static layout; also a second measurement of E1b
#   E2   static layout solved from E1c's loads (solve_agentx_layout.py), exp_d16.sh agentx-layout
# A run counts when aiperf exits 0 with < 0.5% errors; otherwise wait for P/D to be ready again and re-run the bench
# (check_2p1d.sh: smoke, PD logprob, AgentX c1024 3600 s), D untouched, up to RETRIES times.
#   bash exp_series.sh
set -uo pipefail
NS=default; HERE=$(cd "$(dirname "$0")" && pwd); RETRIES=${RETRIES:-6}
SUM=/zzlfs/temu/results/eplb-series-$(date +%m%d-%H%M).txt
DUMP=/zzlfs/temu/gke-dsv41-cache/eplb-dump
LAYOUT=dsv41_flash_dp16_agentx_c1024
log() { echo "[$(date +%T)] $*" | tee -a "$SUM"; }

valid() {   # result dir -> 0 when the run is usable
  python3 - "$1" <<'EOF'
import json, sys
d = sys.argv[1]
try:
    j = json.load(open(f"{d}/artifacts/profile_export_aiperf.json"))
except Exception as e:
    print(f"  no aiperf summary ({e})"); sys.exit(1)
err = (j.get("request_error_rate") or {}).get("avg", 100.0)
n = (j.get("request_count") or {}).get("avg", 0)
print(f"  aiperf: {n:.0f} requests, error rate {err:.2f}%")
sys.exit(0 if err < 0.5 and n > 30000 else 1)
EOF
}
latest_out() { ls -td /zzlfs/temu/results/agentx-c1024-gke-2p1d-d16-llmd-* | head -1; }
new_out() {   # the newest result dir if it is newer than $1, else "" (the round never started a run)
  local o; o=$(latest_out); [[ "$o" != "$1" ]] && echo "$o"; true; }
bench() {   # one check + AgentX run; echoes the result dir
  local cl=/zzlfs/temu/logs/gke-2p1d-check-$1-$(date +%m%d-%H%M).log
  CONC=1024 DURATION=3600 BENCH=1 bash "$HERE/check_2p1d.sh" > "$cl" 2>&1
  grep -q "BENCH STARTED" "$cl" || { tail -3 "$cl" >&2; return 1; }
  local out bl; out=$(grep -oE "out=[^ ]+" "$cl" | head -1 | cut -d= -f2); bl=$(grep -oE "log=[^ ]+" "$cl" | head -1 | cut -d= -f2)
  until grep -q "aiperf rc=" "$bl" 2>/dev/null; do sleep 60; done
  echo "$out"
}
until_valid() {   # name, first result dir (or "")
  local name=$1 out=$2 i
  for i in $(seq 0 "$RETRIES"); do
    if [[ -n "$out" ]] && valid "$out" | tee -a "$SUM"; then
      log "$name valid: $(python3 /tmp/agx_report.py "$out" | tail -1)"
      log "  $(python3 "$HERE/warmup_report.py" "$out" | head -1)"
      RESULT[$name]=$out; return 0
    fi
    log "$name: run ${out:-<none>} not usable; waiting for P/D and re-running (retry $((i + 1))/$RETRIES)"
    out=$(bench "$name") || out=""
  done
  log "$name: no usable run after $RETRIES retries"; return 1
}
relayouts() {
  for p in ds2p2d-d16-0 ds2p2d-d16-1; do
    local f; f=$(ls -t $DUMP/logs/$p-*.log 2>/dev/null | head -1)
    [[ -n "$f" ]] && log "  $p relayouts: $(grep -ac 'expert relayout | step .*solved' "$f") solved," \
      "$(grep -ac 'expert relayout | confirmed' "$f") confirmed, $(grep -ac 'clears the' "$f") below the gain gate," \
      "$(grep -ac 'entering decode' "$f") decode-window starts"
  done
}
declare -A RESULT

if [[ -z "${SKIP_E1B:-}" ]]; then
log "== E1b (Dynamic EPLB, CLEAN_FILL 0.1): waiting for exp_d16.sh dyn-eplb-relaxed"
while pgrep -f "[e]xp_d16.sh dyn-eplb-relaxed" >/dev/null; do sleep 60; done
until_valid E1b "$(latest_out)" || exit 1
relayouts
log "  windows dumped: $(ls $DUMP/dynamic-relaxed/*.pkl 2>/dev/null | wc -l) files, largest $(ls -S $DUMP/dynamic-relaxed/*.pkl 2>/dev/null | head -1 | xargs -r du -h | cut -f1)"
fi

log "== E1c (E1b + whole-run load collection): exp_d16.sh dyn-eplb-collect"
before=$(latest_out)
bash "$HERE/exp_d16.sh" dyn-eplb-collect "$HERE/envs/dynamic_eplb_collect.env" > /zzlfs/temu/logs/exp-dyn-eplb-collect-$(date +%m%d-%H%M).log 2>&1
until_valid E1c "$(new_out "$before")" || exit 1
relayouts
log "  cumulative records: $(ls $DUMP/dynamic-collect2/*.cum.pkl 2>/dev/null | xargs -r du -h | tr '\n' ' ')"

log "== E2: solve $LAYOUT from E1c's whole-run loads"
C="kubectl -n $NS exec -i ds2p2d-d16-0 -c decode --"
$C bash -c 'cat > /tmp/solve_agentx_layout.py' < "$HERE/solve_agentx_layout.py"
$C /opt/venv-epic/bin/python -u /tmp/solve_agentx_layout.py --dump /dump/dynamic-collect2 \
  --out /dump/layouts/$LAYOUT.json 2>&1 | grep -vE "Warning|warn\(|tcmalloc" | tee -a "$SUM" | grep -E "windows|placed|overall|draft [0-9]:|check_layout"
[[ -s $DUMP/layouts/$LAYOUT.json ]] || { log "E2: no layout solved"; exit 1; }
cat > "$HERE/envs/agentx_layout.env" <<EOF
# static layout solved from the whole AgentX c1024 run's expert loads (E1c dump, solve_agentx_layout.py), no Dynamic EPLB
export TPU_EXPERT_PLACEMENT=/dump/layouts/$LAYOUT.json D16_LOG_DIR=/dump/logs
EOF
cp "$DUMP/layouts/$LAYOUT.json" "$HERE/../../../../../src/vllm_torchtpu/expert_placements/$LAYOUT.json" 2>/dev/null || true
log "== E2: exp_d16.sh agentx-layout"
before=$(latest_out)
bash "$HERE/exp_d16.sh" agentx-layout "$HERE/envs/agentx_layout.env" > /zzlfs/temu/logs/exp-agentx-layout-$(date +%m%d-%H%M).log 2>&1
grep -E "applied:|Expert layout applied" -A0 /zzlfs/temu/logs/exp-agentx-layout-*.log | tail -2 | tee -a "$SUM"
until_valid E2 "$(new_out "$before")"

log "== summary (AgentX c1024 3600 s, 2P1D, bounded D routing, P --p-balance 16)"
log "E0 static c768 (1128-1808): $(python3 /tmp/agx_report.py /zzlfs/temu/results/agentx-c1024-gke-2p1d-d16-llmd-1128-1808 | tail -1)"
log "E1 dynamic, CI gate (1129-0235): $(python3 /tmp/agx_report.py /zzlfs/temu/results/agentx-c1024-gke-2p1d-d16-llmd-1129-0235 | tail -1)"
for k in E1b E1c E2; do [[ -n "${RESULT[$k]:-}" ]] && log "$k (${RESULT[$k]##*-llmd-}): $(python3 /tmp/agx_report.py "${RESULT[$k]}" | tail -1)"; done
log "summary -> $SUM"
