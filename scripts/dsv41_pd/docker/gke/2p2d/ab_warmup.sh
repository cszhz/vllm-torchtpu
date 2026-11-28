#!/usr/bin/env bash
# A/B of the P shim's late rank binding (--p-balance) on the AgentX warmup burst, 2P1D behind llmd2.
# Each arm: set the ConfigMap key p_extra_args, restart only the p-shim processes, run AgentX with a 60 s profiling
# phase (the warmup always runs to completion first; --unsafe-override, since the scenario otherwise demands >= 900 s
# and only the warmup is measured here). aiperf's cache-bust marker includes a per-run random
# benchmark_id, so the second arm does not hit the first arm's KV cache.
#   CONC=1024 ARMS="off:'' on:'--p-balance 16'" bash ab_warmup.sh
set -uo pipefail
NS=default; HERE=$(cd "$(dirname "$0")" && pwd); L=$HERE/../llmd
CONC=${CONC:-1024}; T=$(date +%m%d-%H%M)
ready() {   # all containers ready, not being deleted, and on a Ready node (a preempted Spot node leaves stale "ready")
  local j; j=$(kubectl -n $NS get pod "$1" -o json 2>/dev/null) || return 1
  python3 -c 'import json,sys,subprocess
p=json.load(sys.stdin)
if p["metadata"].get("deletionTimestamp") or not p["spec"].get("nodeName"): sys.exit(1)
cs=p["status"].get("containerStatuses") or []
if not cs or not all(c["ready"] for c in cs): sys.exit(1)
n=json.loads(subprocess.run(["kubectl","get","node",p["spec"]["nodeName"],"-o","json"],capture_output=True,text=True).stdout or "{}")
ok=[c for c in n.get("status",{}).get("conditions",[]) if c["type"]=="Ready" and c["status"]=="True"]
sys.exit(0 if ok else 1)' <<<"$j"
}
echo "== waiting for P/D ($(date +%T))"
until ready ds2p2d-p-0 && ready ds2p2d-p-1 && ready ds2p2d-d16-0 && ready ds2p2d-d16-1; do sleep 60; done
echo "READY $(date +%T)"

set_arm() {   # extra args
  kubectl -n $NS create configmap ds2p2d-shim --from-file="$L/dp_rank_shim.py" --from-literal=p_extra_args="$1" \
    --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  for p in ds2p2d-p-0 ds2p2d-p-1; do
    until [[ "$(kubectl -n $NS exec $p -c p-shim -- cat /shim/p_extra_args 2>/dev/null)" == "$1" ]]; do sleep 10; done
    kubectl -n $NS exec $p -c p-shim -- pkill -f "[d]p_rank_shim.py" || true
  done
  sleep 10
  for p in ds2p2d-p-0 ds2p2d-p-1; do echo "  $p: $(kubectl -n $NS logs $p -c p-shim --tail=20 | grep 'dp_rank_shim: ports' | tail -1)"; done
}
run_arm() {   # name
  local out=/zzlfs/temu/results/agentx-c$CONC-warmup-2p1d-$1-$T log=/zzlfs/temu/logs/gke-2p1d-warmup-$1-$T.log
  local p_ips; p_ips=$(for p in ds2p2d-p-0 ds2p2d-p-1; do kubectl -n $NS get pod $p -o jsonpath='{.status.hostIP} '; done)
  local d_ip; d_ip=$(kubectl -n $NS get pod ds2p2d-d16-0 -o jsonpath='{.status.hostIP}')
  kubectl -n $NS exec dsv41-bench -- bash -c "URL=http://llmd2-epp.default.svc.cluster.local:8081 P_IPS='$p_ips' D_IPS='$d_ip' \
    CONC=$CONC DURATION=60 AIPERF_EXTRA=--unsafe-override OUT=$out setsid nohup bash $L/llmd_agentx.sh > $log 2>&1 < /dev/null &"
  echo "  $1 started $(date +%T) -> $out"
  until grep -q "aiperf rc=" "$log" 2>/dev/null; do sleep 30; done
  echo "  $1 done $(date +%T)"
  RESULTS+=("$out")
}
RESULTS=()
eval "set -- ${ARMS:-off:'' on:'--p-balance 16'}"
for arm in "$@"; do
  name=${arm%%:*}; args=${arm#*:}
  echo "== arm $name: p_extra_args='$args'"
  set_arm "$args"
  run_arm "$name"
  for p in ds2p2d-p-0 ds2p2d-p-1; do echo "  $p shim: $(kubectl -n $NS exec $p -c p-shim -- true 2>/dev/null; kubectl -n $NS logs $p -c p-shim --tail=50 | grep 'stats' | tail -1)"; done
  sleep 120   # let the D side drain before the next arm
done
echo "== warmup comparison"
python3 "$HERE/warmup_report.py" "${RESULTS[@]}"
