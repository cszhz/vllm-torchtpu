#!/usr/bin/env bash
# 2P1D = ds2p2d-p (2 x 4-chip Spot P, ds-2p2d.yaml with ds2p2d-d scaled to 0) + ds2p2d-d16 (one DP16/EP16 D on the
# 2x2x2 slice, ds-d16.yaml), behind llmd2. Waits for both, checks the EPP endpoints, smoke, PD logprob, then (BENCH=1)
# starts AgentX in dsv41-bench.
#   CONC=1024 DURATION=3600 BENCH=1 bash check_2p1d.sh
set -uo pipefail
NS=default; HERE=$(cd "$(dirname "$0")" && pwd)
CONC=${CONC:-1024}; DURATION=${DURATION:-3600}; BENCH=${BENCH:-0}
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
echo "== waiting for ds2p2d-p-0/1 and ds2p2d-d16-0/1 ($(date +%T))"
until ready ds2p2d-p-0 && ready ds2p2d-p-1 && ready ds2p2d-d16-0 && ready ds2p2d-d16-1; do sleep 60; done
echo "READY $(date +%T)"
sleep 30
E=$(kubectl -n $NS get pods -o name | grep llmd2-epp | head -1)
# The EPP's request logs carry no endpoint list; count the InferencePool's ready pods (8 target ports, one per rank, each).
EP_PODS=$(kubectl -n $NS get endpointslices -l kubernetes.io/service-name=llmd2-epp-model-servers \
  -o jsonpath='{range .items[*].endpoints[?(@.conditions.ready==true)]}{.targetRef.name}{"\n"}{end}' | sort -u)
echo "EPP endpoints: $(( $(grep -c . <<<"$EP_PODS") * 8 )) (expect 32: 2 P x 8 + 2 D hosts x 8): $(echo $EP_PODS)"
E_IP=$(kubectl -n $NS get pods -o wide | awk '/llmd2-epp/{print $6}')
echo "== smoke via llmd2 ($E_IP:8081)"
curl -s -m 300 "http://$E_IP:8081/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v41","messages":[{"role":"user","content":"What is the capital of France? One word."}],"max_tokens":16,"temperature":0}' | head -c 300; echo
D_IP=$(kubectl -n $NS get pod ds2p2d-d16-0 -o jsonpath='{.status.hostIP}')
echo "== PD logprob check via llmd2 (direct reference: ds2p2d-d16-0 $D_IP:8300)"
LP=$(kubectl -n $NS exec ds2p2d-p-0 -c p-shim -- bash -c "mkdir -p /zzlfs/temu && ln -sfn /opt/vllm-torchtpu /zzlfs/temu/vllm-torchtpu &&
  python -I /opt/vllm-torchtpu/scripts/dsv41_pd/pd_logprob_check.py --proxy http://$E_IP:8081 --direct http://$D_IP:8300 \
    --tokens 3000 20000 100000 --offset 1000000" 2>&1 | tail -6 | cut -c1-190)
echo "$LP"
[[ "$BENCH" == 1 ]] || exit 0
if ! grep -qE "pd .*max\|dlogprob\|" <<<"$LP" || grep -qiE "nan|error|Traceback" <<<"$LP"; then
  echo "NOT STARTING BENCH: PD logprob check did not pass"; exit 1
fi
P_IPS=$(for p in ds2p2d-p-0 ds2p2d-p-1; do kubectl -n $NS get pod $p -o jsonpath='{.status.hostIP} '; done)
T=$(date +%m%d-%H%M); OUT=/zzlfs/temu/results/agentx-c$CONC-gke-2p1d-d16-llmd-$T; BL=/zzlfs/temu/logs/gke-2p1d-agentx-$T.log
kubectl -n $NS exec dsv41-bench -- bash -c "URL=http://llmd2-epp.default.svc.cluster.local:8081 P_IPS='$P_IPS' D_IPS='$D_IP' \
  CONC=$CONC DURATION=$DURATION OUT=$OUT setsid nohup bash $HERE/../llmd/llmd_agentx.sh > $BL 2>&1 < /dev/null &"
echo "BENCH STARTED $(date +%T) out=$OUT log=$BL p=[$P_IPS] d=[$D_IP]"
