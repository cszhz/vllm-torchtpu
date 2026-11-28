#!/usr/bin/env bash
# AgentX through the llm-d router (Envoy :8081), same aiperf flags as the dsv41-pd image's `bench` role
# (VM result from the image: 8.98 req/s at c512 3600 s). Runs inside dsv41-bench; scrapes P :8100 and D :8300.
#   P_IP=.. D_IP=.. CONC=512 DURATION=3600 bash llmd_agentx.sh
#   multi-pod (2P2D): P_IPS="ip ip" D_IPS="ip ip" URL=http://llmd2-epp.default.svc.cluster.local:8081 ...
#   AIPERF_EXTRA: appended to the aiperf command (e.g. --unsafe-override for a warmup-only run with DURATION < 900)
set -uo pipefail
URL=${URL:-http://llmd-epp.default.svc.cluster.local:8081}
CONC=${CONC:-512}; DURATION=${DURATION:-3600}; T=$(date +%m%d-%H%M)
OUT=${OUT:-/zzlfs/temu/results/agentx-c$CONC-gke-llmd-dp-$T}; mkdir -p "$OUT/metrics"
P_IPS=${P_IPS:-${P_IP:-}}; D_IPS=${D_IPS:-${D_IP:-}}
echo "url=$URL p=[$P_IPS]:8100 d=[$D_IPS]:8300 conc=$CONC duration=$DURATION" > "$OUT/config.txt"
export HF_HOME=/zzlfs/temu/hf-cache AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800
# one file per role and sample: the pods' metrics concatenated (counters then sum across pods)
( while true; do ts=$(date +%s)
    for ip in $P_IPS; do curl -s --max-time 10 "$ip:8100/metrics"; done > "$OUT/metrics/p-$ts.prom"
    for ip in $D_IPS; do curl -s --max-time 10 "$ip:8300/metrics"; done > "$OUT/metrics/d-$ts.prom"
    sleep 30; done ) & SCR=$!; trap 'kill $SCR 2>/dev/null' EXIT
echo "aiperf c$CONC ${DURATION}s -> $OUT"
cd "$OUT" && /zzlfs/temu/.venv-aiperf/bin/aiperf profile --scenario inferencex-agentx-mvp --url "$URL" --model deepseek-v41 \
  --tokenizer /zzlfs/temu/tools/dsv41-tokenizer --public-dataset semianalysis_cc_traces_weka_062126 --endpoint-type chat \
  --concurrency "$CONC" --benchmark-duration "$DURATION" --random-seed 2026110501 --use-server-token-count --streaming \
  --extra-inputs ignore_eos:true --cache-bust first_turn_prefix --system-idle-gap-cap-seconds 10 \
  --trajectory-start-min-ratio 0.0 --trajectory-start-max-ratio 1.0 --ui simple --output-artifact-dir "$OUT/artifacts" ${AIPERF_EXTRA:-} > "$OUT/aiperf.log" 2>&1
echo "aiperf rc=$? out=$OUT"
