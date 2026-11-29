#!/usr/bin/env bash
# One D-side experiment on the 2P1D: give the DP16/EP16 D (ds-d16.yaml) a d16_env.sh, re-create it, keep its full
# startup logs (they rotate away within the hour), show what it applied, then smoke + PD logprob + AgentX
# (check_2p1d.sh) and summarize.
#   bash exp_d16.sh <name> <env file>      e.g.  exp_d16.sh dyn-eplb envs/dynamic_eplb.env
# Routing (shims) is whatever ConfigMap ds2p2d-shim holds; P is not touched.
set -uo pipefail
NAME=${1:?name}; ENVF=${2:?env file}; NS=default; HERE=$(cd "$(dirname "$0")" && pwd)
T=$(date +%m%d-%H%M); LOGD=/zzlfs/temu/logs/d16-$NAME-$T; mkdir -p "$LOGD"
echo "== $NAME: $(date +%T), env:"; sed 's/^/  /' "$ENVF"

kubectl -n $NS create configmap ds2p2d-eplb-hook --from-file="$HERE/eplb_hook/sitecustomize.py" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
kubectl -n $NS create configmap ds2p2d-d16 --from-file="$HERE/d16_launch.sh" --from-file=d16_env.sh="$ENVF" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
kubectl apply --dry-run=server -f "$HERE/ds-d16.yaml" >/dev/null || { echo "dry-run failed"; exit 1; }
kubectl apply -f "$HERE/ds-d16.yaml" >/dev/null
old0=$(kubectl -n $NS get pod ds2p2d-d16-0 -o jsonpath='{.metadata.uid}' 2>/dev/null)
kubectl -n $NS delete pod ds2p2d-d16-0 ds2p2d-d16-1 --wait=true --timeout=300s >/dev/null 2>&1
for p in ds2p2d-d16-0 ds2p2d-d16-1; do
  until [[ "$(kubectl -n $NS get pod $p -o jsonpath='{.status.containerStatuses[?(@.name=="decode")].state.running.startedAt}' 2>/dev/null)" != "" ]]; do sleep 5; done
  kubectl -n $NS logs -f $p -c decode > "$LOGD/$p.log" 2>&1 &
done
echo "  D pods running $(date +%T) (old uid $old0), logs -> $LOGD"
ok() { kubectl -n $NS get pod "$1" -o jsonpath='{range .status.containerStatuses[*]}{.ready}{" "}{end}' | grep -vq false; }
until ok ds2p2d-d16-0 && ok ds2p2d-d16-1; do
  if grep -qE "Traceback|Error: |RuntimeError|ValueError" "$LOGD/ds2p2d-d16-0.log" 2>/dev/null && \
     ! kubectl -n $NS get pod ds2p2d-d16-0 -o jsonpath='{.status.containerStatuses[?(@.name=="decode")].state.running}' | grep -q started; then
    echo "  D failed to start:"; grep -E "Traceback|Error" "$LOGD/ds2p2d-d16-0.log" | tail -5; exit 1
  fi
  sleep 60
done
echo "  D ready $(date +%T)"
for p in ds2p2d-d16-0 ds2p2d-d16-1; do
  echo "  $p applied:"
  grep -aE "Expert layout applied|expert relayout policy|eplb dump: patched|d16_env.sh|log ->" "$LOGD/$p.log" \
    | sed -E 's/^\([A-Za-z_0-9]+ pid=[0-9]+\) //; s/^.*(Expert layout applied|expert relayout policy|eplb dump)/\1/' \
    | cut -c1-200 | sort | uniq -c | sed 's/^/    /' | head -8
done
CONC=${CONC:-1024} DURATION=${DURATION:-3600} BENCH=1 bash "$HERE/check_2p1d.sh" | tee "$LOGD/check.log" | grep -E "READY|BENCH|NOT"
grep -q "BENCH STARTED" "$LOGD/check.log" || exit 1
OUT=$(grep -oE "out=[^ ]+" "$LOGD/check.log" | head -1 | cut -d= -f2); BL=$(grep -oE "log=[^ ]+" "$LOGD/check.log" | head -1 | cut -d= -f2)
until grep -q "aiperf rc=" "$BL" 2>/dev/null; do sleep 60; done
echo "== $NAME done $(date +%T): $(tail -1 "$BL")"
python3 /tmp/agx_report.py "$OUT" 2>&1 | tail -1
python3 "$HERE/warmup_report.py" "$OUT" | head -1
# the full logs are on NFS when the env sets D16_LOG_DIR=/dump/logs (kubectl logs -f above drops out after a while)
for p in ds2p2d-d16-0 ds2p2d-d16-1; do
  F=$(ls -t /zzlfs/temu/gke-dsv41-cache/eplb-dump/logs/$p-*.log 2>/dev/null | head -1); F=${F:-$LOGD/$p.log}
  echo "  $p ($F) relayouts: $(grep -ac 'expert relayout | step .*solved' "$F") solved, $(grep -ac 'expert relayout | confirmed' "$F") confirmed, $(grep -ac 'clears the' "$F") below the gain gate; dump: $(grep -ac 'eplb dump: patched' "$F") patched"
done
ls -la /zzlfs/temu/gke-dsv41-cache/eplb-dump/*/ 2>/dev/null | head -5
kill %1 %2 2>/dev/null
