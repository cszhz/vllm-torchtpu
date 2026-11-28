#!/usr/bin/env bash
# 2P2D on the Spot v7x4 pool behind llm-d (release llmd2): shim ConfigMap, StatefulSets, router, wait, smoke, PD check.
#   bash deploy_2p2d.sh                    # entry: http://llmd2-epp.default.svc.cluster.local:8081
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); NS=default
HELM=${HELM:-$(command -v helm || echo ~/bin/helm)}
CHART=${CHART:-oci://ghcr.io/llm-d/charts/llm-d-router-standalone}; CHART_VERSION=${CHART_VERSION:-v1.0.0}
GAIE_VERSION=${GAIE_VERSION:-v1.6.2}

kubectl -n $NS create configmap ds2p2d-shim --from-file="$HERE/../llmd/dp_rank_shim.py" \
  --from-literal=p_extra_args="${P_SHIM_EXTRA_ARGS:-}" --dry-run=client -o yaml | kubectl apply -f -
kubectl apply --dry-run=server -f "$HERE/ds-2p2d.yaml" >/dev/null || exit 1
kubectl apply -f "$HERE/ds-2p2d.yaml" || exit 1
kubectl apply --server-side -f "https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/$GAIE_VERSION/v1-manifests.yaml" >/dev/null
"$HELM" upgrade --install llmd2 "$CHART" --version "$CHART_VERSION" -n $NS -f "$HERE/router-values-2p2d.yaml" --wait --timeout 5m | grep -E "STATUS|REVISION"

ready() { [[ "$(kubectl -n $NS get pod "$1" -o jsonpath='{.status.containerStatuses[*].ready}' 2>/dev/null | tr ' ' '\n' | grep -c true)" == "$2" ]]; }
echo "== waiting for ds2p2d-p-0/1 (2 containers) and ds2p2d-d-0/1 (3 containers)"
for i in $(seq 900); do
  if ready ds2p2d-p-0 2 && ready ds2p2d-p-1 2 && ready ds2p2d-d-0 3 && ready ds2p2d-d-1 3; then echo "READY $(date +%T)"; break; fi
  (( i % 30 == 1 )) && kubectl -n $NS get pods -l app=ds2p2d -o wide --no-headers | awk '{print "  "$1, $2, $3, $7}'
  sleep 10
done
E_IP=$(kubectl -n $NS get pods -o wide | awk '/llmd2-epp/{print $6}')
sleep 20
echo "== EPP endpoints: $(kubectl -n $NS logs $(kubectl -n $NS get pods -o name | grep llmd2-epp | head -1) -c epp --since=60s 2>&1 | grep -oE '"endpoint":"[^"]+"' | sort -u | wc -l) (expect 32)"
echo "== smoke via llmd2 ($E_IP:8081)"
curl -s -m 300 "http://$E_IP:8081/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v41","messages":[{"role":"user","content":"What is the capital of France? One word."}],"max_tokens":16,"temperature":0}' | head -c 300; echo
D_IP=$(kubectl -n $NS get pod ds2p2d-d-0 -o jsonpath='{.status.hostIP}')
echo "== PD logprob check via llmd2 (direct reference: ds2p2d-d-0 $D_IP:8300)"
kubectl -n $NS exec ds2p2d-p-0 -c p-shim -- bash -c "mkdir -p /zzlfs/temu && ln -sfn /opt/vllm-torchtpu /zzlfs/temu/vllm-torchtpu &&
  python -I /opt/vllm-torchtpu/scripts/dsv41_pd/pd_logprob_check.py --proxy http://$E_IP:8081 --direct http://$D_IP:8300 \
    --tokens 3000 20000 100000 --offset 1000000" 2>&1 | tail -6 | cut -c1-190
