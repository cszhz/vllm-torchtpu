#!/usr/bin/env bash
# ConfigMap ds2p2d-shim, the one place it is written (deploy_2p2d.sh, ab_warmup.sh): the shim plus its per-pod arguments.
#   p_extra_args                appended by the P pods' p-shim loop (ds-2p2d.yaml), e.g. "--p-balance 16"
#   extra_args.ds2p2d-d16-0/1   read by dp_rank_shim.py itself via $POD_NAME (ds-d16.yaml): host 0 routes over all 16
#                               D ranks, host 1 relays its completion requests to host 0's shim
#   D_ROUTER_ARGS               extra D router args on host 0 (default "--decode-policy bounded"; "" = the toy rule)
#   P_SHIM_EXTRA_ARGS="--p-balance 16" D_ROUTER_ARGS="--decode-policy bounded" bash shim_configmap.sh
# Running shims pick changes up only when restarted (the volume updates within ~1 min).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
kubectl -n default create configmap ds2p2d-shim --from-file="$HERE/../llmd/dp_rank_shim.py" \
  --from-literal=p_extra_args="${P_SHIM_EXTRA_ARGS---p-balance 16}" \
  --from-literal=extra_args.ds2p2d-d16-0="--decode-router-ranks 16 ${D_ROUTER_ARGS---decode-policy bounded}" \
  --from-literal=extra_args.ds2p2d-d16-1="--decode-relay http://ds2p2d-d16-0.ds2p2d-d16.default.svc.cluster.local:8310" \
  --dry-run=client -o yaml | kubectl apply -f -
