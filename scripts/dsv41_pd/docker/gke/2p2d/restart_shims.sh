#!/usr/bin/env bash
# Restart only the shims of the 2P1D (P: the p-shim loop; D: d-shim is the container's PID 1, killed from the node)
# after shim_configmap.sh, once the ConfigMap volume shows the new content. vLLM keeps running.
set -uo pipefail
NS=default
want=$(kubectl -n $NS get cm ds2p2d-shim -o jsonpath='{.data.extra_args\.ds2p2d-d16-0}')
until [[ "$(kubectl -n $NS exec ds2p2d-d16-0 -c d-shim -- cat /shim/extra_args.ds2p2d-d16-0 2>/dev/null)" == "$want" ]]; do sleep 10; done
for n in $(kubectl -n $NS get pod ds2p2d-d16-0 ds2p2d-d16-1 -o jsonpath='{range .items[*]}{.spec.nodeName}{" "}{end}'); do
  kubectl debug node/"$n" --image=ubuntu:24.04 --profile=sysadmin -q -- bash -c \
    "sleep 2; ps -eo pid=,comm=,args= | awk '\$2 ~ /^python/ && /base-port 8310/ {print \$1}' | xargs -r kill -9; sleep 3" >/dev/null 2>&1 &
done; wait
for p in ds2p2d-p-0 ds2p2d-p-1; do kubectl -n $NS exec $p -c p-shim -- pkill -f "[d]p_rank_shim.py"; done
sleep 20
kubectl -n $NS get pods --no-headers | awk '/node-debugger/{print $1}' | xargs -r kubectl -n $NS delete pod --wait=false >/dev/null
for p in ds2p2d-d16-0 ds2p2d-d16-1; do echo "  $p: $(kubectl -n $NS logs $p -c d-shim --tail=5 | grep 'dp_rank_shim: ports' | tail -1)"; done
for p in ds2p2d-p-0 ds2p2d-p-1; do echo "  $p: $(kubectl -n $NS logs $p -c p-shim --tail=5 | grep 'dp_rank_shim: ports' | tail -1)"; done
