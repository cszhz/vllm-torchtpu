#!/usr/bin/env bash
# One host of the DP16/EP16 decode server on the 2x2x2 slice (ds-d16.yaml): the image's `decode` role
# (dsv41-pd-entrypoint.sh + scripts/dsv41_pd/start_1p1d_epic.sh) turned from single-host DP8 into two-host DP16 the
# way the CI's dsv41_flash_dp16_c768_decode does it (scripts/dsv41_bench/server_steps/run.py, multihost branch):
#   - vLLM native multi-node DP over TPU_MULTIHOST_BACKEND=mp: host 0 has the API (:8300), host 1 runs --headless
#     --data-parallel-start-rank 8, both with --data-parallel-size-local 8 and the same --data-parallel-address;
#   - MoE push kernel (SC_PREPUSH 2, TC_EXCHANGE 1) with the topology preprocess backend;
#   - static EPLB layout dsv41_flash_dp16_c768 instead of the CI's dynamic EPLB.
# Different from the CI: Engram stays on the host (TPU_DEEPSEEK_V41_ENGRAM_HBM=off; "auto" picks "first" at EP16, whose
# KV block alignment fix fcdc202a1 is not in this image and Raiden rejects the KV pool), and the Raiden KV connector
# of the 1P1D decode is kept.
set -euo pipefail
INDEX=${POD_NAME##*-}
HEAD_HOST=${HEAD_HOST:-ds2p2d-d16-0.ds2p2d-d16.default.svc.cluster.local}
if [[ "$INDEX" == 0 ]]; then
  HEAD_IP=$HOST_IP
else
  HEAD_IP=""
  for _ in $(seq 900); do HEAD_IP=$(getent hosts "$HEAD_HOST" | awk '{print $1; exit}'); [[ -n "$HEAD_IP" ]] && break; sleep 2; done
  [[ -n "$HEAD_IP" ]] || { echo "cannot resolve $HEAD_HOST" >&2; exit 1; }
fi
echo "d16 host $INDEX ($HOST_IP), head $HEAD_IP"
# Per-experiment settings (ConfigMap ds2p2d-d16 key d16_env.sh, written by exp_d16.sh), sourced before the defaults
# below so they can override any of them (TPU_EXPERT_PLACEMENT, TPU_MOE_EPLB_*, EPLB_DUMP_DIR, PYTHONPATH, ...).
if [[ -s /launch/d16_env.sh ]]; then echo "d16_env.sh:"; sed 's/^/  /' /launch/d16_env.sh; source /launch/d16_env.sh; fi

export VENV=/opt/venv-epic CODE_DIR=/opt/vllm-torchtpu POD_IP=$HOST_IP
[[ -e /tmp/dsv41-tokenizer ]] || ln -s /opt/dsv41-tokenizer /tmp/dsv41-tokenizer
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT"

# --- the entrypoint's decode defaults ---
export TPU_DSPARK_SAMPLED_DRAFT="${TPU_DSPARK_SAMPLED_DRAFT:-1}" MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
export DECODE_COMPILE_SIZES="${DECODE_COMPILE_SIZES:-[16,48,96,144,192,288,384,2048]}"
export TPU_MOE_V2_INPUT_PIPELINE="${TPU_MOE_V2_INPUT_PIPELINE:-off}" TPU_ENGRAM_GATHER_THREADS="${TPU_ENGRAM_GATHER_THREADS:-6}"

# --- multihost (multihost_lib.sh use_mp_backend + run.py) ---
export MEGASCALE_COORDINATOR_ADDRESS='' MEGASCALE_NUM_SLICES='' MEGASCALE_PORT='' MEGASCALE_SLICE_ID=''
export TPU_PROCESS_ADDRESSES='' TPU_PROCESS_PORT='' TPU_WORKER_HOSTNAMES='' TORCH_TPU_SLICEBUILDER_ADDRESSES=''
export TPU_MULTIHOST_BACKEND=mp TPU_WORKER_ID=$INDEX
export TORCH_TPU_DP_MASTER_ADDR=$HEAD_IP TORCH_TPU_DP_MASTER_PORT=19700 MASTER_ADDR=$HEAD_IP MASTER_PORT=19700
export TORCH_TPU_BASE_PORT=19000
export MOE_FUSED_EP_KERNEL_IMPL=push MOE_FUSED_EP_PUSH_SC_PREPUSH=2 MOE_FUSED_EP_PUSH_TC_EXCHANGE=1
export MOE_FUSED_EP_PREPROCESS_BACKEND=topology LIBTPU_EXTRA="--xla_mosaic_unsafe_allow_multicore_remote_dma=true"
export TPU_EXPERT_PLACEMENT="${TPU_EXPERT_PLACEMENT:-dsv41_flash_dp16_c768}"
export TPU_DEEPSEEK_V41_ENGRAM_HBM="${TPU_DEEPSEEK_V41_ENGRAM_HBM:-off}"
export DP_SIZE=16

if [[ "$INDEX" == 0 ]]; then
  export API_ARGS="--api-server-count ${API_SERVERS:-4}"
  export EXTRA_ARGS="--port 8300 --data-parallel-address $HEAD_IP --data-parallel-rpc-port 19500 ${EXTRA_ARGS:-}"
else
  export API_ARGS="--headless"
  export EXTRA_ARGS="--port 8300 --data-parallel-address $HEAD_IP --data-parallel-rpc-port 19500 --data-parallel-start-rank 8 ${EXTRA_ARGS:-}"
fi

# start_1p1d_epic.sh minus its single-host slice pinning, with a fixed 8 local ranks and the API flags above
S=/tmp/start_d16.sh
sed -e '/^export TPU_PROCESS_BOUNDS=/d' -e '/^export TPU_CHIPS_PER_PROCESS_BOUNDS=/d' -e '/^export TPU_VISIBLE_DEVICES=/d' \
    -e '/^export TPU_WORKER_HOSTNAMES=/d' -e '/^export TPU_WORKER_ID=/d' -e '/^export TPU_TOPOLOGY=/d' \
    -e '/^export TPU_HOST_BOUNDS=/d' \
    -e 's|--data-parallel-size-local "${DP_SIZE:-8}"|--data-parallel-size-local 8|' \
    -e 's|--api-server-count "${API_SERVERS:-4}"|${API_ARGS}|' \
    -e 's|--xla_tpu_dvfs_p_state=${DVFS_P_STATE:-7}"|--xla_tpu_dvfs_p_state=${DVFS_P_STATE:-7} ${LIBTPU_EXTRA}"|' \
    "$CODE_DIR/scripts/dsv41_pd/start_1p1d_epic.sh" > "$S"
# EPLB_HOOK_PATH (eplb_hook/): ahead of src/, whose own sitecustomize.py would shadow the hook's
sed -i 's|^export PYTHONPATH="${CODE_DIR}/src|export PYTHONPATH="${EPLB_HOOK_PATH:+${EPLB_HOOK_PATH}:}${CODE_DIR}/src|' "$S"
for want in 'data-parallel-size-local 8' '${API_ARGS}' '${LIBTPU_EXTRA}' 'EPLB_HOOK_PATH'; do
  grep -qF -- "$want" "$S" || { echo "start_1p1d_epic.sh changed: no '$want' after patching" >&2; exit 1; }
done
if grep -qE '^export (TPU_PROCESS_BOUNDS|TPU_TOPOLOGY|TPU_VISIBLE_DEVICES)=' "$S"; then
  echo "single-host pinning left in $S" >&2; exit 1
fi
env | grep -E '^(TPU_|MOE_|TORCH_TPU|MASTER_)' | sort | sed 's/^/env: /'
if [[ -n "${D16_LOG_DIR:-}" ]]; then   # keep the whole log (kubectl's copy rotates within the hour)
  mkdir -p "$D16_LOG_DIR"; LOG="$D16_LOG_DIR/$POD_NAME-$(date +%m%d-%H%M).log"; echo "log -> $LOG"
  bash "$S" decode 2>&1 | tee -a "$LOG"; exit "${PIPESTATUS[0]}"
fi
exec bash "$S" decode
