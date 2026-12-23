#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib-env.sh"

if [[ ${MODE_LOCKED:-0} != 1 ]]; then
  lock_mode
  [[ ! -e $maintenance ]] || { echo "Maintenance active" >&2; exit 1; }
fi
[[ -x $FLARE_BIN && -s $FLARE_TP2_PKG ]] || { echo "Missing binary or TP2 package" >&2; exit 1; }
if leased || [[ -e $pin ]]; then
  echo "TP2 blocked by lease or pin" >&2
  exit 1
fi
[[ ${SKIP_COMFY_IDLE:-0} == 1 ]] || bash "$scripts/comfy-idle.sh" 1800
remote_exec mkdir -p "$FLARE_TP2_PREFIX_CACHE"
ssh_secondary 'if systemctl --user cat comfyui.service >/dev/null 2>&1; then systemctl --user stop comfyui; fi'
if (( ${#secondary_units[@]} )); then remote_exec systemctl --user stop "${secondary_units[@]}"; fi
mkdir -p "$FLARE_TP2_PREFIX_CACHE"
systemctl --user stop flare-prod-proxy
stop_orbit
publisher_flags=()
if [[ -n ${PUBLISHER_KEYS:-} ]]; then
  publisher_flags+=(--publisher-keys "$PUBLISHER_KEYS")
fi
if [[ -n ${PUBLISHER_KEY:-} ]]; then
  publisher_flags+=(--dangerously-approve-key "$PUBLISHER_KEY")
fi
if [[ -n ${PUBLISHER_NS:-} ]]; then
  publisher_flags+=(--dangerously-accept-publisher "$PUBLISHER_NS")
fi
extra_flags=()
if [[ ${FLARE_EMBEDDING_STORAGE:-} == "disk" ]]; then
  extra_flags+=(--embedding-table-storage disk --embedding-table-workers 4 --embedding-table-cache-size 1GiB)
fi
bash "$scripts/mem-settle.sh" 180 95
"$FLARE_BIN" orbit run "$SPARK_PRIMARY_HOST:$FLARE_TP2_PKG" \
  --cluster "$FLARE_CLUSTER_NAME" --transfer-streams "$FLARE_TRANSFER_STREAMS" \
  --name "$FLARE_ORBIT_NAME" --executable "$FLARE_BIN" \
  --host 0.0.0.0 --port "$FLARE_PORT" --served-model-name "$FLARE_SERVED_MODEL" \
  --memory-limit "${FLARE_TP2_MEMORY_LIMIT:-$FLARE_MEMORY_LIMIT}" --kv-cache-limit memory \
  --scheduler-policy "${FLARE_SCHEDULER_POLICY:-throughput}" \
  --max-concurrency "${FLARE_TP2_MAX_CONCURRENCY:-32}" \
  "${extra_flags[@]}" \
  --prefix-cache-disk "$FLARE_TP2_PREFIX_CACHE" --prefix-cache-disk-limit "$PREFIX_CACHE_LIMIT" \
  --prefix-cache-drain-on-shutdown=30s "${publisher_flags[@]}" --detach
start_frontends
echo tp2 > "$mode_file"
if (( ${#primary_units[@]} )); then systemctl --user start "${primary_units[@]}"; fi
notify_event tp2 "${1:-restore}"
