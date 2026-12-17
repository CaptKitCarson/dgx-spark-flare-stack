#!/usr/bin/env bash
export STACK_ROOT
STACK_ROOT=$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
STACK_ENV=${STACK_ENV:-$STACK_ROOT/.env}
if [[ -f $STACK_ENV ]]; then
  source "$STACK_ENV"
fi
export STACK_ENV
export SPARK_PRIMARY_HOST="${SPARK_PRIMARY_HOST:-spark-primary}"
export SPARK_SECONDARY_HOST="${SPARK_SECONDARY_HOST:-spark-secondary}"
export SPARK_PRIMARY_LAN_IP="${SPARK_PRIMARY_LAN_IP:-192.168.1.10}"
export SPARK_SECONDARY_LAN_IP="${SPARK_SECONDARY_LAN_IP:-192.168.1.11}"
export SPARK_PRIMARY_ROCE_IP="${SPARK_PRIMARY_ROCE_IP:-10.10.0.1}"
export SPARK_SECONDARY_ROCE_IP="${SPARK_SECONDARY_ROCE_IP:-10.10.0.2}"
export FLARE_CLUSTER_NAME="${FLARE_CLUSTER_NAME:-sparks}"
export FLARE_BASE_DIR="${FLARE_BASE_DIR:-$HOME/flare-stack}"
export FLARE_BIN="${FLARE_BIN:-$FLARE_BASE_DIR/root-v075/flare/flare}"
export FLARE_FALLBACK_BIN="${FLARE_FALLBACK_BIN:-$FLARE_BASE_DIR/root-v074/flare/flare}"
export FLARE_TP2_PKG="${FLARE_TP2_PKG:-$FLARE_BASE_DIR/packages/q4-35b-duo-v075b-tp2.safetensors}"
export FLARE_TP1_PKG="${FLARE_TP1_PKG:-$FLARE_BASE_DIR/packages/q4-35b-duo-v075b-tp1.safetensors}"
export FLARE_TP2_PREFIX_CACHE="${FLARE_TP2_PREFIX_CACHE:-$FLARE_BASE_DIR/prefix-cache-q4-duo-v075b-tp2}"
export FLARE_TP1_PREFIX_CACHE="${FLARE_TP1_PREFIX_CACHE:-$FLARE_BASE_DIR/prefix-cache-q4-duo-v075b-tp1}"
export FLARE_ORBIT_NAME="${FLARE_ORBIT_NAME:-flare-qwen4}"
export FLARE_SERVED_MODEL="${FLARE_SERVED_MODEL:-qwen4-35b-a3b}"
export FLARE_PORT="${FLARE_PORT:-8002}"
export PROXY_PORT="${PROXY_PORT:-8000}"
export WARMIND_PORT="${WARMIND_PORT:-4000}"
export FLARE_MEMORY_LIMIT="${FLARE_MEMORY_LIMIT:-90G}"
export PREFIX_CACHE_LIMIT="${PREFIX_CACHE_LIMIT:-250G}"
export FLARE_TRANSFER_STREAMS="${FLARE_TRANSFER_STREAMS:-1}"
export COMFY_PUBLIC_PORT="${COMFY_PUBLIC_PORT:-8188}"
export COMFY_INTERNAL_PORT="${COMFY_INTERNAL_PORT:-8187}"
export COMFY_PASSIVE_IPS="${COMFY_PASSIVE_IPS:-}"
export EXTRA_PRIMARY_TP2_SERVICES="${EXTRA_PRIMARY_TP2_SERVICES:-}"
export EXTRA_SECONDARY_TP1_SERVICES="${EXTRA_SECONDARY_TP1_SERVICES:-}"
export NOTIFY_CMD="${NOTIFY_CMD:-}"
export HF_TOKEN="${HF_TOKEN:-}"

scripts=$STACK_ROOT/scripts
maintenance=$STACK_ROOT/flare-maintenance
pin=$STACK_ROOT/no-auto-tp2
mode_file=$STACK_ROOT/.sparks-mode
health_url=http://127.0.0.1:$FLARE_PORT/health
read -ra primary_units <<< "$EXTRA_PRIMARY_TP2_SERVICES"
read -ra secondary_units <<< "$EXTRA_SECONDARY_TP1_SERVICES"

notify_event() {
  if [[ -n ${NOTIFY_CMD:-} ]]; then
    "$NOTIFY_CMD" "$@" 8>&- || echo "Notification failed" >&2
  fi
}

ssh_secondary() {
  ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$SPARK_SECONDARY_HOST" "$@"
}

# SSH passes one command string to the remote shell.
remote_exec() {
  local command
  printf -v command '%q ' "$@"
  ssh_secondary "$command"
}

lock_mode() {
  exec 8>"$STACK_ROOT/.sparks-mode.lock"
  flock -w "${1:-600}" 8 || { echo "Mode lock busy" >&2; return 1; }
}

current_mode() {
  if [[ -f $mode_file ]]; then cat "$mode_file"; else echo tp2; fi
}

leased() { compgen -G "$STACK_ROOT/.lease-*" >/dev/null; }
healthy() { curl -fs -m 5 "$health_url" >/dev/null; }

stop_orbit() {
  "$FLARE_BIN" orbit stop "$FLARE_ORBIT_NAME" --cluster "$FLARE_CLUSTER_NAME" || {
    if [[ -x $FLARE_FALLBACK_BIN ]]; then
      "$FLARE_FALLBACK_BIN" orbit stop "$FLARE_ORBIT_NAME" --cluster "$FLARE_CLUSTER_NAME" || true
    fi
  }
}

start_frontends() {
  local deadline=$((SECONDS + 600))
  until healthy; do
    if (( SECONDS >= deadline )); then
      "$FLARE_BIN" orbit status --cluster "$FLARE_CLUSTER_NAME" >&2 || true
      return 1
    fi
    sleep 5
  done
  if systemctl --user cat warmind-gateway.service >/dev/null 2>&1; then
    systemctl --user start warmind-gateway
  fi
  systemctl --user start flare-prod-proxy
}
