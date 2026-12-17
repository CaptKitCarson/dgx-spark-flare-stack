#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib-env.sh"

cmd=${1:-status}
reason=${2:-manual}

can_return() {
  if [[ $(current_mode) != tp1 ]]; then echo "NO (not in tp1)"
  elif [[ -e $maintenance ]]; then echo "NO (maintenance)"
  elif [[ -e $pin ]]; then echo "NO (pinned)"
  elif leased; then echo "NO (lease active)"
  elif systemctl --user is-active -q sparks-tp1-boot.service; then echo "NO (tp1 boot in progress)"
  elif [[ ! -s $FLARE_TP2_PKG ]]; then echo "NO (missing TP2 package)"
  else echo YES
  fi
}

case $cmd in
  status)
    echo "Mode: $(current_mode)"
    healthy && echo "Flare healthy" || echo "Flare down"
    [[ ! -e $maintenance ]] || echo "Maintenance active"
    [[ ! -e $pin ]] || echo "Pinned"
    compgen -G "$STACK_ROOT/.lease-*" || true
    "$FLARE_BIN" orbit status --cluster "$FLARE_CLUSTER_NAME" || true
    systemctl --user is-active flare-prod-proxy flare-autorestart || true
    free -g
    ssh_secondary 'systemctl --user is-active comfyui-auto-proxy comfyui; free -g'
    exit 0 ;;
  can-auto-tp2)
    lock_mode 0 2>/dev/null || { echo "NO (switch in progress)"; exit 0; }
    can_return
    exit 0 ;;
  tp1|tp1-fast|tp2|pin|unpin) ;;
  *) echo "Usage: $0 {status|tp2|tp1|tp1-fast|pin|unpin|can-auto-tp2} [reason]" >&2; exit 2 ;;
esac

lock_mode
case $cmd in
  pin) echo "$reason" > "$pin"; exit 0 ;;
  unpin) rm -f "$pin"; exit 0 ;;
esac
[[ ! -e $maintenance ]] || { echo "Maintenance active" >&2; exit 1; }
export MODE_LOCKED=1
case $cmd in
  tp1)
    bash "$scripts/serve-tp1.sh" "$reason"
    ssh_secondary 'systemctl --user start comfyui' ;;
  tp2) bash "$scripts/serve-tp2.sh" "$reason" ;;
  tp1-fast)
    if [[ $(current_mode) != tp1 ]] || ! healthy; then
      [[ -s $FLARE_TP1_PKG && -x $FLARE_BIN ]] || exit 1
      systemctl --user stop flare-prod-proxy
      stop_orbit
      if healthy; then echo "Flare still active" >&2; exit 1; fi
      # Reserve the secondary while the transient unit waits for this lock.
      echo tp1 > "$mode_file"
      if ! systemctl --user is-active -q sparks-tp1-boot.service; then
        systemd-run --user --quiet --collect --unit=sparks-tp1-boot \
          --setenv="STACK_ENV=$STACK_ENV" /bin/bash "$scripts/serve-tp1.sh" "$reason"
      fi
    fi
    ssh_secondary 'systemctl --user start comfyui'
    until ssh_secondary "curl -fs -m 2 http://127.0.0.1:$COMFY_INTERNAL_PORT/system_stats >/dev/null"; do
      (( SECONDS < 60 )) || exit 1
      sleep 2
    done ;;
esac
