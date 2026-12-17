#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib-env.sh"

(( $# )) || { echo "Usage: $0 command [args...]" >&2; exit 2; }
lock_mode
[[ ! -e $maintenance ]] || { echo "Maintenance active" >&2; exit 1; }
lease=$(mktemp "$STACK_ROOT/.lease-video.XXXXXXXX")
cleanup() {
  local rc=$?
  trap - EXIT
  rm -f -- "$lease"
  exec 8>&-
  lock_mode || exit 1
  if [[ $(current_mode) == tp1 && ! -e $pin && ! -e $maintenance ]] && ! leased; then
    MODE_LOCKED=1 bash "$scripts/serve-tp2.sh" "Video window closed" || {
      echo "TP2 restore failed" >&2
      if (( rc == 0 )); then rc=1; fi
    }
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
mode=$(current_mode)
if [[ $mode != tp1 ]]; then
  MODE_LOCKED=1 bash "$scripts/serve-tp1.sh" "Video window"
  ssh_secondary 'systemctl --user start comfyui'
fi
exec 8>&-
"$@"
