#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib-env.sh"

mkdir -p "$STACK_ROOT/logs"
history_file=$STACK_ROOT/logs/flare-autorestart.history
touch "$history_file"
fails=0
while sleep 30; do
  if [[ -e $maintenance ]] || ! lock_mode 0 2>/dev/null; then fails=0; exec 8>&-; continue; fi
  if [[ -e $maintenance ]] || healthy; then
    fails=0
  else
    fails=$((fails + 1))
    echo "Flare health failure $fails/4"
  fi
  if (( fails >= 4 )); then
    fails=0
    now=$(date +%s)
    recent=$(awk -v cutoff="$((now - 3600))" '$1 > cutoff {n++} END {print n+0}' "$history_file")
    if (( recent >= 3 )); then
      (set -C; echo "Three restarts in one hour" > "$maintenance") || true
      notify_event paused "Restart limit reached"
    elif [[ ! -e $maintenance ]]; then
      target=tp2
      if leased || [[ -e $pin || $(current_mode) == tp1 ]]; then target=tp1; fi
      echo "$now" >> "$history_file"
      notify_event restarting "$target"
      MODE_LOCKED=1 bash "$scripts/serve-$target.sh" watchdog || notify_event failed "$target"
    fi
  fi
  exec 8>&-
done
