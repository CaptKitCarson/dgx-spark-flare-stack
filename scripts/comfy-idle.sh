#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib-env.sh"

# During recovery there is no healthy Flare deployment to drain.
healthy || exit 0
deadline=$((SECONDS + ${1:-1800}))
while :; do
  queue=$(curl -fs -m 5 "http://$SPARK_SECONDARY_LAN_IP:$COMFY_PUBLIC_PORT/_proxy/queue" ||
    ssh_secondary "curl -fs -m 3 http://127.0.0.1:$COMFY_INTERNAL_PORT/queue") ||
    { echo "Cannot verify secondary queue" >&2; exit 1; }
  if jq -e '.queue_running == [] and .queue_pending == []' <<< "$queue" >/dev/null; then exit 0; fi
  if (( SECONDS >= deadline )); then echo "ComfyUI still busy" >&2; exit 1; fi
  sleep 15
done
