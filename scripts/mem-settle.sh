#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib-env.sh"

# The third argument "primary" leaves secondary workloads alone.
deadline=$((SECONDS + ${1:-180}))
need=${2:-95}
while :; do
  primary=$(LC_ALL=C free -g | awk '/^Mem:/{print $7}')
  secondary=unused
  if [[ ${3:-both} != primary ]]; then
    secondary=$(ssh_secondary 'LC_ALL=C free -g' | awk '/^Mem:/{print $7}')
  fi
  if [[ ${primary:-0} -ge $need && ( $secondary == unused || ${secondary:-0} -ge $need ) ]]; then break; fi
  if (( SECONDS >= deadline )); then
    echo "Memory still below $need GiB, continuing after timeout" >&2
    break
  fi
  sleep 5
done
echo "Available GiB after ${SECONDS}s: primary=$primary secondary=$secondary"
