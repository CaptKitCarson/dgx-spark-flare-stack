#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib-env.sh"

# Flare v0.7.5, recipes-v075 (ba577682 — bit-exact b12x GB10 prefill), SM121. Stage inputs under
# FLARE_BASE_DIR at identical paths on both hosts. Use 4 compile workers on TP1.
base=$FLARE_BASE_DIR
src=${SRC:-$base/recipes-v075}
image=${PREP_IMAGE:-flare-prep:duo}
checkpoint=${CKPT:-$base/checkpoints/Qwen4-35B-A3B-NVFP4-Hybrid}
rdv=$SPARK_PRIMARY_ROCE_IP:${RDV_PORT:-29633}
cache=$base/cache
logs=$base/logs
flags=(--gpus 0 --max-concurrency 16 --image-concurrency 4 --prefill-chunk-size 4096
  --speculative-method dflash2 --mtp-draft-tokens 7 --speculative-token-capacity 128
  --expert-scale-compression csf --online-mxfp8 --draft-head-quantization nvfp4
  --force-moe-decode-a16 --target-head-quantization mxfp8 --autotune-effort default
  --compile-workers "${COMPILE_WORKERS:-4}" --verbose)
if [[ -n ${SIDECAR:-} ]]; then flags+=(--steering-sidecar "$SIDECAR"); fi

prep() {
  local rank=$1 name=$2 uid_gid
  shift 2
  local -a run=() extra=()
  if [[ $rank == 1 ]]; then
    run=(remote_exec)
    uid_gid=$(ssh_secondary 'echo "$(id -u):$(id -g)"')
  else
    uid_gid=$(id -u):$(id -g)
    if [[ -n $HF_TOKEN ]]; then extra+=(-e HF_TOKEN); fi
  fi
  if [[ -n ${B12X_ROCE_GID_INDEX:-} ]]; then extra+=(-e "B12X_ROCE_GID_INDEX=$B12X_ROCE_GID_INDEX"); fi
  "${run[@]}" mkdir -p "$cache/home/.config/flare" "$cache/triton" "$cache/cargo" "$cache/uv"
  "${run[@]}" docker run --rm --name "$name" --gpus all --network host --ipc host \
    --ulimit memlock=-1:-1 --cap-add IPC_LOCK --device /dev/infiniband --security-opt seccomp=unconfined \
    --user "$uid_gid" "${extra[@]}" -e "HOME=$cache/home" -e "HF_HOME=$cache/home/.cache/huggingface" \
    -e "PATH=$(dirname "$FLARE_BIN"):/usr/local/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    -e "TRITON_CACHE_DIR=$cache/triton" -e "CARGO_HOME=$cache/cargo" -e "UV_CACHE_DIR=$cache/uv" \
    -v "$base:$base" -v "$HOME/.config/flare:$cache/home/.config/flare" \
    -w "$src" "$image" .venv/bin/ignition "$@"
}

case ${1:-} in
  check)
    [[ -x $FLARE_BIN && -x $src/.venv/bin/ignition && -f $checkpoint/config.json ]]
    remote_exec test -x "$FLARE_BIN"
    remote_exec test -x "$src/.venv/bin/ignition"
    if [[ -n ${SIDECAR:-} ]]; then
      [[ -r $SIDECAR ]]
      remote_exec test -r "$SIDECAR"
    fi
    docker image inspect "$image" >/dev/null
    remote_exec docker image inspect "$image" >/dev/null
    df -h "$base"
    remote_exec df -h "$base"
    echo CHECK_OK ;;
  window)
    lock_mode
    if leased || [[ -e $pin || -e $maintenance ]]; then echo "Window unavailable" >&2; exit 1; fi
    bash "$scripts/comfy-idle.sh" 900
    (set -C; echo export > "$maintenance")
    systemctl --user stop flare-prod-proxy "${primary_units[@]}"
    remote_exec systemctl --user stop comfyui-auto-proxy comfyui "${secondary_units[@]}"
    stop_orbit ;;
  export-tp1|export-tp2)
    lock_mode
    [[ -f $maintenance && $(cat "$maintenance") == export ]] || { echo "Run $0 window first"; exit 1; }
    if healthy; then echo "Flare still serving" >&2; exit 1; fi
    [[ $(df -BG --output=avail "$base" | tail -1 | tr -dc 0-9) -ge 160 ]] || { echo "Need 160 GiB free"; exit 1; }
    [[ -z ${SIDECAR:-} || -r $SIDECAR ]]
    pkg=$FLARE_TP1_PKG
    ranks=()
    if [[ $1 == export-tp2 ]]; then
      pkg=$FLARE_TP2_PKG
      ranks=(--ranks 2 --rendezvous "$rdv")
    fi
    mkdir -p "$logs" "$(dirname "$pkg")"
    bash "$scripts/mem-settle.sh" 180 95
    log=$logs/$1-rank0.log
    echo "Export log: $log"
    prep 0 flare-duo-export export "$checkpoint" "${ranks[@]}" "${flags[@]}" > "$log" 2>&1 &
    p0=$!
    if [[ $1 == export-tp2 ]]; then
      sleep 20
      kill -0 "$p0" 2>/dev/null || { tail -40 "$log"; exit 1; }
      prep 1 flare-duo-join join "$rdv" --rank 1 --ranks 2 > "$logs/$1-rank1.log" 2>&1 &
      p1=$!
      if ! wait -n -p finished "$p0" "$p1"; then
        docker kill flare-duo-export 2>/dev/null || true
        remote_exec docker kill flare-duo-join 2>/dev/null || true
        exit 1
      fi
      if [[ $finished == "$p0" ]]; then wait "$p1"; else wait "$p0"; fi
    else
      wait "$p0"
    fi
    entry=$(awk '/^Exported cache entry: /{entry=$NF} END{print entry}' "$log")
    if [[ -z $entry ]]; then
      entry=$(grep -oE '/[^ ]*/\.cache/flare/(packages|cores)/[^ ]+' "$log" | tail -1) || exit 1
    fi
    tmp=${pkg%.safetensors}.tmp-$$.safetensors
    prep 0 flare-duo-pack convert "$entry" --form packed --output "$tmp"
    "$FLARE_BIN" inspect "$tmp"
    mv -f -- "$tmp" "$pkg" ;;
  serve-tp1|serve-tp2|abort)
    lock_mode
    [[ -f $maintenance && $(cat "$maintenance") == export ]] || exit 1
    target=${1#serve-}
    if [[ $1 == abort ]]; then target=tp2; fi
    MODE_LOCKED=1 bash "$scripts/serve-$target.sh" export
    ssh_secondary 'systemctl --user start comfyui-auto-proxy'
    rm -f "$maintenance" ;;
  verify-duo)
    for params in '{}' '{"core_parameters":{"steering_scale":1.0}}'; do
      payload=$(jq -cn --arg model "$FLARE_SERVED_MODEL" --argjson params "$params" \
        '{model:$model,messages:[{role:"user",content:"Reply with exactly OK."}],max_tokens:32} + $params')
      curl -fsS "http://127.0.0.1:$FLARE_PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$payload" | jq -e '.choices[0].message'
    done ;;
  *) echo "Usage: $0 {check|window|export-tp2|export-tp1|serve-tp2|serve-tp1|verify-duo|abort}" >&2; exit 2 ;;
esac
