#!/usr/bin/env bash
# start.sh — head-driven launcher for Qwen3.8-Flash-Next TP=2 (TensorFold v1.4.2+)
# Run ON the head Spark (rank 0, API on :PORT). Starts rank 1 on WORKER over SSH first,
# then rank 0 locally, waits for /v1/models readiness, checks prompt-cache size (warn-only), and
# runs an authenticated chat smoke test.
#
# Usage: ./start.sh [restart] [extra tensorfold-native serve args]
#   ./start.sh                              # start both ranks (no-op if both are already running)
#   ./start.sh restart                      # validate args, stop both ranks via ./stop.sh, then start
#   DRY_RUN=1 ./start.sh [args]             # print both ranks' docker run commands and exit (no Docker/SSH writes)
#
# Settings (environment overrides dual.env next to this script):
#   Nodes    WORKER (required: user@<worker link address>, key-based SSH), SSH_KEY (optional),
#            MASTER (required: this Spark's address on the link), MASTER_PORT (29551), CONTAINER_NAME (qwen38-tp2)
#   Model    IMAGE (tensorfold-qwen38:v1.4.2-4781e283-tp2m), SERVED_NAME (Qwen3.8-Flash-Next),
#            MODEL_ID (nvidia/Qwen3.8-Flash-Next-NVFP4), MODEL_REV (fc694b54...), HF_CACHE, WORKER_HF_CACHE
#   Serving  HOST (0.0.0.0), PORT (8000), CONTEXT (262144), PARALLEL (9), MAX_TOKENS (32768),
#            KV_DTYPE (fp8), THINKING (1), DRAFTS (1), VISION (1), VISION_URLS (0), PDF (1), MAX_VIDEOS (4),
#            VISION_IMAGE_CACHE_MIB (256; v1.4.2+ host-RAM LRU of prepared images, 0 = off)
#   Memory   TENSORFOLD_MEMORY_RESERVE_GIB (12), MEM_FLOOR_GIB (10), MEM_NEED_GIB (80), PROMPT_CACHE_MIN_GIB (8)
#   Secrets  RANK_SECRET_HOST (~/.config/qwen38-dual/tf-rank.key, mode 0600, >=32 B, identical on both Sparks),
#            TENSORFOLD_API_KEY (rank 0 only; from env or API_KEY_FILE ~/.config/qwen38-dual/api.env)
#   Ops      PREPARE (0), DRY_RUN (0|1), FOREGROUND (0|1), WAIT_TIMEOUT (1800), STOP_TIMEOUT (30),
#            LOG_DIR (~/.cache/qwen38-dual/logs), LOG_KEEP (10)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$SCRIPT_DIR"

# Load dual.env as fallback defaults; variables already set in the environment win.
if [[ -f "$SCRIPT_DIR/dual.env" ]]; then
  while IFS='=' read -r _k _v || [[ -n "${_k:-}" ]]; do
    [[ "${_k:-}" =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
    if [[ -z "${!_k+x}" ]]; then
      _v=${_v%%#*}; _v=${_v%"${_v##*[![:space:]]}"}
      _v=${_v%\"}; _v=${_v#\"}; _v=${_v%\'}; _v=${_v#\'}
      export "$_k=$_v"
    fi
  done < "$SCRIPT_DIR/dual.env"
  unset _k _v
fi

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[start.sh]%s %s\n' "$(_c 1 '1;36')" "$(_c 1 0)" "$*"; }
warn() { printf '%s[start.sh] WARN:%s %s\n' "$(_c 2 '1;33')" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[start.sh] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(_c 2 0)" "$*" >&2; exit 1; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help) usage; exit 0 ;;
esac
for _arg in "$@"; do
  [[ "$_arg" == -h || "$_arg" == --help ]] && { usage; exit 0; }
done
unset _arg
USER_ARGS=("$@")

# Defaults
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1
PREPARE=${PREPARE:-0}
WORKER=${WORKER:-}
MASTER=${MASTER:-}
MASTER_PORT=${MASTER_PORT:-29551}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}
IMAGE=${IMAGE:-tensorfold-qwen38:v1.4.2-4781e283-tp2m}
CONTAINER_NAME=${CONTAINER_NAME:-qwen38-tp2}
SERVED_NAME=${SERVED_NAME:-Qwen3.8-Flash-Next}
MODEL_ID=${MODEL_ID:-nvidia/Qwen3.8-Flash-Next-NVFP4}
MODEL_REV=${MODEL_REV:-fc694b54fb0174e0913e6adf86691ef85a4ead47}
HF_CACHE=${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}
WORKER_HF_CACHE=${WORKER_HF_CACHE:-}
CONTEXT=${CONTEXT:-262144}
PARALLEL=${PARALLEL:-9}   # 8 clients + 1 free lane, so a health probe never waits behind full lanes
MAX_TOKENS=${MAX_TOKENS:-32768}
KV_DTYPE=${KV_DTYPE:-fp8}
THINKING=${THINKING:-1}
DRAFTS=${DRAFTS:-1}
VISION=${VISION:-1}
VISION_URLS=${VISION_URLS:-0}
PDF=${PDF:-1}
MAX_VIDEOS=${MAX_VIDEOS:-4}
VISION_IMAGE_CACHE_MIB=${VISION_IMAGE_CACHE_MIB:-256}
TENSORFOLD_MAX_IMAGES=${TENSORFOLD_MAX_IMAGES:-50}
TENSORFOLD_IMAGE_TOKENS=${TENSORFOLD_IMAGE_TOKENS:-16384}
TENSORFOLD_VIDEO_TOKENS=${TENSORFOLD_VIDEO_TOKENS:-16384}
TENSORFOLD_VISION_WORKSPACE_MIB=${TENSORFOLD_VISION_WORKSPACE_MIB:-2048}
TENSORFOLD_MEMORY_RESERVE_GIB=${TENSORFOLD_MEMORY_RESERVE_GIB:-${RESERVE_GIB:-12}}
MEM_FLOOR_GIB=${MEM_FLOOR_GIB:-10}
MEM_NEED_GIB=${MEM_NEED_GIB:-80}
PROMPT_CACHE_MIN_GIB=${PROMPT_CACHE_MIN_GIB:-8}
RANK_SECRET_HOST=${RANK_SECRET_HOST:-$HOME/.config/qwen38-dual/tf-rank.key}
API_KEY_FILE=${API_KEY_FILE:-$HOME/.config/qwen38-dual/api.env}
RANK_SECRET_CONTAINER=/run/secrets/tf-rank.key
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/qwen38-dual}
STATE_DIR=${STATE_DIR:-$HOME/.local/state/qwen38-dual}
LOG_DIR=${LOG_DIR:-$CACHE_DIR/logs}
LOG_KEEP=${LOG_KEEP:-10}
WAIT_TIMEOUT=${WAIT_TIMEOUT:-1800}
STOP_TIMEOUT=${STOP_TIMEOUT:-30}

# Validation
[[ -n "$WORKER" ]] || die "set WORKER (user@<worker link address>) in dual.env or the environment"
[[ -n "$MASTER" ]] || die "set MASTER (this Spark's address on the link to the worker) in dual.env or the environment"
[[ "${MEM_CHECK:-}" == 0 ]] && die "MEM_CHECK=0 is forbidden on GB10 unified memory"
[[ "$PREPARE" == 0 ]] || die "PREPARE=$PREPARE is not supported here: build/sync images and weights before starting"
[[ "$CONTEXT" =~ ^[1-9][0-9]*$ && "$CONTEXT" -le 262144 ]] || die "CONTEXT must be 1..262144 (native window), not $CONTEXT"
[[ "$PARALLEL" =~ ^([1-9]|1[0-6])$ ]] || die "PARALLEL must be 1..16, not $PARALLEL"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS must be a positive integer, not $MAX_TOKENS"
[[ "$MASTER_PORT" =~ ^[0-9]+$ && "$MASTER_PORT" -ge 1 && "$MASTER_PORT" -le 65535 ]] || die "invalid MASTER_PORT: $MASTER_PORT"
[[ "$PORT" =~ ^[0-9]+$ && "$PORT" -ge 1 && "$PORT" -le 65535 ]] || die "invalid PORT: $PORT"
[[ "$KV_DTYPE" =~ ^(bf16|fp8)$ ]] || die "KV_DTYPE must be bf16 or fp8, not $KV_DTYPE"
[[ "$MEM_FLOOR_GIB" =~ ^[0-9]+$ ]] || die "MEM_FLOOR_GIB must be a whole number, not $MEM_FLOOR_GIB"
[[ "$MEM_NEED_GIB" =~ ^[0-9]+$ ]] || die "MEM_NEED_GIB must be a whole number, not $MEM_NEED_GIB"
for _v in THINKING DRAFTS VISION VISION_URLS PDF; do
  [[ "${!_v}" =~ ^[01]$ ]] || die "$_v must be 0 or 1, not ${!_v}"
done
unset _v

# SSH to the worker (over the CX7 link)
SSH_KEY=${SSH_KEY:-}
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15)
[[ -n "$SSH_KEY" ]] && SSH_OPTS+=(-i "$SSH_KEY" -o IdentitiesOnly=yes)

WORKER_DOWN=0
worker() {
  (( WORKER_DOWN )) && return 255
  ssh "${SSH_OPTS[@]}" "$WORKER" "$@"
}

API_HOST="$HOST"
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"

command -v docker >/dev/null || die "docker is not installed"

if (( ! DRY )); then
  mkdir -p "$CACHE_DIR" "$STATE_DIR"
  exec 8>"$STATE_DIR/start.lock"
  flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
fi

# Check SSH reachability (tolerate unreachable worker only in DRY_RUN=1)
if ! worker true 2>/dev/null; then
  if (( DRY )); then
    warn "DRY_RUN: cannot ssh to $WORKER; worker checks skipped and worker paths shown as placeholders"
    WORKER_DOWN=1
  else
    die "cannot ssh to $WORKER (checked key-based BatchMode SSH)"
  fi
fi

# Resolve TENSORFOLD_API_KEY (rank 0 ONLY — never rank 1): from the environment, else from API_KEY_FILE
# (a KEY=value file with a TENSORFOLD_API_KEY= line; keep it mode 0600). Several keys: comma-separated.
if [[ -z "${TENSORFOLD_API_KEY:-}" && -r "$API_KEY_FILE" ]]; then
  while IFS='=' read -r _k _v || [[ -n "${_k:-}" ]]; do
    [[ "${_k:-}" == TENSORFOLD_API_KEY ]] || continue
    _v=${_v%%#*}; _v=${_v%"${_v##*[![:space:]]}"}
    _v=${_v%\"}; _v=${_v#\"}; _v=${_v%\'}; _v=${_v#\'}
    TENSORFOLD_API_KEY=$_v
  done < "$API_KEY_FILE"
  unset _k _v
fi

if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
  export TENSORFOLD_API_KEY
elif (( DRY )); then
  warn "DRY_RUN: TENSORFOLD_API_KEY is unset (rank 0 would require it on a real start)"
else
  die "TENSORFOLD_API_KEY is required (set it in the environment or $API_KEY_FILE): port $PORT must not be open without auth"
fi

FIRST_KEY=${TENSORFOLD_API_KEY:-}
FIRST_KEY=${FIRST_KEY%%,*}

running_here()   { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
running_worker() { [[ "$(worker "docker inspect -f '{{.State.Running}}' '$CONTAINER_NAME' 2>/dev/null")" == true ]]; }
served_name() {
  if [[ -n "$FIRST_KEY" ]]; then
    printf 'Authorization: Bearer %s\n' "$FIRST_KEY" |
      curl -sf --max-time 5 -H @- "$URL/v1/models" 2>/dev/null |
      python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
  else
    curl -sf --max-time 5 "$URL/v1/models" 2>/dev/null |
      python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
  fi
}

if (( ! DRY )) && [[ "$MODE" == start ]] && running_here && running_worker; then
  log "$CONTAINER_NAME is already running on both Sparks (model: $(served_name || echo "not answering yet"), port $PORT): nothing to do."
  log "Use ./start.sh restart to restart, or ./stop.sh to stop."
  exit 0
fi

missing() { if (( DRY )); then warn "$1"; else die "$1"; fi; }

# Image & checkpoint checks
have_image=1
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  have_image=0
  missing "image $IMAGE missing locally"
fi
if (( ! WORKER_DOWN )); then
  worker "docker image inspect '$IMAGE' >/dev/null 2>&1" || missing "image $IMAGE missing on $WORKER"
fi

SUBPATH="hub/models--${MODEL_ID//\//--}/snapshots/$MODEL_REV"
MODEL_ARG="/root/.cache/huggingface/$SUBPATH"
if [[ ! -f "$HF_CACHE/$SUBPATH/config.json" ]]; then
  missing "checkpoint $MODEL_ID@${MODEL_REV:0:8} missing at $HF_CACHE/$SUBPATH"
fi
if [[ -n "$WORKER_HF_CACHE" ]]; then
  WORKER_HF=$WORKER_HF_CACHE
elif (( WORKER_DOWN )); then
  WORKER_HF="<WORKER:hf-cache>"
else
  WORKER_HF=$(worker 'echo "${HF_HOME:-$HOME/.cache/huggingface}"')
fi
if (( ! WORKER_DOWN )); then
  worker "test -f '$WORKER_HF/$SUBPATH/config.json'" || missing "checkpoint $MODEL_ID@${MODEL_REV:0:8} missing on $WORKER ($WORKER_HF/$SUBPATH)"
fi

# Rank secret check (mode 0600, regular file, >= 32 trimmed bytes, <= 4096 bytes, identical on both hosts)
have_secret=1
if [[ ! -r "$RANK_SECRET_HOST" || ! -f "$RANK_SECRET_HOST" ]]; then
  have_secret=0
  missing "rank secret $RANK_SECRET_HOST missing or unreadable by $(id -un)"
else
  _mode=$(stat -Lc '%a' "$RANK_SECRET_HOST" 2>/dev/null || echo "")
  _raw=$(stat -Lc '%s' "$RANK_SECRET_HOST" 2>/dev/null || echo 0)
  _trim=$(sed -z 's/[ \t\r\n]*$//' "$RANK_SECRET_HOST" | wc -c)
  [[ "$_mode" == 600 ]] || missing "rank secret $RANK_SECRET_HOST has mode ${_mode:-?}, must be 0600"
  (( _raw <= 4096 && _trim >= 32 )) || missing "rank secret $RANK_SECRET_HOST length invalid (trimmed=${_trim}B, raw=${_raw}B; need 32..4096B)"
  if (( ! WORKER_DOWN )); then
    _here_sum=$(sha256sum "$RANK_SECRET_HOST" | awk '{print $1}')
    _peer_info=$(worker "test -r '$RANK_SECRET_HOST' -a -f '$RANK_SECRET_HOST' && printf '%s %s %s %s\n' \"\$(stat -Lc '%a' '$RANK_SECRET_HOST')\" \"\$(stat -Lc '%s' '$RANK_SECRET_HOST')\" \"\$(sed -z 's/[ \\t\\r\\n]*$//' '$RANK_SECRET_HOST' | wc -c)\" \"\$(sha256sum '$RANK_SECRET_HOST' | awk '{print \$1}')\"" 2>/dev/null || true)
    if [[ -z "$_peer_info" ]]; then
      missing "rank secret $RANK_SECRET_HOST missing or unreadable on $WORKER"
    else
      read -r _pmode _praw _ptrim _psum <<<"$_peer_info"
      [[ "$_pmode" == 600 ]] || missing "rank secret $RANK_SECRET_HOST on $WORKER has mode ${_pmode:-?}, must be 0600"
      (( _praw <= 4096 && _ptrim >= 32 )) || missing "rank secret $RANK_SECRET_HOST on $WORKER has invalid length (trimmed=${_ptrim}B, raw=${_praw}B)"
      [[ "$_psum" == "$_here_sum" ]] || missing "rank secret $RANK_SECRET_HOST differs between head and $WORKER"
    fi
  fi
  unset _mode _raw _trim _here_sum _peer_info _pmode _praw _ptrim _psum
fi

# Build tensorfold-native serve argument list (USER_ARGS appended last so caller/profile flags win)
has_flag() {
  local target=$1 a
  for a in "${USER_ARGS[@]}"; do
    case "$a" in "$target"|"$target"=*) return 0 ;; esac
  done
  return 1
}

SERVE_BASE=(
  --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
  --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS"
  --kv-cache "$KV_DTYPE" --rank-secret "$RANK_SECRET_CONTAINER"
)
if ! has_flag --thinking && ! has_flag --no-thinking; then
  if [[ "$THINKING" == 1 ]]; then SERVE_BASE+=(--thinking); else SERVE_BASE+=(--no-thinking); fi
fi
[[ "$DRAFTS" == 1 ]] || has_flag --no-drafts || SERVE_BASE+=(--no-drafts)
if [[ "$VISION" == 1 ]]; then
  has_flag --vision || SERVE_BASE+=(--vision)
  has_flag --vision-max-images || SERVE_BASE+=(--vision-max-images "$TENSORFOLD_MAX_IMAGES")
  has_flag --vision-max-videos || SERVE_BASE+=(--vision-max-videos "$MAX_VIDEOS")
  has_flag --vision-image-tokens || SERVE_BASE+=(--vision-image-tokens "$TENSORFOLD_IMAGE_TOKENS")
  # v1.4.2: prepared images (decode/resize/patchify) kept in host RAM across turns; lossless, keyed by SHA-256
  [[ "$VISION_IMAGE_CACHE_MIB" != 0 ]] && ! has_flag --vision-image-cache-mib && SERVE_BASE+=(--vision-image-cache-mib "$VISION_IMAGE_CACHE_MIB")
  [[ "$PDF" == 1 ]] && ! has_flag --vision-pdf && SERVE_BASE+=(--vision-pdf)
  [[ "$VISION_URLS" == 1 ]] && ! has_flag --vision-urls && SERVE_BASE+=(--vision-urls)
fi
has_flag --temperature || SERVE_BASE+=(--temperature "${TEMPERATURE:-1.0}")
has_flag --top-p || SERVE_BASE+=(--top-p "${TOP_P:-0.95}")
has_flag --top-k || SERVE_BASE+=(--top-k "${TOP_K:-20}")
has_flag --reasoning-effort || SERVE_BASE+=(--reasoning-effort "${REASONING_EFFORT:-medium}")
has_flag --thinking-budget || SERVE_BASE+=(--thinking-budget "${THINKING_BUDGET:-8192}")
has_flag --metrics-open || SERVE_BASE+=(--metrics-open)
has_flag --loop-guard || SERVE_BASE+=(--loop-guard)

rank_serve_args() {
  RANK_SERVE=(serve "$1" --tp 2 --rank "$2" --master "$MASTER" --master-port "$MASTER_PORT" "${SERVE_BASE[@]}" "${USER_ARGS[@]}")
}

# Validate CLI flags against tensorfold-native parser before stopping anything
if (( have_image && have_secret )); then
  rank_serve_args /nonexistent/argument-check 0
  _code=0
  mkdir -p "$STATE_DIR"
  docker run --rm --network none \
    -v "$RANK_SECRET_HOST:$RANK_SECRET_CONTAINER:ro" \
    --entrypoint /opt/tensorfold/native/bin/tensorfold-native \
    "$IMAGE" "${RANK_SERVE[@]}" >/dev/null 2>"$STATE_DIR/args.err" || _code=$?
  if (( _code == 2 )) || ! grep -q 'neither a directory' "$STATE_DIR/args.err"; then
    if (( DRY )); then
      warn "DRY_RUN: tensorfold-native rejected args: $(grep -v '^usage:' "$STATE_DIR/args.err" | tail -1)"
    else
      cat "$STATE_DIR/args.err" >&2
      die "tensorfold-native serve rejected arguments; nothing was stopped"
    fi
  fi
  rm -f "$STATE_DIR/args.err"
  unset _code
fi

# Stop running containers (or warn in DRY_RUN) and clean up any leftover exited containers
here_up=0; running_here && here_up=1
worker_up=0; (( ! WORKER_DOWN )) && running_worker && worker_up=1
if (( DRY )); then
  (( here_up || worker_up )) && log "DRY_RUN: $CONTAINER_NAME is currently running; real start would run ./stop.sh first"
elif (( here_up || worker_up )); then
  [[ "$MODE" == restart ]] || log "Existing $CONTAINER_NAME running (head=$here_up worker=$worker_up); stopping before start"
  "$SCRIPT_DIR/stop.sh"
fi

save_log() {
  local dir=$1 rank=$2 c=$3 keep=$4 stamp f i=0
  [[ "$keep" =~ ^[0-9]+$ ]] && (( keep > 0 )) || return 0
  docker inspect "$c" >/dev/null 2>&1 || return 0
  mkdir -p "$dir" || return 1
  stamp=$(date +%Y%m%d-%H%M%S); f="$dir/$stamp-rank$rank.log.gz"
  while [[ -e "$f" ]]; do f="$dir/$stamp.$((++i))-rank$rank.log.gz"; done
  if ! docker logs --timestamps "$c" 2>&1 | gzip > "$f"; then rm -f "$f"; return 1; fi
  ls -1 "$dir"/*-rank"$rank".log.gz 2>/dev/null | { grep -vxF "$f" || true; } | LC_ALL=C sort -r | tail -n +"$keep" | xargs -r rm -f --
  echo "$f"
}

if (( ! DRY )); then
  if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    log "Removing leftover stopped container $CONTAINER_NAME on head (saving log)"
    save_log "$LOG_DIR" 0 "$CONTAINER_NAME" "$LOG_KEEP" >/dev/null || warn "could not save rank 0 log"
    docker rm -f "$CONTAINER_NAME" >/dev/null
  fi
  if (( ! WORKER_DOWN )) && worker "docker ps -a --format '{{.Names}}' | grep -qx '$CONTAINER_NAME'"; then
    log "Removing leftover stopped container $CONTAINER_NAME on $WORKER (saving log)"
    worker "$(declare -f save_log); save_log \"\$HOME/.cache/qwen38-dual/logs\" 1 '$CONTAINER_NAME' '$LOG_KEEP'" >/dev/null || warn "could not save rank 1 log"
    worker "docker rm -f '$CONTAINER_NAME' >/dev/null"
  fi
fi

# Port check
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  (( DRY )) && log "DRY_RUN: port $PORT is currently in use" ||
    die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"
fi

# Memory check on both Sparks
here_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
there_gb=0
(( ! WORKER_DOWN )) && there_gb=$(worker "awk '/^MemAvailable:/ {print int(\$2 / 1048576)}' /proc/meminfo" 2>/dev/null || echo 0)
if (( here_gb < MEM_NEED_GIB )); then
  missing "head has only ${here_gb} GiB MemAvailable (needs >= ${MEM_NEED_GIB} GiB)"
fi
if (( ! WORKER_DOWN )) && (( there_gb < MEM_NEED_GIB )); then
  missing "$WORKER has only ${there_gb} GiB MemAvailable (needs >= ${MEM_NEED_GIB} GiB)"
fi
(( WORKER_DOWN )) || log "Preflight OK: port $PORT free, head ${here_gb} GiB free, $WORKER ${there_gb} GiB free (need >= ${MEM_NEED_GIB} GiB)"

# Dual-rail CX7 RoCE + NCCL configuration
NCCL_ARGS=(
  -e NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-0}"
  -e NCCL_IB_HCA="${NCCL_IB_HCA:-=rocep1s0f0:1,roceP2p1s0f0:1}"
  -e NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
  -e NCCL_IB_ADDR_RANGE="${NCCL_IB_ADDR_RANGE:-${MASTER%.*}.0/24}"
  -e NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-4}"
  -e NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-4}"
)
[[ -n "${NCCL_IB_GID_INDEX:-}" ]] && NCCL_ARGS+=(-e NCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX")
[[ -n "${NCCL_DEBUG:-}" ]] && NCCL_ARGS+=(-e NCCL_DEBUG="$NCCL_DEBUG")

# Proven TF_FLASHNEXT_* knobs (v1.4.2 + exact TP=2 patch stack 0001-0010; Arm B decode graph default on)
TF_ENV_VARS=(
  "HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}"
  "TENSORFOLD_NO_UPDATE_CHECK=1"
  "TENSORFOLD_MEMORY_RESERVE_GIB=$TENSORFOLD_MEMORY_RESERVE_GIB"
  "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS=${TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS:-0}"
  "TF_PROMPT_INTERMEDIATE=${TF_PROMPT_INTERMEDIATE:-0}"
  "TENSORFOLD_VISION_WORKSPACE_MIB=$TENSORFOLD_VISION_WORKSPACE_MIB"
  "TENSORFOLD_MAX_IMAGES=$TENSORFOLD_MAX_IMAGES"
  "TENSORFOLD_IMAGE_TOKENS=$TENSORFOLD_IMAGE_TOKENS"
  "TENSORFOLD_VIDEO_TOKENS=$TENSORFOLD_VIDEO_TOKENS"
  "TF_FLASHNEXT_SAMPLED_HEADS=${TF_FLASHNEXT_SAMPLED_HEADS:-1}"
  "TF_FLASHNEXT_PROMPT_EXPERT_TILE=${TF_FLASHNEXT_PROMPT_EXPERT_TILE:-2}"
  "TF_FLASHNEXT_PDL=${TF_FLASHNEXT_PDL:-1}"
  "TF_FLASHNEXT_PROMPT_EXPERT_FAST=${TF_FLASHNEXT_PROMPT_EXPERT_FAST:-1}"
  "TF_FLASHNEXT_READOUT_FUSED=${TF_FLASHNEXT_READOUT_FUSED:-1}"
  "TF_FLASHNEXT_PREFILL_MTP_LEAN=${TF_FLASHNEXT_PREFILL_MTP_LEAN:-1}"
  "TF_FLASHNEXT_DRAFTS=${TF_FLASHNEXT_DRAFTS:-6}"
  "TF_FLASHNEXT_CONFIDENCE=${TF_FLASHNEXT_CONFIDENCE:--0.4}"
  "TF_FLASHNEXT_WARM_AHEAD=${TF_FLASHNEXT_WARM_AHEAD:-1}"
  "TF_FLASHNEXT_WARM_ASYNC=${TF_FLASHNEXT_WARM_ASYNC:-1}"
  "TF_FLASHNEXT_FUSED_SPLIT=${TF_FLASHNEXT_FUSED_SPLIT:-1}"
  "TF_FLASHNEXT_CHUNK=${TF_FLASHNEXT_CHUNK:-3072}"
  "TF_FLASHNEXT_SHARED_SIDE=${TF_FLASHNEXT_SHARED_SIDE:-1}"
  "TF_FLASHNEXT_DRAFT_HEAD=${TF_FLASHNEXT_DRAFT_HEAD:-affine4}"
  "TF_FLASHNEXT_CHUNK_SOLO=${TF_FLASHNEXT_CHUNK_SOLO:-4096}"
  "TF_FLASHNEXT_DECODE_GRAPH=${TF_FLASHNEXT_DECODE_GRAPH:-1}"
  "TF_FLASHNEXT_GATHER_EARLY=${TF_FLASHNEXT_GATHER_EARLY:-1}"
  "TF_FLASHNEXT_GDN_LANES=${TF_FLASHNEXT_GDN_LANES:-1}"
  "TF_FLASHNEXT_ATTN_LANES=${TF_FLASHNEXT_ATTN_LANES:-1}"
  "TF_FLASHNEXT_WINDOW_CHECK=${TF_FLASHNEXT_WINDOW_CHECK:-1}"
  "TF_FLASHNEXT_KEEP_LATE=0"
)
ENV_ARGS=()
_seen_env=" "
for _kv in "${TF_ENV_VARS[@]}"; do
  ENV_ARGS+=(-e "$_kv")
  _seen_env+="${_kv%%=*} "
done
# Forward any additional exported TensorFold/TF knobs (excluding secrets and captured-kernel overrides)
while IFS='=' read -r _ename _; do
  case "$_ename" in
    TENSORFOLD_API_KEY|TENSORFOLD_CUDA_KERNELS|TF_RANK_SECRET_FILE) continue ;;
  esac
  [[ "$_seen_env" == *" $_ename "* ]] && continue
  ENV_ARGS+=(-e "$_ename=${!_ename}")
  _seen_env+="$_ename "
done < <(env | grep -E '^((TENSORFOLD|TF_FLASHNEXT|TF_PROMPT|TF_ROCE|TF_TP|TF_CUDA|TF_COMM|TF_CACHE)_[A-Z0-9_]+|TF_ROCE)=' || true)
unset _kv _ename _seen_env

KEY_ARGS=()
[[ -n "${TENSORFOLD_API_KEY:-}" ]] && KEY_ARGS=(-e TENSORFOLD_API_KEY)

RUN_COMMON=(
  --gpus all --ipc=host --network host
  --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864
)

# Launch rank 1 on worker FIRST, then rank 0 on head (upstream TensorFold rule)
rank_serve_args "$MODEL_ARG" 1
worker_cmd=(
  docker run -d --name "$CONTAINER_NAME" "${RUN_COMMON[@]}"
  "${NCCL_ARGS[@]}" "${ENV_ARGS[@]}"
  -v "$WORKER_HF:/root/.cache/huggingface:ro"
  -v "\$HOME/.cache/qwen38-dual:/cache"
  -v "$RANK_SECRET_HOST:$RANK_SECRET_CONTAINER:ro"
  --entrypoint /opt/tensorfold/native/bin/tensorfold-native
  "$IMAGE" "${RANK_SERVE[@]}"
)
remote_cmd=""
for _a in "${worker_cmd[@]}"; do
  case "$_a" in
    '$HOME'*) remote_cmd+=" \"$_a\"" ;;
    *) remote_cmd+=" $(printf '%q' "$_a")" ;;
  esac
done
unset _a

rank_serve_args "$MODEL_ARG" 0
here_cmd=(
  docker run -d --name "$CONTAINER_NAME" "${RUN_COMMON[@]}"
  "${NCCL_ARGS[@]}" "${ENV_ARGS[@]}" "${KEY_ARGS[@]}"
  -v "$HF_CACHE:/root/.cache/huggingface:ro"
  -v "$CACHE_DIR:/cache"
  -v "$RANK_SECRET_HOST:$RANK_SECRET_CONTAINER:ro"
  --entrypoint /opt/tensorfold/native/bin/tensorfold-native
  "$IMAGE" "${RANK_SERVE[@]}"
)

if (( DRY )); then
  printf '[dry-run] rank 1 on %s:\n  %s\n' "$WORKER" "mkdir -p \$HOME/.cache/qwen38-dual &&$remote_cmd"
  printf '[dry-run] rank 0 here:\n  %s\n' "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  exit 0
fi

log "Starting rank 1 on $WORKER ..."
worker "mkdir -p \$HOME/.cache/qwen38-dual &&$remote_cmd" >/dev/null || die "failed to start rank 1 on $WORKER"

log "Starting rank 0 locally ..."
"${here_cmd[@]}" >/dev/null || {
  warn "failed to start rank 0 locally; stopping rank 1 on $WORKER"
  worker "docker rm -f '$CONTAINER_NAME' >/dev/null 2>&1" || true
  exit 1
}

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap '"$SCRIPT_DIR/stop.sh"; exit 130' INT TERM
  ( exec 8>&-
    while sleep 30; do
      running_here || exit 0
      worker true 2>/dev/null || continue
      running_worker && continue
      warn "rank 1 on $WORKER exited: stopping rank 0"
      docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null 2>&1 || true
      exit 1
    done ) &
  _watch=$!
  docker logs -f "$CONTAINER_NAME" 2>&1 || true
  kill "$_watch" 2>/dev/null || true
  _w=0; wait "$_watch" || _w=$?
  _code=$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)
  [[ "$_w" != 1 || "$_code" != 0 ]] || _code=1
  worker "docker stop -t $STOP_TIMEOUT '$CONTAINER_NAME'" >/dev/null 2>&1 || true
  exit "$_code"
fi

# Wait for readiness on http://127.0.0.1:$PORT/v1/models while enforcing MEM_FLOOR_GIB on both Sparks
NOISE='^\s*$|^=+$|^== PyTorch ==|^NVIDIA Release|Copyright|All rights reserved|PyTorch Version|Various files include|NOTE: CUDA Forward|Using CUDA|cuda-compatibility|Container image|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
LOGS_PID=""
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT

docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  │ /") 2>&1 &
LOGS_PID=$!

fail_logs() {
  kill $LOGS_PID 2>/dev/null || true
  sleep 0.3
  printf '\n── rank 0 (here): last log lines ──\n' >&2
  docker logs --tail 25 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /' >&2
  printf '── rank 1 (%s): last log lines ──\n' "$WORKER" >&2
  worker "docker logs --tail 25 '$CONTAINER_NAME'" 2>&1 | sed 's/^/  │ /' >&2 || true
  die "$1"
}

mem_stop() {
  docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
  worker "docker stop -t 5 '$CONTAINER_NAME' >/dev/null 2>&1" || true
  fail_logs "$1 had only $2 GiB MemAvailable while loading (MEM_FLOOR_GIB=$MEM_FLOOR_GIB): stopped both ranks"
}

check_ready() {
  printf 'Authorization: Bearer %s\n' "$FIRST_KEY" |
    curl -sf --max-time 5 -H @- "$URL/v1/models" >/dev/null 2>&1
}

log "Waiting for readiness on $URL/v1/models (timeout ${WAIT_TIMEOUT}s, MEM_FLOOR_GIB=${MEM_FLOOR_GIB}) ..."
start_s=$SECONDS
next_beat=15
until check_ready; do
  if ! running_here; then
    docker logs "$CONTAINER_NAME" 2>&1 | grep -qiE 'OutOfMemory|out of memory|CUDA_ERROR_OUT_OF_MEMORY' &&
      fail_logs "rank 0 ran out of memory loading context=$CONTEXT"
    fail_logs "rank 0 exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo '?')) before ready"
  fi
  (( SECONDS - start_s < WAIT_TIMEOUT )) || fail_logs "not ready after ${WAIT_TIMEOUT}s (WAIT_TIMEOUT)"
  here_avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  (( here_avail >= MEM_FLOOR_GIB )) || mem_stop "head" "$here_avail"
  if (( SECONDS - start_s >= next_beat )); then
    running_worker || fail_logs "rank 1 on $WORKER exited (code $(worker "docker inspect -f '{{.State.ExitCode}}' '$CONTAINER_NAME'" 2>/dev/null || echo '?')) before ready"
    peer_avail=$(worker "awk '/^MemAvailable:/ {print int(\$2 / 1048576)}' /proc/meminfo" 2>/dev/null || echo "?")
    [[ ! "$peer_avail" =~ ^[0-9]+$ ]] || (( peer_avail >= MEM_FLOOR_GIB )) || mem_stop "$WORKER" "$peer_avail"
    log "... $((SECONDS - start_s))s elapsed (head ${here_avail} GiB free, $WORKER ${peer_avail} GiB free)"
    next_beat=$((next_beat + 15))
  fi
  sleep 3
done

kill $LOGS_PID 2>/dev/null || true
LOGS_PID=""
sleep 0.3
log "Server answered on $URL/v1/models after $((SECONDS - start_s))s"

# start-cache-guard check (warn-only: never fail start)
cache_gib=$(docker logs "$CONTAINER_NAME" 2>&1 | grep -oE 'a [0-9.]+ GiB prompt cache' | tail -1 | awk '{print $2}' || true)
if [[ -z "$cache_gib" ]]; then
  warn "prompt cache size not found in server log"
elif awk -v c="$cache_gib" -v m="$PROMPT_CACHE_MIN_GIB" 'BEGIN { exit !(c < m) }'; then
  warn "prompt cache only ${cache_gib} GiB (< ${PROMPT_CACHE_MIN_GIB} GiB): something else may have been loaded before this start"
else
  log "Prompt cache ${cache_gib} GiB (>= ${PROMPT_CACHE_MIN_GIB} GiB)"
fi

# Authenticated smoke test (Reply with OK.)
SERVED=$(served_name || echo "$SERVED_NAME")
smoke_body="{\"model\": \"$SERVED\", \"max_tokens\": 32, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK.\"}]}"
if smoke=$(printf 'Authorization: Bearer %s\n' "$FIRST_KEY" |
           curl -sf --max-time 180 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -H @- -d "$smoke_body" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); c = r["choices"][0]["message"].get("content") or ""; assert c.strip(); print(repr(c.strip()[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "Smoke test OK: $smoke"
else
  fail_logs "smoke test failed on $URL/v1/chat/completions"
fi

log "Ready: $SERVED on port $PORT (container $CONTAINER_NAME on head and $WORKER)"
