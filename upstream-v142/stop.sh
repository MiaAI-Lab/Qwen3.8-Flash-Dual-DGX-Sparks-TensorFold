#!/usr/bin/env bash
# stop.sh — head-driven stopper for Qwen3.8-Flash-Next TP=2.
# Stops and removes $CONTAINER_NAME (default qwen38-tp2) on head (rank 0) and on $WORKER (rank 1 over SSH),
# saving gzipped container logs first to LOG_DIR (~/.cache/qwen38-dual/logs, keeping newest LOG_KEEP=10 per rank).
# Tolerates an unreachable worker (10s SSH ConnectTimeout), so a stop always ends in bounded time.
#
# Usage: ./stop.sh
# Env: CONTAINER_NAME (qwen38-tp2), WORKER (required, user@<worker link address>), SSH_KEY, STOP_TIMEOUT (30),
#      LOG_DIR (~/.cache/qwen38-dual/logs), LOG_KEEP (10), DRY_RUN (0|1)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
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
log()  { printf '%s[stop.sh]%s %s\n' "$(_c 1 '1;36')" "$(_c 1 0)" "$*"; }
warn() { printf '%s[stop.sh] WARN:%s %s\n' "$(_c 2 '1;33')" "$(_c 2 0)" "$*" >&2; }

DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1
CONTAINER_NAME=${CONTAINER_NAME:-qwen38-tp2}
WORKER=${WORKER:-}
[[ -n "$WORKER" ]] || { echo "[stop.sh] ERROR: set WORKER (user@<worker link address>)" >&2; exit 1; }
STOP_TIMEOUT=${STOP_TIMEOUT:-30}
LOG_DIR=${LOG_DIR:-$HOME/.cache/qwen38-dual/logs}
LOG_KEEP=${LOG_KEEP:-10}

SSH_KEY=${SSH_KEY:-}
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5)
[[ -n "$SSH_KEY" ]] && SSH_OPTS+=(-i "$SSH_KEY" -o IdentitiesOnly=yes)

worker() { ssh "${SSH_OPTS[@]}" "$WORKER" "$@"; }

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

here=0
docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "$CONTAINER_NAME" && here=1

there=0
worker_reachable=1
if ! worker true 2>/dev/null; then
  worker_reachable=0
  warn "cannot reach $WORKER over ssh (within 10s); rank 1 skipped"
elif worker "docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx '$CONTAINER_NAME'"; then
  there=1
fi

if (( here == 0 && there == 0 )); then
  _wmsg=""; (( worker_reachable )) && _wmsg=" or $WORKER"
  log "No container named $CONTAINER_NAME on head${_wmsg}: nothing to stop"
  exit 0
fi

if (( DRY )); then
  log "DRY_RUN=1: would stop and remove $CONTAINER_NAME (timeout ${STOP_TIMEOUT}s)"
  (( here )) && printf '[dry-run] rank 0 here: docker stop -t %s %s; save log to %s; docker rm -f %s\n' \
    "$STOP_TIMEOUT" "$CONTAINER_NAME" "$LOG_DIR" "$CONTAINER_NAME"
  (( there )) && printf '[dry-run] rank 1 on %s: docker stop -t %s %s; save log to ~/.cache/qwen38-dual/logs; docker rm -f %s\n' \
    "$WORKER" "$STOP_TIMEOUT" "$CONTAINER_NAME" "$CONTAINER_NAME"
  exit 0
fi

stop_here() {
  local saved=""
  docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null 2>&1 || true
  saved=$(save_log "$LOG_DIR" 0 "$CONTAINER_NAME" "$LOG_KEEP") || warn "could not save rank 0 log to $LOG_DIR"
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  log "Stopped and removed rank 0 here${saved:+ (log: $saved)}"
}

stop_worker() {
  local saved=""
  worker "docker stop -t $STOP_TIMEOUT '$CONTAINER_NAME' >/dev/null 2>&1" || true
  saved=$(worker "$(declare -f save_log); save_log \"\$HOME/.cache/qwen38-dual/logs\" 1 '$CONTAINER_NAME' '$LOG_KEEP'") ||
    warn "could not save rank 1 log on $WORKER"
  worker "docker rm -f '$CONTAINER_NAME' >/dev/null 2>&1" || { warn "could not remove rank 1 on $WORKER"; return 0; }
  log "Stopped and removed rank 1 on $WORKER${saved:+ (log: $saved)}"
}

wpid=""
if (( there )); then stop_worker & wpid=$!; fi
if (( here )); then stop_here; fi
[[ -z "$wpid" ]] || wait "$wpid" || true
log "Done stopping $CONTAINER_NAME"
