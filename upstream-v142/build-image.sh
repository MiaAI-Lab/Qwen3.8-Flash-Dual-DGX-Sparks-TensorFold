#!/usr/bin/env bash
# Build the Qwen3.8-Flash-Next TP=2 TensorFold v1.4.2 container image on a Spark.
# Safe to run beside other workloads when MemAvailable >= MEM_FLOOR_GIB (limits nvcc/zig jobs via BUILD_JOBS).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

SRC_DIR="${TF_SRC:-}"
if [[ -z "$SRC_DIR" && -d "$SCRIPT_DIR/tensorfold" ]]; then
  SRC_DIR="$SCRIPT_DIR/tensorfold"
fi
PATCHES_DIR="${PATCHES_DIR:-$SCRIPT_DIR/patches}"
IMAGE="${IMAGE:-tensorfold-qwen38:v1.4.2-4781e283-tp2m}"
TF_REF="${TF_REF:-}"
TF_VERSION="${TF_VERSION:-1.4.2}"
BUILDER_IMAGE="${BUILDER_IMAGE:-nvcr.io/nvidia/pytorch:26.11-py3}"
RUNTIME_IMAGE="${RUNTIME_IMAGE:-nvidia/cuda:13.5.0-runtime-ubuntu24.04}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_TARBALL="${ZIG_TARBALL:-}"
BUILD_JOBS="${BUILD_JOBS:-8}"
SM_TARGETS="${SM_TARGETS:-121}"
WITH_PDF="${WITH_PDF:-1}"
WITH_VIDEO="${WITH_VIDEO:-1}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-16}"
MEM_CHECK="${MEM_CHECK:-1}"
APPLY_PATCHES="auto"
FALLBACK=0
RUN_TRIVY=0
NO_CACHE=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: build-image.sh [options]

Options:
  --src DIR             Path to TensorFold checkout (default: $TF_SRC or ./tensorfold; a clean checkout of tag v1.4.2)
  --patches DIR         Path to patches directory (default: ./patches if present)
  --tf-ref REF          Override TF_REF recorded in label & PATCHES_HASH (default: git HEAD of --src)
  --tag IMAGE           Output Docker image tag (default: tensorfold-qwen38:v1.4.2-4781e283-tp2m)
  --builder IMAGE       Builder base image (default: nvcr.io/nvidia/pytorch:26.11-py3)
  --runtime IMAGE       Runtime base image (default: nvidia/cuda:13.5.0-runtime-ubuntu24.04)
  --zig-tarball PATH    Local zig-aarch64-linux-<ver>.tar.xz to copy instead of downloading
  --jobs N              Parallel compile jobs for zig/cmake/make (default: 8)
  --apply-patches       Force applying patches/*.patch inside the Docker build
  --no-apply-patches    Skip applying patches/*.patch (use when --src is already patched)
  --no-pdf              Build without libpdfium.so (WITH_PDF=0)
  --no-video            Build without FFmpeg / libtfvideo.so (WITH_VIDEO=0)
  --trivy               Run aquasec/trivy:0.76.1 CRITICAL,HIGH vuln scan after build
  --no-cache            Pass --no-cache to docker build
  --dry-run             Compute PATCHES_HASH and print build plan without building
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src) SRC_DIR="$2"; shift 2 ;;
    --patches) PATCHES_DIR="$2"; shift 2 ;;
    --tf-ref) TF_REF="$2"; shift 2 ;;
    --tag) IMAGE="$2"; shift 2 ;;
    --builder) BUILDER_IMAGE="$2"; shift 2 ;;
    --runtime) RUNTIME_IMAGE="$2"; shift 2 ;;
    --zig-tarball) ZIG_TARBALL="$2"; shift 2 ;;
    --jobs) BUILD_JOBS="$2"; shift 2 ;;
    --apply-patches) APPLY_PATCHES="1"; shift ;;
    --no-apply-patches) APPLY_PATCHES="0"; shift ;;
    --no-pdf) WITH_PDF="0"; shift ;;
    --no-video) WITH_VIDEO="0"; shift ;;
    --trivy) RUN_TRIVY=1; shift ;;
    --no-cache) NO_CACHE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "build-image.sh: unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

log()  { printf '[build-image] %s\n' "$*"; }
warn() { printf '[build-image] WARN: %s\n' "$*" >&2; }
die()  { printf '[build-image] ERROR: %s\n' "$*" >&2; exit 1; }

[[ -n "$SRC_DIR" && -d "$SRC_DIR" ]] || die "TensorFold checkout directory missing: ${SRC_DIR:-unset} (pass --src DIR)"
[[ -f "$SRC_DIR/build.zig" ]] || die "$SRC_DIR does not look like a TensorFold checkout (missing build.zig)"

if [[ -z "$TF_REF" ]]; then
  if git -C "$SRC_DIR" rev-parse --verify HEAD >/dev/null 2>&1; then
    TF_REF=$(git -C "$SRC_DIR" rev-parse HEAD)
  else
    die "cannot determine TF_REF from $SRC_DIR (pass --tf-ref REF)"
  fi
fi

PATCH_FILES=()
if [[ -d "$PATCHES_DIR" ]]; then
  while IFS= read -r -d '' f; do
    PATCH_FILES+=("$f")
  done < <(find "$PATCHES_DIR" -maxdepth 1 -type f -name '*.patch' -print0 | LC_ALL=C sort -z)
fi

# Auto-detect whether --src still needs patches applied or is already a patched branch.
if [[ "$APPLY_PATCHES" == "auto" ]]; then
  if (( ${#PATCH_FILES[@]} == 0 )); then
    APPLY_PATCHES=0
  elif git -C "$SRC_DIR" apply --check "${PATCH_FILES[@]}" >/dev/null 2>&1; then
    APPLY_PATCHES=1
  else
    REV_PATCHES=()
    for (( _i=${#PATCH_FILES[@]}-1; _i>=0; _i-- )); do
      REV_PATCHES+=("${PATCH_FILES[$_i]}")
    done
    if git -C "$SRC_DIR" apply --reverse --check "${REV_PATCHES[@]}" >/dev/null 2>&1; then
      APPLY_PATCHES=0
    else
      die "patches in $PATCHES_DIR neither apply cleanly nor reverse cleanly against $SRC_DIR; pass --apply-patches or --no-apply-patches"
    fi
  fi
fi

# Deterministic PATCHES_HASH: sha256sum of sorted patches + TF_REF, first 12 hex chars (the image label tf.patches).
PATCHES_HASH=$({
  if (( ${#PATCH_FILES[@]} > 0 )); then
    cat "${PATCH_FILES[@]}"
  fi
  printf '%s\n' "$TF_REF"
} | sha256sum | cut -c1-12)

DOCKERFILE="$SCRIPT_DIR/Dockerfile"
if (( FALLBACK )); then
  DOCKERFILE="$SCRIPT_DIR/Dockerfile.fallback"
fi
[[ -f "$DOCKERFILE" ]] || die "Dockerfile not found: $DOCKERFILE"

if [[ -n "$ZIG_TARBALL" ]]; then
  [[ -f "$ZIG_TARBALL" ]] || die "Zig tarball not found: $ZIG_TARBALL"
fi

if (( DRY_RUN )); then
  log "DRY RUN"
  log "  Dockerfile:    $DOCKERFILE"
  log "  Image tag:     $IMAGE"
  log "  Builder:       $BUILDER_IMAGE"
  if (( ! FALLBACK )); then
    log "  Runtime:       $RUNTIME_IMAGE"
  fi
  log "  Source:        $SRC_DIR (TF_REF=$TF_REF)"
  log "  Patches (${#PATCH_FILES[@]}):  ${PATCHES_DIR} (APPLY_PATCHES=$APPLY_PATCHES, PATCHES_HASH=$PATCHES_HASH)"
  log "  Build jobs:    $BUILD_JOBS (SM=$SM_TARGETS, WITH_PDF=$WITH_PDF, WITH_VIDEO=$WITH_VIDEO)"
  exit 0
fi

# Memory safety guard so parallel nvcc/zig builds never OOM a co-resident Spark workload.
mem_avail_gib=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
if (( mem_avail_gib < MEM_FLOOR_GIB )); then
  msg="only ${mem_avail_gib} GiB MemAvailable (floor MEM_FLOOR_GIB=${MEM_FLOOR_GIB})"
  if [[ "$MEM_CHECK" == "0" ]]; then
    warn "$msg (continuing because MEM_CHECK=0)"
  else
    die "$msg; stop other work or set MEM_CHECK=0"
  fi
fi
log "Memory: ${mem_avail_gib} GiB MemAvailable (floor ${MEM_FLOOR_GIB} GiB), BUILD_JOBS=${BUILD_JOBS}"

command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon"

ctx=$(mktemp -d "${TMPDIR:-/tmp}/tf-build.XXXXXX")
trap 'rm -rf -- "$ctx"' EXIT
mkdir -p "$ctx/src" "$ctx/patches" "$ctx/vendor"

log "Staging TensorFold source (${TF_REF:0:12}) into build context"
tar -C "$SRC_DIR" --exclude='.git' --exclude='.zig-cache' --exclude='zig-out' -cf - . | tar -C "$ctx/src" -xf -
if (( ${#PATCH_FILES[@]} > 0 )); then
  cp -- "${PATCH_FILES[@]}" "$ctx/patches/"
fi
if [[ -n "$ZIG_TARBALL" ]]; then
  cp -- "$ZIG_TARBALL" "$ctx/vendor/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"
fi

BUILD_ARGS=(
  -f "$DOCKERFILE"
  -t "$IMAGE"
  --build-arg "BUILDER_IMAGE=$BUILDER_IMAGE"
  --build-arg "ZIG_VERSION=$ZIG_VERSION"
  --build-arg "BUILD_JOBS=$BUILD_JOBS"
  --build-arg "SM_TARGETS=$SM_TARGETS"
  --build-arg "WITH_PDF=$WITH_PDF"
  --build-arg "WITH_VIDEO=$WITH_VIDEO"
  --build-arg "APPLY_PATCHES=$APPLY_PATCHES"
  --build-arg "TF_REF=$TF_REF"
  --build-arg "PATCHES_HASH=$PATCHES_HASH"
  --build-arg "TF_VERSION=$TF_VERSION"
)
if (( ! FALLBACK )); then
  BUILD_ARGS+=(--build-arg "RUNTIME_IMAGE=$RUNTIME_IMAGE")
fi
if (( NO_CACHE )); then
  BUILD_ARGS+=(--no-cache)
fi

log "Building $IMAGE using $(basename "$DOCKERFILE") (PATCHES_HASH=$PATCHES_HASH, APPLY_PATCHES=$APPLY_PATCHES)"
DOCKER_BUILDKIT=1 docker build "${BUILD_ARGS[@]}" "$ctx"

built_patches=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE")
[[ "$built_patches" == "$PATCHES_HASH" ]] || die "built image label tf.patches=$built_patches != $PATCHES_HASH"
log "Built $IMAGE (tf.patches=$built_patches, tf.ref=$TF_REF)"

if (( RUN_TRIVY )); then
  log "Scanning $IMAGE with aquasec/trivy:0.76.1 (CRITICAL,HIGH)"
  docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
    aquasec/trivy:0.76.1 image --scanners vuln --severity CRITICAL,HIGH "$IMAGE"
fi
