#!/usr/bin/env bash
# oCabra — first-run installation (and safe re-run) for Linux and Windows/WSL2.
#
#   bash setup.sh                  # published images if this checkout is a release, else build
#   bash setup.sh --images         # always the published images of this version
#   bash setup.sh --build          # always build the images from this checkout
#   bash setup.sh --with-services  # also the optional UI/model services
#   bash setup.sh --cpu            # no NVIDIA GPU: models run in RAM (slow)
#   bash setup.sh --amd            # AMD Radeon: llama.cpp on the GPU via Vulkan
#                                  # (chosen by itself with an AMD card and no nvidia-smi)
#   bash setup.sh --with-ollama    # also start an Ollama daemon (optional)
#   bash setup.sh --yes            # no questions (defaults; generated admin password)
#
# Environment overrides for unattended installs (only used when .env is new):
#   OCABRA_MODELS_ROOT   host folder for models (absolute path)
#   OCABRA_ADMIN_USER / OCABRA_ADMIN_PASS
#   OCABRA_HTTP_PORT     host port of the panel and the API (8484)
#
# Re-running it is safe: it keeps every value already in .env and only fills
# what is missing.
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
err()   { echo -e "${RED}[ERROR]${NC} $*"; }
fatal() { err "$@"; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

IMAGE_REPO="${OCABRA_IMAGE_REPO:-ghcr.io/successbyfailure}"
MODE=auto
WITH_SERVICES=false
ASSUME_YES=false
CPU_ONLY=false
AMD_GPU=false
WITH_OLLAMA=false
for arg in "$@"; do
    case "$arg" in
        --with-services) WITH_SERVICES=true ;;
        --cpu) CPU_ONLY=true ;;
        --amd) AMD_GPU=true ;;
        --with-ollama) WITH_OLLAMA=true ;;
        --images) MODE=images ;;
        --build) MODE=build ;;
        -y|--yes|--non-interactive) ASSUME_YES=true ;;
        -h|--help)
            sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) fatal "Unknown option: $arg (see bash setup.sh --help)" ;;
    esac
done

# Questions go to the terminal even under `curl … | bash` (stdin is the pipe).
TTY=""
if ! $ASSUME_YES; then
    if [ -t 0 ]; then TTY=/dev/stdin
    elif { : </dev/tty; } 2>/dev/null; then TTY=/dev/tty
    fi
fi
# ask VAR "Prompt" default [secret]
ask() {
    local __var="$1" prompt="$2" default="$3" secret="${4:-}" reply=""
    if [ -n "$TTY" ]; then
        if [ -n "$secret" ]; then
            read -rsp "$(echo -e "${CYAN}${prompt}${NC} [${default:-generated}]: ")" reply <"$TTY" || true
            echo
        else
            read -rp "$(echo -e "${CYAN}${prompt}${NC} [${default}]: ")" reply <"$TTY" || true
        fi
    fi
    printf -v "$__var" '%s' "${reply:-$default}"
}

IS_WSL=false
if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; then
    IS_WSL=true
fi

env_value() {
    local key="$1"
    [ -f .env ] || return 0
    awk -v key="$key" 'index($0, key "=") == 1 {sub(/^[^=]*=/, ""); value=$0} END {print value}' .env
}

set_env_value() {
    local key="$1" value="$2" tmp_file
    tmp_file="$(mktemp "./.env.XXXXXX")"
    awk -v key="$key" -v value="$value" '
        BEGIN {found=0}
        index($0, key "=") == 1 {if (!found) print key "=" value; found=1; next}
        {print}
        END {if (!found) print key "=" value}
    ' .env >"$tmp_file"
    chmod --reference=.env "$tmp_file" 2>/dev/null || true
    mv "$tmp_file" .env
}

random_hex() {
    local bytes="${1:-32}"
    if command -v python3 >/dev/null 2>&1; then
        python3 -c "import secrets; print(secrets.token_hex(${bytes}))"
    elif command -v openssl >/dev/null 2>&1; then
        openssl rand -hex "$bytes"
    else
        head -c "$bytes" /dev/urandom | od -An -tx1 | tr -d ' \n'
    fi
}

urlencode() {
    local value="$1"
    if command -v python3 >/dev/null 2>&1; then
        VALUE_TO_ENCODE="$value" python3 -c \
            'import os, urllib.parse; print(urllib.parse.quote(os.environ["VALUE_TO_ENCODE"], safe=""))'
    else
        printf '%s' "$value"
    fi
}

# Is <repo>:<tag> published (anonymous pull, as a fresh install does it)?
ghcr_has_tag() {
    local repo="$1" tag="$2" token
    case "$IMAGE_REPO" in ghcr.io/*) ;; *) return 1 ;; esac
    local path="${IMAGE_REPO#ghcr.io/}/${repo}"
    token="$(curl -fsS "https://ghcr.io/token?scope=repository:${path}:pull" 2>/dev/null \
        | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')" || return 1
    [ -n "$token" ] || return 1
    curl -fsSI -o /dev/null \
        -H "Authorization: Bearer ${token}" \
        -H "Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json" \
        "https://ghcr.io/v2/${path}/manifests/${tag}" 2>/dev/null
}

port_in_use() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

echo -e "\n${BOLD}=== oCabra Setup ===${NC}\n"
if $IS_WSL; then
    info "WSL2 detected; enabling Windows-compatible installation defaults."
    # A Windows drive (/mnt/c, /mnt/j…) can't hold Linux permissions: Postgres
    # refuses to start («could not change permissions of directory»), the api
    # (uid 1000) can't own its data, and Docker is very slow there.
    case "$(pwd -P)" in
        /mnt/[a-zA-Z]|/mnt/[a-zA-Z]/*)
            fatal "oCabra is on a Windows drive ($(pwd -P)). Clone it inside WSL instead, e.g.:
         mkdir -p ~/src && cd ~/src && git clone https://github.com/successbyfailure/ocabra && cd ocabra && bash setup.sh"
            ;;
    esac
fi

# --- Requirements ------------------------------------------------------------
command -v docker >/dev/null 2>&1 || fatal "Docker is not installed. See https://docs.docker.com/engine/install/"
if ! docker info >/dev/null 2>&1; then
    if [ -S /var/run/docker.sock ] && [ ! -w /var/run/docker.sock ]; then
        fatal "Your user cannot use Docker. Add it to the docker group and open a new session:
         sudo usermod -aG docker \$USER && newgrp docker"
    fi
    fatal "The Docker daemon is not reachable. Start Docker Desktop or Docker Engine (sudo systemctl start docker)."
fi
ok "Docker found: $(docker --version)"

docker compose version >/dev/null 2>&1 \
    || fatal "Docker Compose v2.30+ is required. See https://docs.docker.com/compose/install/"
COMPOSE=(docker compose)
COMPOSE_VERSION="$(docker compose version --short | sed 's/^v//')"
if [ "$(printf '%s\n' 2.30.0 "$COMPOSE_VERSION" | sort -V | head -1)" != "2.30.0" ]; then
    fatal "Docker Compose 2.30+ is required for portable GPU requests (found ${COMPOSE_VERSION})."
fi
ok "Docker Compose found: ${COMPOSE_VERSION}"
command -v curl >/dev/null 2>&1 || fatal "curl is required by the setup health check."

# AMD cards the amdgpu driver exposes: "pci-slot,MiB,device-id" per line.
# Integrated GPUs (a small carve-out next to a discrete card) are left out,
# as oCabra and llama.cpp's Vulkan backend do (core/amd_gpu.py).
amd_gpu_rows() {
    local card dev total rows="" big=0
    for card in /sys/class/drm/card[0-9]*; do
        case "$(basename "$card")" in *-*) continue ;; esac
        dev="$card/device"
        [ "$(cat "$dev/vendor" 2>/dev/null)" = "0x1002" ] || continue
        total="$(cat "$dev/mem_info_vram_total" 2>/dev/null)" || continue
        total=$(( total / 1048576 ))
        [ "$total" -ge 2048 ] && big=1
        rows="${rows}$(basename "$(readlink -f "$dev")"),${total},$(cat "$dev/device" 2>/dev/null)"$'\n'
    done
    if [ "$big" = 1 ]; then
        printf '%s' "$rows" | awk -F, '$2 >= 2048' | sort -u
    else
        printf '%s' "$rows" | sort -u
    fi
}
if ! $CPU_ONLY && ! $AMD_GPU && ! command -v nvidia-smi >/dev/null 2>&1 \
        && [ ! -x /usr/lib/wsl/lib/nvidia-smi ] && [ -n "$(amd_gpu_rows)" ]; then
    info "No NVIDIA driver, but an AMD GPU: installing for AMD (llama.cpp via Vulkan)."
    AMD_GPU=true
fi
$AMD_GPU && $CPU_ONLY && fatal "--amd and --cpu cannot go together."

if $AMD_GPU; then
    $WITH_SERVICES && fatal "--with-services needs an NVIDIA GPU (ComfyUI, TRELLIS.2…): drop it."
    AMD_ROWS="$(amd_gpu_rows)"
    [ -n "$AMD_ROWS" ] || fatal "No AMD GPU found in /sys/class/drm (is the amdgpu driver loaded?)."
    ls /dev/dri/renderD* >/dev/null 2>&1 \
        || fatal "/dev/dri has no render nodes: the amdgpu kernel driver is not loaded."
    # The group that owns the render nodes on this host (numeric: the
    # container has no such group name), plus video for older setups.
    RENDER_GID="$(stat -c %g "$(ls /dev/dri/renderD* | head -1)")"
    # A second group must differ from the first (compose rejects repeated
    # group_add items): video, else the owner of /dev/kfd (ROCm), else the
    # container's own `video` group by name.
    VIDEO_GID="$(getent group video | cut -d: -f3)"
    KFD_GID="$( [ -e /dev/kfd ] && stat -c %g /dev/kfd || true)"
    if [ -z "$VIDEO_GID" ] || [ "$VIDEO_GID" = "$RENDER_GID" ]; then
        if [ -n "$KFD_GID" ] && [ "$KFD_GID" != "$RENDER_GID" ]; then
            VIDEO_GID="$KFD_GID"
        else
            VIDEO_GID=video
        fi
    fi
    GPU_ROWS="$(printf '%s\n' "$AMD_ROWS" | awk -F, 'NF {printf "%d, %s, AMD Radeon %s (%s)\n", n++, $2, $3, $1}')"
    GPU_COUNT="$(printf '%s\n' "$GPU_ROWS" | grep -c .)"
    BIGGEST_GPU="$(printf '%s\n' "$GPU_ROWS" | sort -t, -k2 -n -r | head -1 | cut -d, -f1 | tr -d ' ')"
    TOTAL_VRAM_MB="$(printf '%s\n' "$GPU_ROWS" | awk -F, '{s+=$2} END {print s+0}')"
    ok "AMD GPU(s) found; render nodes owned by group ${RENDER_GID}"
elif $CPU_ONLY; then
    $WITH_SERVICES && fatal "--with-services needs a GPU (ComfyUI, TRELLIS.2…): drop it with --cpu."
    warn "CPU-only install: models run in RAM, much slower than on a GPU."
    GPU_ROWS=""; GPU_COUNT=0; BIGGEST_GPU=""; TOTAL_VRAM_MB=0
else
    # WSL exposes the Windows driver here even when nvidia-smi is not on PATH.
    NVIDIA_SMI="$(command -v nvidia-smi || true)"
    if [ -z "$NVIDIA_SMI" ] && [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
        NVIDIA_SMI=/usr/lib/wsl/lib/nvidia-smi
    fi
    [ -n "$NVIDIA_SMI" ] || fatal "nvidia-smi not found. Install the NVIDIA host driver (R580 or newer) first,
         or install without a GPU (models in RAM, slow): bash setup.sh --cpu"
    DRIVER_VERSION="$($NVIDIA_SMI --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')"
    ok "NVIDIA driver: ${DRIVER_VERSION}"
    # The published backends (llama.cpp, whisper.cpp…) are CUDA 13 builds: an
    # older driver sees the GPU but every model fails to load.
    if [ "${DRIVER_VERSION%%.*}" -lt 580 ] 2>/dev/null; then
        warn "Driver ${DRIVER_VERSION} is older than R580 (CUDA 13). oCabra will start, but the"
        warn "inference backends will not run on the GPU until you update the driver."
    fi

    # Test the capability instead of looking for Linux-specific toolkit files.
    GPU_TEST_IMAGE="${OCABRA_GPU_TEST_IMAGE:-nvidia/cuda:12.4.1-base-ubuntu22.04}"
    info "Checking CUDA access from a Linux container..."
    if ! docker run --rm --gpus all "$GPU_TEST_IMAGE" nvidia-smi >/dev/null 2>&1; then
        if $IS_WSL; then
            fatal "Docker cannot access the GPU. Update WSL and the Windows NVIDIA driver, then enable Docker Desktop's WSL2 backend."
        fi
        fatal "Docker cannot access the GPU. Install the NVIDIA Container Toolkit, then:
             sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
    fi
    ok "CUDA is available inside Docker"

    # index, MiB, name — NVML order, the one oCabra uses.
    GPU_ROWS="$($NVIDIA_SMI --query-gpu=index,memory.total,name --format=csv,noheader,nounits)"
    GPU_COUNT="$(printf '%s\n' "$GPU_ROWS" | grep -c .)"
    BIGGEST_GPU="$(printf '%s\n' "$GPU_ROWS" | sort -t, -k2 -n -r | head -1 | cut -d, -f1 | tr -d ' ')"
    TOTAL_VRAM_MB="$(printf '%s\n' "$GPU_ROWS" | awk -F, '{s+=$2} END {print s+0}')"
fi
RAM_MB="$(awk '/^MemTotal:/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0)"
info "Detected hardware:"
[ -z "$GPU_ROWS" ] || printf '%s\n' "$GPU_ROWS" | while IFS=, read -r idx mem name; do
    printf '      GPU %s: %s (%s GB)\n' "$(echo "$idx" | tr -d ' ')" "$(echo "$name" | sed 's/^ *//')" "$(( ${mem// /} / 1024 ))"
done
echo "      RAM: $(( RAM_MB / 1024 )) GB"

# --- .env --------------------------------------------------------------------
ENV_CREATED=false
if [ ! -f .env ]; then
    cp .env.example .env
    chmod 600 .env
    ENV_CREATED=true
    ok ".env created from .env.example"
fi

if $IS_WSL; then
    set_env_value THERMAL_CAP_ENABLED false
    set_env_value GPU_THROTTLE_ENABLED false
fi

# Where models go. Default: inside this installation (data/ai-models), like
# everything else; a machine whose disks call for another place (the hub keeps
# them on /docker/ai-models) says so here or in .env. Asked once, on a new
# .env: it needs the disk space (tens to hundreds of GB) and is not moved
# easily later. Always written as an absolute path: compose mounts it and the
# TensorRT-LLM builds hand it to a sibling container.
LEGACY_MODELS_ROOT=/docker/ai-models
LEGACY_ACESTEP_ROOT=/docker/ACE-Step-1.5
if $ENV_CREATED; then
    default_root="${OCABRA_MODELS_ROOT:-${SCRIPT_DIR}/data/ai-models}"
    ask models_root "Folder for models (needs plenty of disk)" "$default_root"
    case "$models_root" in /*) ;; *) models_root="$(pwd -P)/${models_root}" ;; esac
    set_env_value AI_MODELS_ROOT "$models_root"
elif [ -z "$(env_value AI_MODELS_ROOT)" ]; then
    # An older .env that relied on compose's former default (/docker/ai-models):
    # keep it when that folder has models, so they do not "disappear".
    if [ -n "$(ls -A "$LEGACY_MODELS_ROOT/ocabra/models" 2>/dev/null)" ]; then
        set_env_value AI_MODELS_ROOT "$LEGACY_MODELS_ROOT"
    else
        set_env_value AI_MODELS_ROOT "${SCRIPT_DIR}/data/ai-models"
    fi
fi
if [ -z "$(env_value ACESTEP_ROOT)" ]; then
    if ! $ENV_CREATED && [ -d "$LEGACY_ACESTEP_ROOT/checkpoints" ] && [ -n "$(ls -A "$LEGACY_ACESTEP_ROOT/checkpoints" 2>/dev/null)" ]; then
        set_env_value ACESTEP_ROOT "$LEGACY_ACESTEP_ROOT"
    else
        set_env_value ACESTEP_ROOT "${SCRIPT_DIR}/data/ACE-Step-1.5"
    fi
fi

if $ENV_CREATED && [ -n "${OCABRA_HTTP_PORT:-}" ]; then
    set_env_value OCABRA_HTTP_PORT "$OCABRA_HTTP_PORT"
fi

[ -n "$(env_value JWT_SECRET)" ] || set_env_value JWT_SECRET "$(random_hex 32)"
[ -n "$(env_value GATEWAY_SERVICE_TOKEN)" ] || set_env_value GATEWAY_SERVICE_TOKEN "$(random_hex 32)"
[ -n "$(env_value REDIS_PASSWORD)" ] || set_env_value REDIS_PASSWORD "$(random_hex 32)"
[ -n "$(env_value OCABRA_SECRETS_KEY)" ] || set_env_value OCABRA_SECRETS_KEY "$(random_hex 32)"

# First admin: only used while the database has no users. Never left at the
# compose default (ocabra/ocabra): without a terminal it is generated and
# shown at the end.
GENERATED_ADMIN_PASS=""
if [ -z "$(env_value OCABRA_ADMIN_PASS)" ] && [ -z "$(ls -A ./data/postgres_data 2>/dev/null)" ]; then
    admin_user_default="${OCABRA_ADMIN_USER:-$(env_value OCABRA_ADMIN_USER)}"
    ask admin_user "Admin username" "${admin_user_default:-ocabra}"
    admin_pass="${OCABRA_ADMIN_PASS:-}"
    [ -n "$admin_pass" ] || ask admin_pass "Admin password" "" secret
    if [ -z "$admin_pass" ]; then
        admin_pass="$(random_hex 12)"
        GENERATED_ADMIN_PASS="$admin_pass"
    fi
    set_env_value OCABRA_ADMIN_USER "$admin_user"
    set_env_value OCABRA_ADMIN_PASS "$admin_pass"
fi

POSTGRES_USER="$(env_value POSTGRES_USER)"; POSTGRES_USER="${POSTGRES_USER:-ocabra}"
POSTGRES_DB="$(env_value POSTGRES_DB)"; POSTGRES_DB="${POSTGRES_DB:-ocabra}"
POSTGRES_PASSWORD="$(env_value POSTGRES_PASSWORD)"
# Postgres only takes the password when it creates the database: once
# data/postgres_data exists, a new one in .env would lock the api out.
if [ -n "$(ls -A ./data/postgres_data 2>/dev/null)" ]; then
    POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-ocabra}"   # empty = compose default
elif [ -z "$POSTGRES_PASSWORD" ] || [ "$POSTGRES_PASSWORD" = "change_me_in_production" ]; then
    POSTGRES_PASSWORD="$(random_hex 24)"
    set_env_value POSTGRES_PASSWORD "$POSTGRES_PASSWORD"
fi
ENCODED_POSTGRES_PASSWORD="$(urlencode "$POSTGRES_PASSWORD")"
set_env_value DATABASE_URL \
    "postgresql+asyncpg://${POSTGRES_USER}:${ENCODED_POSTGRES_PASSWORD}@postgres:5432/${POSTGRES_DB}"

# GPU defaults point at GPU 1 (the 3090 of the reference host). On another
# machine that GPU may not exist (one GPU = only index 0): use the one with
# the most VRAM, only for keys .env does not set yet.
if [ -n "$BIGGEST_GPU" ]; then
    for key in DEFAULT_GPU_INDEX ACESTEP_PREFERRED_GPU UNSLOTH_PREFERRED_GPU \
               COMFYUI_PREFERRED_GPU A1111_PREFERRED_GPU TRELLIS2_PREFERRED_GPU; do
        [ -n "$(env_value "$key")" ] || set_env_value "$key" "$BIGGEST_GPU"
    done
fi
# Without a GPU: compose drops the GPU requests (docker-compose.cpu.yml, read
# by every `docker compose` here through COMPOSE_FILE) and hw-monitor does not
# try power limits or thermal caps.
# With an AMD GPU: the same plus docker-compose.amd.yml, which hands /dev/dri
# to the api with the host's render/video groups, and docker-compose.rocm.yml
# (/dev/kfd, for the ROCm build of llama.cpp) when the host has /dev/kfd.
AMD_COMPOSE_FILE="docker-compose.yml:docker-compose.cpu.yml:docker-compose.amd.yml"
CURRENT_COMPOSE_FILE="$(env_value COMPOSE_FILE)"
WAS_AMD=false
case "$CURRENT_COMPOSE_FILE" in "$AMD_COMPOSE_FILE"*) WAS_AMD=true ;; esac
if $CPU_ONLY; then
    $WAS_AMD \
        && warn "This install used the AMD GPU; switching it to CPU only."
    set_env_value COMPOSE_FILE "docker-compose.yml:docker-compose.cpu.yml"
    set_env_value THERMAL_CAP_ENABLED false
    set_env_value GPU_THROTTLE_ENABLED false
elif $AMD_GPU; then
    if [ -e /dev/kfd ]; then
        set_env_value COMPOSE_FILE "$AMD_COMPOSE_FILE:docker-compose.rocm.yml"
    else
        warn "No /dev/kfd on this host: llama.cpp will use Vulkan (the ROCm build needs it)."
        set_env_value COMPOSE_FILE "$AMD_COMPOSE_FILE"
    fi
    set_env_value OCABRA_RENDER_GID "$RENDER_GID"
    set_env_value OCABRA_VIDEO_GID "$VIDEO_GID"
    # amdgpu's power cap cannot be set from the containers.
    set_env_value THERMAL_CAP_ENABLED false
    set_env_value GPU_THROTTLE_ENABLED false
elif [ "$(env_value COMPOSE_FILE)" = "docker-compose.yml:docker-compose.cpu.yml" ]; then
    fatal "This install was set up without a GPU (COMPOSE_FILE in .env). Re-run with --cpu,
         or remove that line from .env to use the GPU."
elif $WAS_AMD; then
    fatal "This install was set up for an AMD GPU (COMPOSE_FILE in .env). Re-run with --amd,
         or remove that line from .env to use an NVIDIA GPU."
fi

AI_MODELS_ROOT="$(env_value AI_MODELS_ROOT)"
ACESTEP_ROOT="$(env_value ACESTEP_ROOT)"
HTTP_PORT="$(env_value OCABRA_HTTP_PORT)"; HTTP_PORT="${HTTP_PORT:-8484}"

# The api runs as this uid (not root, since v0.106.2) and must own what it
# writes: the folders below, created by this script as the current user.
if [ -z "$(env_value OCABRA_UID)" ]; then
    set_env_value OCABRA_UID "$(id -u)"
    set_env_value OCABRA_GID "$(id -g)"
fi
OCABRA_UID="$(env_value OCABRA_UID)"
OCABRA_GID="$(env_value OCABRA_GID)"; OCABRA_GID="${OCABRA_GID:-$OCABRA_UID}"

info "Creating data directories..."
# Every host folder compose bind-mounts: one Docker has to create itself
# belongs to root and the api cannot write there.
dirs=(
    ./data/postgres_data ./data/openai_files ./data/image_outputs ./data/benchmarks ./data/ollama
    ./data/training ./data/tts_cache ./data/realtime
    ./caddy/caddy_data ./caddy/caddy_config
    "$AI_MODELS_ROOT/ocabra/models" "$AI_MODELS_ROOT/ocabra/hf_cache"
    "$AI_MODELS_ROOT/ollama/models" "$ACESTEP_ROOT/checkpoints"
)
for directory in "${dirs[@]}"; do
    mkdir -p "$directory" || fatal "Cannot create $directory; choose writable AI_MODELS_ROOT/ACESTEP_ROOT paths in .env."
done
foreign=()
for directory in "${dirs[@]}"; do
    case "$directory" in ./data/postgres_data|./caddy/*) continue ;; esac
    [ "$(stat -c %u "$directory")" = "$OCABRA_UID" ] || foreign+=("$directory")
done
if [ "${#foreign[@]}" -gt 0 ]; then
    warn "Not owned by uid $OCABRA_UID, the api cannot write there: ${foreign[*]}"
    warn "Fix it with: OCABRA_UID=$OCABRA_UID OCABRA_GID=$OCABRA_GID backend/scripts/chown-api-data.sh"
fi
ok "Data directories ready"
FREE_GB="$(df -Pk "$AI_MODELS_ROOT/ocabra/models" | awk 'NR==2 {print int($4/1048576)}')"
if [ "${FREE_GB:-0}" -lt 50 ]; then
    warn "Only ${FREE_GB} GB free for models in $AI_MODELS_ROOT (downloads need 30 GB free to start)."
else
    ok "${FREE_GB} GB free for models in $AI_MODELS_ROOT"
fi

# --- Images: published or built ----------------------------------------------
APP_VERSION="$(sed -n 's/^APP_VERSION = "\(.*\)"$/\1/p' backend/ocabra/config.py)"
[ -n "$APP_VERSION" ] || fatal "Cannot read APP_VERSION from backend/ocabra/config.py."
if [ "$MODE" = auto ]; then
    if [ -n "$(env_value OCABRA_API_IMAGE)" ]; then
        MODE=images   # already on published images (the updater moves them)
    elif [ "$(git describe --tags --exact-match HEAD 2>/dev/null || true)" = "v${APP_VERSION}" ] \
         && [ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] \
         && ghcr_has_tag ocabra-api "$APP_VERSION" && ghcr_has_tag ocabra-frontend "$APP_VERSION"; then
        MODE=images
    else
        MODE=build
    fi
fi
if [ "$MODE" = images ] && [ -z "$(env_value OCABRA_API_IMAGE)" ]; then
    ghcr_has_tag ocabra-api "$APP_VERSION" \
        || fatal "Version ${APP_VERSION} is not published at ${IMAGE_REPO}. Check out a release (git checkout vX.Y.Z) or use --build."
    set_env_value OCABRA_API_IMAGE "${IMAGE_REPO}/ocabra-api:${APP_VERSION}"
    set_env_value OCABRA_FRONTEND_IMAGE "${IMAGE_REPO}/ocabra-frontend:${APP_VERSION}"
fi
# hw-monitor is published from 0.162.0 on; older releases still build it.
if [ "$MODE" = images ] && [ -z "$(env_value OCABRA_HW_MONITOR_IMAGE)" ] \
   && ghcr_has_tag ocabra-hw-monitor "$APP_VERSION"; then
    set_env_value OCABRA_HW_MONITOR_IMAGE "${IMAGE_REPO}/ocabra-hw-monitor:${APP_VERSION}"
fi
if [ "$MODE" = images ]; then
    info "Using published images: $(env_value OCABRA_API_IMAGE)"
else
    info "Building images from this checkout (${APP_VERSION})."
fi

"${COMPOSE[@]}" config -q || fatal "docker-compose.yml is not valid with the current .env."

# Ollama is optional (compose profile «ollama»): oCabra downloads the Ollama
# library itself and llama.cpp serves it. --with-ollama, or an install whose
# .env already enables it, starts the daemon too; otherwise it can be
# installed later from Backends.
if $WITH_OLLAMA; then
    set_env_value COMPOSE_PROFILES ollama
    set_env_value OLLAMA_ENABLED true
fi
CORE_SERVICES=(api docker-agent frontend postgres redis hw-monitor caddy)
if [ "$(env_value OLLAMA_ENABLED)" = "true" ] || [[ "$(env_value COMPOSE_PROFILES)" == *ollama* ]]; then
    CORE_SERVICES+=(ollama)
fi
# ollama is the official image as is (no build:); `up -d` pulls it.
BUILD_SERVICES=()
PULL_SERVICES=(postgres redis caddy)
[[ " ${CORE_SERVICES[*]} " == *" ollama "* ]] && PULL_SERVICES+=(ollama)
if [ "$MODE" = images ]; then
    PULL_SERVICES+=(api docker-agent frontend)
else
    BUILD_SERVICES+=(api frontend)
fi
if [ -n "$(env_value OCABRA_HW_MONITOR_IMAGE)" ]; then
    PULL_SERVICES+=(hw-monitor)
else
    BUILD_SERVICES+=(hw-monitor)
fi
START_SERVICES=("${CORE_SERVICES[@]}")

if $WITH_SERVICES; then
    START_SERVICES+=(gateway unsloth-studio)
    BUILD_SERVICES+=(gateway)
    if [ -d ./TRELLIS.2 ]; then START_SERVICES+=(trellis2); BUILD_SERVICES+=(trellis2); fi
    if [ -d ./services/comfyui ]; then START_SERVICES+=(comfyui); BUILD_SERVICES+=(comfyui); fi
    if [ -d ./services/a1111 ]; then START_SERVICES+=(a1111); BUILD_SERVICES+=(a1111); fi
    if [ -f "$ACESTEP_ROOT/Dockerfile" ]; then START_SERVICES+=(acestep); BUILD_SERVICES+=(acestep); fi
fi

# Port check before pulling gigabytes: only a problem if it isn't ours.
if port_in_use "$HTTP_PORT" && [ -z "$("${COMPOSE[@]}" ps -q caddy 2>/dev/null)" ]; then
    fatal "Port ${HTTP_PORT} is already in use. Set another one in .env (OCABRA_HTTP_PORT=8585) and re-run."
fi

info "Pulling images: ${PULL_SERVICES[*]}"
"${COMPOSE[@]}" pull --policy missing "${PULL_SERVICES[@]}"
if [ "${#BUILD_SERVICES[@]}" -gt 0 ]; then
    info "Building images: ${BUILD_SERVICES[*]}"
    "${COMPOSE[@]}" build "${BUILD_SERVICES[@]}"
fi
ok "Docker images ready"

# The published api image owns /data/backends as uid 1000; the volume copies
# it on first use. Another uid must own it or no backend can be installed.
if [ "$MODE" = images ] && [ "$OCABRA_UID" != "1000" ]; then
    info "Giving the backends volume to uid ${OCABRA_UID}..."
    "${COMPOSE[@]}" run --rm --no-deps -u 0 --entrypoint chown api -R "${OCABRA_UID}:${OCABRA_GID}" /data/backends \
        || warn "Could not chown the backends volume; run backend/scripts/chown-api-data.sh"
fi

info "Starting oCabra services: ${START_SERVICES[*]}"
"${COMPOSE[@]}" up -d "${START_SERVICES[@]}"
ok "Containers started"

info "Waiting for the API (the first start applies the database migrations)..."
MAX_WAIT=180; ELAPSED=0
while [ "$ELAPSED" -lt "$MAX_WAIT" ]; do
    if curl -sf "http://localhost:${HTTP_PORT}/health" >/dev/null 2>&1; then break; fi
    sleep 3
    ELAPSED=$((ELAPSED + 3))
    printf '.'
done
echo

if [ "$ELAPSED" -ge "$MAX_WAIT" ]; then
    err "API did not become healthy within ${MAX_WAIT}s."
    "${COMPOSE[@]}" ps
    fatal "Inspect logs with: docker compose logs api docker-agent hw-monitor"
fi
ok "API is healthy"

if $IS_WSL; then
    warn "WSL2 GPU inference is enabled, but power limits and thermal caps are disabled."
    warn "Validate GPU ordering before relying on per-GPU placement on a multi-GPU Windows host."
fi

URL="http://localhost:${HTTP_PORT}"
echo -e "\n${BOLD}=== oCabra is running ===${NC}\n"
echo -e "  Panel:      ${GREEN}${URL}${NC}"
echo -e "  OpenAI API: ${GREEN}${URL}/v1${NC}"
echo -e "  Ollama API: ${GREEN}${URL}/api${NC}"
echo -e "  API docs:   ${GREEN}${URL}/docs${NC}\n"
if [ -n "$GENERATED_ADMIN_PASS" ]; then
    echo -e "  Login:      ${BOLD}$(env_value OCABRA_ADMIN_USER)${NC} / ${BOLD}${GENERATED_ADMIN_PASS}${NC}   (generated; also in .env as OCABRA_ADMIN_PASS)\n"
elif [ -n "$(env_value OCABRA_ADMIN_USER)" ]; then
    echo -e "  Login:      ${BOLD}$(env_value OCABRA_ADMIN_USER)${NC} (password: OCABRA_ADMIN_PASS in .env)\n"
fi
echo -e "  ${BOLD}Next steps${NC}"
if $CPU_ONLY; then
    echo -e "   1. ${BOLD}llama.cpp${NC} is being installed in the background, compiled for CPU (10–30 min; progress in ${BOLD}Backends${NC})."
elif $AMD_GPU; then
    echo -e "   1. ${BOLD}llama.cpp${NC} (Vulkan build for AMD) is being installed in the background (progress in ${BOLD}Backends${NC})."
else
    echo -e "   1. ${BOLD}llama.cpp${NC} is being installed in the background (a pre-built download; progress in ${BOLD}Backends${NC})."
fi
echo -e "   2. ${BOLD}Models → Get models${NC}: search a model; each result shows whether it fits this machine"
echo -e "      ($(( TOTAL_VRAM_MB / 1024 )) GB of VRAM on ${GPU_COUNT} GPU(s), $(( RAM_MB / 1024 )) GB of RAM)."
echo -e "   3. ${BOLD}API Keys${NC}: create a key and call ${URL}/v1/chat/completions.\n"
echo -e "  Back up ${BOLD}.env${NC}: OCABRA_SECRETS_KEY encrypts secrets stored in the database.\n"
echo -e "  ${BOLD}docker compose logs -f api${NC}   Follow API logs"
echo -e "  ${BOLD}docker compose ps${NC}            Show running services"
echo -e "  ${BOLD}docker compose down${NC}          Stop all services\n"
