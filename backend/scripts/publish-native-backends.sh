#!/usr/bin/env bash
# Build the native backends for every GPU/CPU and publish them (see
# backend/Dockerfile.backend-native). Same commits as production by default.
#
#   GHCR_TOKEN=$(gh auth token) GHCR_USER=<user> backend/scripts/publish-native-backends.sh [backend...]
#
# Without arguments: llamacpp_mks llama_cpp whisper_cpp, plus the Vulkan
# builds for AMD nodes (llamacpp_mks-vulkan llama_cpp-vulkan). The ROCm builds
# (llamacpp_mks-rocm llama_cpp-rocm: ~20 GB of build image, ~1 h each) are
# only built when named. Any of them can be named alone.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GHCR_TOKEN:?set GHCR_TOKEN (e.g. \$(gh auth token))}"

build() {  # backend repo ref script bins cuda [flavor]
    local backend=$1 flavor=${7:-cuda} tag=$1 extra=()
    if [ "$flavor" = vulkan ]; then
        tag="$1-$flavor"
        # Built on the runtime's Debian (glibc), with Mesa RADV bundled.
        extra=(--build-arg FLAVOR="$flavor" --build-arg BUILD_IMAGE=debian:bookworm)
    elif [ "$flavor" = rocm ]; then
        tag="$1-$flavor"
        extra=(--build-arg FLAVOR="$flavor" --build-arg BUILD_IMAGE="$ROCM_IMAGE")
    fi
    echo "=== ${tag}"
    docker build -f Dockerfile.backend-native \
        --build-arg BACKEND="$1" --build-arg GIT_REPO="$2" --build-arg GIT_REF="$3" \
        --build-arg SCRIPT="$4" --build-arg BINS="$5" --build-arg CUDA="$6" \
        "${extra[@]}" -t "ocabra-backend-build:${tag}" .
    docker run --rm -e GHCR_TOKEN -e GHCR_USER -e BACKEND_OCI_REPOSITORY \
        "ocabra-backend-build:${tag}"
}

MKS_REPO=https://github.com/makespacemadrid/llama.cpp-mks
MKS_REF="${LLAMACPP_MKS_REF:-7ccc9a612f55fbbeeac38284d5d8f3cd1ba4dd75}"
LLAMA_REPO=https://github.com/ggml-org/llama.cpp
LLAMA_REF="${LLAMA_CPP_REF:-e339c7d31d5c8eeba9d874277289071a4600c6f3}"
ROCM_IMAGE="${ROCM_IMAGE:-rocm/dev-ubuntu-22.04:7.2.4-complete}"

for backend in "${@:-llamacpp_mks llama_cpp whisper_cpp llamacpp_mks-vulkan llama_cpp-vulkan}"; do
  for b in $backend; do
    case "$b" in
        llamacpp_mks) build llamacpp_mks "$MKS_REPO" "$MKS_REF" \
            install_llama_cpp.sh "server=bin/llama-server" ON ;;
        llama_cpp) build llama_cpp "$LLAMA_REPO" "$LLAMA_REF" \
            install_llama_cpp.sh "server=bin/llama-server" ON ;;
        llamacpp_mks-vulkan) build llamacpp_mks "$MKS_REPO" "$MKS_REF" \
            install_llama_cpp.sh "server=bin/llama-server" OFF vulkan ;;
        llama_cpp-vulkan) build llama_cpp "$LLAMA_REPO" "$LLAMA_REF" \
            install_llama_cpp.sh "server=bin/llama-server" OFF vulkan ;;
        llamacpp_mks-rocm) build llamacpp_mks "$MKS_REPO" "$MKS_REF" \
            install_llama_cpp.sh "server=bin/llama-server" OFF rocm ;;
        llama_cpp-rocm) build llama_cpp "$LLAMA_REPO" "$LLAMA_REF" \
            install_llama_cpp.sh "server=bin/llama-server" OFF rocm ;;
        whisper_cpp) build whisper_cpp https://github.com/ggerganov/whisper.cpp \
            "${WHISPER_CPP_REF:-aba02defd6bb6ff5de63721c21e3456645c153e2}" \
            install_whispercpp.sh "server=bin/whisper-server cli=bin/whisper-cli quantize=bin/whisper-quantize" OFF ;;
        *) echo "unknown native backend: $b" >&2; exit 2 ;;
    esac
  done
done
