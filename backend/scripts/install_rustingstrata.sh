#!/usr/bin/env bash
# RustingStrata (https://github.com/RustingStudio/RustingStrata) for the
# rustingstrata backend: the pinned release binary, checked by SHA-256, plus
# its license, and NVRTC from NVIDIA's PyPI wheel (the engine builds its CUDA
# kernels at run time and finds NVRTC by name; the api image has none).
#
# Uses RustingStrata by Vasyl Trefilov. RustingStrata License 1.0: the
# license and the author's credit travel with the binary (bin/LICENSE.md,
# bin/NOTICE).
#
# Env from BackendInstaller: BACKEND_DIR, BIN_DIR.
set -euo pipefail

RS_VERSION="${RUSTINGSTRATA_VERSION:-v1.8.7}"
RS_SHA256="${RUSTINGSTRATA_SHA256:-ba7d30672c1a47439484e503545dd946b38755db3fa9c2a24b8d76121ddbcf87}"
RS_URL="https://github.com/RustingStudio/RustingStrata/releases/download/${RS_VERSION}/rustingstrata-linux-x86_64"
RS_LICENSE_URL="https://raw.githubusercontent.com/RustingStudio/RustingStrata/${RS_VERSION}/LICENSE.md"
NVRTC_WHEEL="nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"
NVRTC_SHA256="a7756528852ef889772a84c6cd89d41dfa74667e24cca16bb31f8f061e3e9994"
NVRTC_URL="https://files.pythonhosted.org/packages/05/6b/32f747947df2da6994e999492ab306a903659555dddc0fbdeb9d71f75e52/${NVRTC_WHEEL}"

: "${BACKEND_DIR:?BACKEND_DIR not set}"
bin="${BACKEND_DIR}/bin"
work="$(mktemp -d "${BACKEND_DIR}/.rustingstrata-install.XXXXXX")"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin"

fetch() {  # url dest sha256
    curl -fsSL --retry 3 "$1" -o "$2"
    local actual
    actual="$(sha256sum "$2" | cut -d' ' -f1)"
    if [ "$actual" != "$3" ]; then
        echo "[install_rustingstrata] SHA-256 mismatch for $1: expected $3, got ${actual}" >&2
        exit 1
    fi
}

echo "[install_rustingstrata] downloading RustingStrata ${RS_VERSION}"
fetch "$RS_URL" "$work/bin/rustingstrata" "$RS_SHA256"
chmod +x "$work/bin/rustingstrata"
curl -fsSL --retry 3 "$RS_LICENSE_URL" -o "$work/bin/LICENSE.md"
cat >"$work/bin/NOTICE" <<EOF
Uses RustingStrata by Vasyl Trefilov.
RustingStrata ${RS_VERSION} - https://github.com/RustingStudio/RustingStrata
Distributed unmodified under the RustingStrata License 1.0 (LICENSE.md).
NVRTC (libnvrtc) from NVIDIA's nvidia-cuda-nvrtc-cu12 12.8.93 wheel, under the
NVIDIA CUDA Toolkit EULA.
EOF

echo "[install_rustingstrata] downloading NVRTC 12.8.93"
fetch "$NVRTC_URL" "$work/$NVRTC_WHEEL" "$NVRTC_SHA256"
python3 -m zipfile -e "$work/$NVRTC_WHEEL" "$work/wheel"
cp -a "$work"/wheel/nvidia/cuda_nvrtc/lib/libnvrtc.so.* "$work"/wheel/nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.* "$work/bin/"
nvrtc="$(cd "$work/bin" && ls libnvrtc.so.* | grep -v builtins | head -1)"
[ -n "$nvrtc" ] || { echo "[install_rustingstrata] wheel has no libnvrtc.so.*" >&2; exit 1; }
ln -sf "$nvrtc" "$work/bin/libnvrtc.so"

"$work/bin/rustingstrata" --version
rm -rf "$bin.new" && mv "$work/bin" "$bin.new"
rm -rf "$bin" && mv "$bin.new" "$bin"
echo "[install_rustingstrata] RustingStrata ${RS_VERSION} in ${bin}"
