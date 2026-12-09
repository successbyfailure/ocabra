#!/usr/bin/env bash
# Compila el firmware grabadora de palabras de activación (firmware/wakeword-recorder)
# y lo publica donde lo sirve oCabra: <datos>/training/wakeword/firmware/<placa>/.
#
#   backend/scripts/build-wakeword-firmware.sh esp32-s3-box-3 [destino]
#
# destino: carpeta training del api (por defecto /docker/ocabra/data/training).
# La caché de ESPHome (toolchain, ~3 GB) va en WAKEWORD_FIRMWARE_CACHE.
set -euo pipefail

BOARD="${1:?placa, p. ej. esp32-s3-box-3}"
DEST_ROOT="${2:-/docker/ocabra/data/training}"
ESPHOME_IMAGE="${ESPHOME_IMAGE:-ghcr.io/esphome/esphome:2026.11.2}"
CACHE="${WAKEWORD_FIRMWARE_CACHE:-/docker/ai-models/ocabra-wakeword/esphome-cache}"
SRC="$(cd "$(dirname "$0")/../../firmware/wakeword-recorder" && pwd)"

[ -f "$SRC/$BOARD.yaml" ] || { echo "No existe $SRC/$BOARD.yaml" >&2; exit 1; }
mkdir -p "$CACHE"
docker run --rm --network host -u "$(id -u):$(id -g)" -e HOME=/cache/home \
  -e PLATFORMIO_CORE_DIR=/cache/platformio -e ESPHOME_BUILD_PATH=/cache/build \
  -v "$SRC:/config" -v "$CACHE:/cache" "$ESPHOME_IMAGE" compile "$BOARD.yaml"

NAME="$(sed -n 's/^  name: *//p' "$SRC/$BOARD.yaml" | head -1)"
BUILD="$CACHE/build/$NAME/build"
VERSION="$(sed -n 's/^ *version: *"\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' "$SRC/$BOARD.yaml" | head -1)"

# Dónde va la partición NVS (la escribe oCabra al instalar): de la tabla compilada.
read -r NVS_OFFSET NVS_SIZE < <(python3 - "$BUILD/partition_table/partition-table.bin" <<'PY'
import struct, sys
data = open(sys.argv[1], "rb").read()
for i in range(0, len(data), 32):
    entry = data[i:i + 32]
    if entry[:2] != b"\xaa\x50":
        break
    _t, _st, offset, size = struct.unpack("<BBII", entry[2:12])
    if entry[12:28].rstrip(b"\0") == b"nvs":
        print(offset, size)
        break
PY
)
# ESP32-S3 si la placa o la variante lo dicen; si no, la familia ESP32 clásica.
if grep -q -E '^  (board: *esp32-?s3|variant: *esp32s3)' "$SRC/$BOARD.yaml"; then CHIP="ESP32-S3"; else CHIP="ESP32"; fi
OUT="$DEST_ROOT/wakeword/firmware/$BOARD"
mkdir -p "$OUT"
cp "$BUILD/firmware.factory.bin" "$OUT/firmware.factory.bin.tmp"
mv "$OUT/firmware.factory.bin.tmp" "$OUT/firmware.factory.bin"
cat > "$OUT/meta.json" <<JSON
{"board": "$BOARD", "version": "$VERSION", "chip": "$CHIP", "nvs_offset": $NVS_OFFSET, "nvs_size": $NVS_SIZE, "esphome": "${ESPHOME_IMAGE##*:}"}
JSON
echo "Publicado $OUT (versión $VERSION, NVS en $NVS_OFFSET, $NVS_SIZE bytes)"
