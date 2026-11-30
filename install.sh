#!/usr/bin/env bash
# oCabra — one-line installer.
#
#   curl -fsSL https://raw.githubusercontent.com/successbyfailure/ocabra/main/install.sh | bash
#
# Downloads the latest published release into ./ocabra, under the folder you
# run it from (a git checkout: the built-in updater moves it to new releases;
# run inside an existing checkout, it uses that one) and runs setup.sh there,
# which checks Docker and the GPU, writes .env with generated secrets, pulls the
# published images and starts the stack. Running it again on an existing
# install only re-runs setup.sh (nothing is overwritten).
#
# Options (environment variables):
#   OCABRA_DIR=/srv/ocabra     where to install (default: ./ocabra here)
#   OCABRA_VERSION=0.145.17    a specific release (default: the latest)
#   OCABRA_MODELS_ROOT=/data   host folder for models (asked otherwise)
# Arguments after `bash -s --` go to setup.sh, e.g.:
#   curl -fsSL …/install.sh | bash -s -- --yes --with-services
set -euo pipefail

REPO_URL="${OCABRA_REPO_URL:-https://github.com/successbyfailure/ocabra}"
# Where you run it from, not $HOME: everything oCabra stores (models
# included, by default) lives inside the install folder.
if [ -n "${OCABRA_DIR:-}" ]; then
    DIR="$OCABRA_DIR"
elif [ -f ./setup.sh ] && [ -f ./docker-compose.yml ] && [ -d ./backend/ocabra ]; then
    DIR="$PWD"
else
    DIR="$PWD/ocabra"
fi
case "$DIR" in /*) ;; *) DIR="$PWD/$DIR" ;; esac

say()   { printf '\033[0;36m[oCabra]\033[0m %s\n' "$*"; }
fatal() { printf '\033[0;31m[ERROR]\033[0m %s\n' "$*" >&2; exit 1; }

command -v git >/dev/null 2>&1 || fatal "git is required (sudo apt install git)."
command -v docker >/dev/null 2>&1 || fatal "Docker is required: https://docs.docker.com/engine/install/"

if [ -f "$DIR/setup.sh" ] && [ -f "$DIR/docker-compose.yml" ]; then
    say "Existing install in $DIR: re-running setup.sh"
else
    [ ! -e "$DIR" ] || [ -z "$(ls -A "$DIR" 2>/dev/null)" ] \
        || fatal "$DIR exists and is not an oCabra install. Choose another with OCABRA_DIR=…"
    version="${OCABRA_VERSION:-}"
    if [ -z "$version" ]; then
        version="$(git ls-remote --tags --refs "$REPO_URL" 'v*' \
            | awk -F/ '{print $3}' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1)"
        [ -n "$version" ] || fatal "Could not find a published release at $REPO_URL."
    fi
    version="v${version#v}"
    say "Downloading oCabra ${version} into $DIR"
    # Full history, no blobs until needed: the updater fast-forwards this
    # checkout to each new release tag.
    git -c advice.detachedHead=false clone --quiet --filter=blob:none --branch "$version" "$REPO_URL" "$DIR"
fi

cd "$DIR"
say "Install folder: $DIR (data, and models unless you choose another folder)"
# stdin is this script when piped from curl: setup.sh asks on /dev/tty.
exec bash setup.sh "$@"
