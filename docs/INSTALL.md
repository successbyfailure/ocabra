# oCabra Installation Guide

oCabra runs as a Docker Compose stack. `install.sh` (one line, below) or
`setup.sh` in a checkout is the entry point for a new install on Linux or
Windows/WSL2; everything below describes what they do and how to do the same
by hand.

What a default install runs (`docker-compose.yml`):

| Service | Role |
|---------|------|
| `api` | FastAPI server (OpenAI `/v1`, Ollama `/api`, internal `/ocabra`), image `ocabra-api:slim`. Runs **as a normal user** (`OCABRA_UID`, not root) and has **no Docker socket**. |
| `docker-agent` | Same image, different process: the only container with the Docker socket. Runs oCabra's own Docker operations (optional services, the Ollama daemon, self-update, TensorRT-LLM builds) for the api, authenticated with a token on a shared volume. |
| `frontend` | The panel (nginx serving the React build). |
| `postgres`, `redis` | State. Redis requires `REDIS_PASSWORD` when set. Neither is published on the host. |
| `hw-monitor` | Privileged sidecar: GPU/CPU sampling, power limits and the thermal cap. |
| `ollama` | Optional (profile `ollama`): one shared Ollama daemon (official image). |
| `caddy` | Front door on host port **8484**: routes `/v1`, `/api`, `/ocabra`, `/health`, `/ready`, `/version`, `/docs`, `/metrics` to the api and everything else to the panel. |

Optional services (compose profile `services`, started with
`bash setup.sh --with-services`): `gateway`, `trellis2`, `comfyui`, `a1111`,
`acestep`, `unsloth-studio`.

**Ollama is optional** (compose profile `ollama`). oCabra downloads and
updates models from the Ollama library itself, into Ollama's own store
layout (`AI_MODELS_ROOT/ollama/models`), and llama.cpp serves them; no daemon
needed. To serve them with Ollama too, install it from **Backends → Ollama**
(starts its container; it lists the models already downloaded) or use
`bash setup.sh --with-ollama`. Its container runs as the install's uid, like
the api, so both can write the shared store.

Inference backends (llama.cpp, vLLM, Whisper, Diffusers, …) are **not** in the
image: each one is installed separately into `/data/backends` from the panel's
**Backends** page
(see [Backends](#backends)).

## Requirements

### Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | NVIDIA GPU, 8 GB VRAM | 24 GB+ (RTX 3090/4090, A5000…); several GPUs are supported |
| RAM | 16 GB | 32 GB+ |
| Disk | 50 GB free for images and backends | 200 GB+ for models |
| CPU | 4 cores | 8+ cores |

Disk, roughly: the api image is ~3.2 GB, each installed backend adds from a few
hundred MB (llama.cpp, whisper.cpp) to several GB (vLLM, torch-based ones),
and models take what they take. A model download refuses to start with less
than `DOWNLOAD_MIN_FREE_GB` (30) free.

### Software

1. **Linux** (Ubuntu 22.04+ or Debian 12+) or **Windows 11 with WSL2**.
2. **NVIDIA driver** with CUDA 13 support (**R580 or newer**). The api image
   compiles with `nvcc` 13.0 and the published backends are CUDA 13 builds;
   an older driver can see the GPU but not run them.
3. **Docker Engine** (Linux) or current **Docker Desktop** with the WSL2
   backend (Windows).
4. **Docker Compose v2.30+** (`setup.sh` refuses older ones: portable GPU
   requests need it).
5. Linux only: **NVIDIA Container Toolkit**
   ([guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)).
   Docker Desktop provides GPU access on WSL2.
6. `git`, `curl`, and preferably `python3` or `openssl` (used to generate secrets).

`setup.sh` checks GPU access the same way you can:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## Quick start

```bash
curl -fsSL https://raw.githubusercontent.com/successbyfailure/ocabra/main/install.sh | bash
```

`install.sh` clones the latest release (a git checkout, so the built-in
updater can move it to new releases) into `./ocabra`, under the folder you
run it from (or the checkout you run it in), and runs `setup.sh` there.
Everything oCabra stores lives in that folder, models included unless you
pick another one. Options, as environment variables: `OCABRA_DIR` (install folder),
`OCABRA_VERSION` (a given release), `OCABRA_MODELS_ROOT` (models folder,
otherwise asked). Arguments for `setup.sh` go after `bash -s --`:

```bash
curl -fsSL …/install.sh | OCABRA_DIR=/srv/ocabra bash -s -- --yes --with-services
```

From a checkout of your own:

```bash
git clone https://github.com/successbyfailure/ocabra && cd ocabra
git checkout "$(git describe --tags --abbrev=0)"   # latest release
bash setup.sh                 # see bash setup.sh --help
```

Then open **http://localhost:8484** and log in with the admin user (the
script prints it at the end). The API is at `http://localhost:8484/v1`
(OpenAI) and `http://localhost:8484/api` (Ollama); Swagger at `/docs`.

`setup.sh` options:

| Option | Effect |
|--------|--------|
| *(none)* | Published images when the checkout is a release tag with its images on GHCR (or `.env` already names them); otherwise build from the checkout. |
| `--images` | Always the published images of this checkout's version. |
| `--build` | Always build `api` and `frontend` from the checkout. |
| `--with-services` | Also the optional services whose sources exist. |
| `--cpu` | No NVIDIA GPU: see [Without a GPU](#without-an-nvidia-gpu). |
| `--amd` | AMD Radeon GPU: see [AMD GPUs](#amd-gpus-radeon). Chosen automatically when there is an AMD card and no `nvidia-smi`. |
| `--with-ollama` | Also start an Ollama daemon (optional: Ollama models are downloaded and served without it). |
| `--yes` | No questions: defaults, and a generated admin password. |

What `setup.sh` does, in order:

1. Checks Docker (and that your user may use it), Compose 2.30+, `curl`,
   `nvidia-smi` (warning when the driver is older than R580) and GPU access
   from a CUDA container. Lists the GPUs and RAM. On WSL2 it stops if the repo
   is on a Windows drive.
2. Creates `.env` from `.env.example` if there is none (mode 600).
3. On a new `.env`, asks for the **models folder** (`AI_MODELS_ROOT`). The
   default is inside the installation, `<install>/data/ai-models`, like
   everything else oCabra stores; give another path when the models belong
   on a different disk (the reference hub keeps them on `/docker/ai-models`).
   `ACESTEP_ROOT` goes to `<install>/data/ACE-Step-1.5`. Both are written as
   absolute paths. An older `.env` without them keeps `/docker/ai-models` /
   `/docker/ACE-Step-1.5` (the former default) when those folders hold data.
   On WSL2 the thermal cap and throttle are disabled.
4. Fills every empty secret with a random value: `JWT_SECRET`,
   `GATEWAY_SERVICE_TOKEN`, `REDIS_PASSWORD`, `OCABRA_SECRETS_KEY` and
   `POSTGRES_PASSWORD` (only while the database does not exist yet: Postgres
   takes the password when it creates it), and writes `DATABASE_URL` from the
   `POSTGRES_*` values.
5. Before the first start, asks for the admin user and password. Without a
   terminal, or with a blank password, it generates one and prints it at the
   end (it is also in `.env` as `OCABRA_ADMIN_PASS`). The compose default
   `ocabra`/`ocabra` is never left in place.
6. Points `DEFAULT_GPU_INDEX` and the services' `*_PREFERRED_GPU` at the GPU
   with the most VRAM (only the keys `.env` does not set already: the shipped
   defaults are GPU 1, which a one-GPU machine does not have).
7. Sets `OCABRA_UID`/`OCABRA_GID` to the user running the script (the api runs
   as that user) and creates every folder compose bind-mounts (`data/…`,
   `caddy/…`, and under `AI_MODELS_ROOT` and `ACESTEP_ROOT`). It warns about
   folders that user does not own and about less than 50 GB free for models.
8. Chooses published images or a build (table above). With published images
   and a uid other than 1000, it gives the `backends_data` volume to that uid.
9. Checks the panel port is free, validates the compose file, pulls/builds,
   starts the core services and waits up to 180 s for `/health`.

Re-running `setup.sh` is safe: it keeps every value already in `.env`.

The api applies the database migrations itself on every start
(`alembic upgrade head` in `backend/docker-entrypoint.sh`; set
`OCABRA_SKIP_MIGRATIONS=true` to skip them).

**Back up `.env`.** `OCABRA_SECRETS_KEY` encrypts the secrets stored in the
database (federation keys, MCP credentials); it lives only in `.env`, and
without it they cannot be read.

## Without an NVIDIA GPU

`bash setup.sh --cpu` installs oCabra on a machine without an NVIDIA GPU;
models run in system RAM, many times slower than on a GPU. Useful for small
models (up to ~8B at Q4), embeddings and testing.

- It skips the driver and GPU checks and writes
  `COMPOSE_FILE=docker-compose.yml:docker-compose.cpu.yml` to `.env`, so every
  `docker compose` in the folder (and docker-agent's) drops the GPU requests
  of api, ollama and hw-monitor. Thermal cap and throttle are disabled.
- **llama.cpp is compiled for CPU** when installed from Backends: the
  published build is linked to CUDA and cannot start without the driver, so
  the installer builds from source with `ENABLE_CUDA=OFF` (a few minutes).
- hw-monitor runs without GPUs (CPU power and temperature only).
- In **Get models** fit is judged against free RAM, and the install dialog
  places the model on the CPU.
- The optional services (`--with-services`) need a GPU and are refused.

To move such an install to a GPU later, remove the `COMPOSE_FILE` line from
`.env` and re-run `setup.sh` (without `--cpu`); reinstall llama.cpp from
Backends to get the CUDA build.

## AMD GPUs (Radeon)

On a machine with an AMD card and no NVIDIA driver, `bash setup.sh` installs
for AMD by itself (or force it with `--amd`). llama.cpp models run on the GPU
through **Vulkan**; nothing from AMD (ROCm) is needed on the host, only the
`amdgpu` kernel driver every current distribution loads.

- It writes
  `COMPOSE_FILE=docker-compose.yml:docker-compose.cpu.yml:docker-compose.amd.yml`
  to `.env`: the NVIDIA GPU requests go away and the api gets `/dev/dri`,
  opened with the host's `render`/`video` groups (`OCABRA_RENDER_GID`,
  `OCABRA_VIDEO_GID`, also written by setup.sh).
- Installing llama.cpp from **Backends** downloads the Vulkan build
  (`llamacpp_mks-vulkan`, `llama_cpp-vulkan`), which carries Mesa's RADV
  driver (from Debian bookworm-backports) next to the binaries.
- oCabra reads VRAM, load, temperature and power from sysfs, so the
  scheduler places models on the card like on an NVIDIA one. Power limits and
  the thermal cap are NVIDIA-only and are turned off.
- Integrated GPUs are ignored when there is a discrete card. With several AMD
  cards they are numbered by PCI address (Vulkan's order in practice).
- Only llama.cpp uses the card. Backends built for CUDA (vLLM, diffusers,
  faster-whisper, the optional services) run on the CPU or not at all.

**ROCm (optional, faster on RDNA2 and newer).** Vulkan is the default because
it works on any Radeon. For more speed on an RX 6000/7000/9000, install the
ROCm build: **Backends → llama.cpp → Cambiar build → ROCm** (or
`POST /ocabra/backends/llamacpp_mks/install` with
`{"method": "oci", "flavor": "rocm"}`). It carries its own ROCm runtime and
the rocBLAS kernels for gfx1030, gfx1100–1102 and gfx1200–1201; the host
still needs only the `amdgpu` driver, plus `/dev/kfd`, which setup.sh hands
to the api (`docker-compose.rocm.yml`) whenever the host has it.

- Cards outside that list but close to one run its kernels through
  `HSA_OVERRIDE_GFX_VERSION`, which oCabra sets per worker: the RX 6700/6600/
  6500 (gfx1031/1032/1034) as gfx1030, the 780M (gfx1103) as gfx1100. A value
  you set yourself in the api's environment wins.
- Updates keep the build you chose. **Cambiar build → Vulkan** goes back.
- If the ROCm build does not see the card, the diagnostics below say why
  (no `/dev/kfd`, no permission, a target it has no kernels for).

**Diagnosing a node**: `GET /ocabra/diagnostics/gpu` (or the federation's
**Diagnóstico** dialog on the hub) shows the vendor, whether the api can open
`/dev/dri`, what each installed llama.cpp sees (`llama-server
--list-devices`) and what to do when something is wrong. The full log of a
model's llama.cpp worker is under `/ocabra/diagnostics/worker-logs`.

The Vulkan and ROCm packages also ship `llama-bench` to measure the card
(the ROCm one needs no `VK_ADD_DRIVER_FILES`):

```bash
docker compose exec api sh -c 'B=/data/backends/llamacpp_mks/bin; \
  VK_ADD_DRIVER_FILES=$B/radeon_icd.x86_64.json $B/llama-bench \
  -m /data/models/<model>.gguf -fa 1 -p 512,4096 -n 128'
```

## Windows 11 / WSL2

oCabra runs as Linux containers through Docker Desktop's WSL2 backend; there
is no native Windows mode. Install the current Windows NVIDIA driver and
Docker Desktop with WSL integration enabled for your distribution, then:

```powershell
wsl --install -d Ubuntu-22.04
wsl --update
```

Inside the Ubuntu shell:

```bash
git config --global core.autocrlf input
mkdir -p ~/src && cd ~/src
git clone https://github.com/successbyfailure/ocabra && cd ocabra
bash setup.sh
```

- **Clone inside WSL** (`~/src`), never on a Windows drive (`/mnt/c`,
  `/mnt/d`…): those cannot hold Linux permissions, so Postgres refuses to
  start, the non-root api cannot own its data, and Docker is very slow there.
  `setup.sh` stops with an error if it finds itself under `/mnt/<letter>`.
- **Line endings.** The repo's `.gitattributes` (`* text=auto eol=lf`) keeps
  `setup.sh` and the scripts copied into the images (`docker-entrypoint.sh`…)
  in LF even in a Windows clone; with CRLF they fail with
  `env: 'bash\r': No such file or directory`. `core.autocrlf input` avoids
  converting anything else.
- Do not install a Linux NVIDIA driver inside WSL.
- **Power and thermal control are off.** WSL's NVML bridge does not allow
  changing power limits or persistence mode, so `setup.sh` disables the
  thermal cap and throttle. `hw-monitor` still reports GPUs; CPU energy (RAPL,
  `/sys/class/powercap`) does not exist on WSL2, which is why compose no longer
  bind-mounts it (a privileged container already sees the host's sysfs).
- On multi-GPU Windows hosts, check that the CUDA and NVML device order match
  before relying on per-GPU placement.

## Manual setup

The same steps as `setup.sh`, by hand:

```bash
cp .env.example .env
# Secrets: JWT_SECRET, OCABRA_SECRETS_KEY, REDIS_PASSWORD, GATEWAY_SERVICE_TOKEN,
# POSTGRES_PASSWORD (e.g. python3 -c 'import secrets; print(secrets.token_hex(32))')
# and DATABASE_URL=postgresql+asyncpg://ocabra:<password>@postgres:5432/ocabra
# (URL-encode the password). Also OCABRA_ADMIN_USER / OCABRA_ADMIN_PASS.
echo "OCABRA_UID=$(id -u)" >> .env; echo "OCABRA_GID=$(id -g)" >> .env

# Folders, owned by that user (AI_MODELS_ROOT defaults to <install>/data/ai-models)
mkdir -p data/{postgres_data,openai_files,image_outputs,ollama} caddy/{caddy_data,caddy_config}
mkdir -p "$AI_MODELS_ROOT"/ocabra/{models,hf_cache} "$AI_MODELS_ROOT"/ollama "$ACESTEP_ROOT"/checkpoints

docker compose config -q
docker compose build api frontend hw-monitor
docker compose up -d api docker-agent frontend postgres redis hw-monitor ollama caddy
curl http://localhost:8484/health
```

`.env.example` only has what an install sets (secrets, models folder, and
commented optional lines); see [Configuration](#configuration).

## Backends

Each inference backend is installed on its own from the **Backends** page
(or `POST /ocabra/backends/{type}/install`) into
`/data/backends/<backend>/` — the `backends_data` volume, which survives image
rebuilds and updates. Every backend except Ollama (its own container) is
installed this way, including llama.cpp (`llama_cpp`, `llamacpp_mks`), BitNet,
ACE-Step and TensorRT-LLM.

Install methods (`core/backend_installer.py`):

- **oci** — download the backend already built, as published in
  `BACKEND_OCI_REPOSITORY` (`ghcr.io/successbyfailure/ocabra-backends`, one
  tag per backend, see `core/oci_registry.py`). No compilers, minutes instead
  of tens of minutes. If that repository is private, set `BACKEND_OCI_TOKEN`
  (a GitHub token with `read:packages`).
- **source** — create a venv and pip-install, or compile (llama.cpp, BitNet,
  whisper.cpp) with the CUDA toolchain in the image. Build options for BitNet
  are the `BITNET_*` variables in [docs/CONFIG.md](CONFIG.md).
- **auto** (default) — oci when the backend is published, otherwise or if
  that fails, source.

Reinstalling an installed backend updates it: the new copy is unpacked next to
the old one and swapped in, so a failure keeps the old one. A backend cannot be
uninstalled while one of its models is loaded.

ACE-Step also needs its checkout and weights at `ACESTEP_ROOT` (mounted
read-only, and `checkpoints/` read-write).

### Image variants

| Image | Size | Notes |
|-------|------|-------|
| `ocabra-api:slim` (default, `backend/Dockerfile.slim`) | ~3.2 GB | `python:3.11-slim-bookworm` + CUDA 13 compiler; no backends (`BACKENDS_FAT_IMAGE=false`). |
| `ghcr.io/successbyfailure/ocabra-api:X.Y.Z` | ~3.2 GB | The same image, published per release (see [Updating](#updating)). |
| `ghcr.io/successbyfailure/ocabra-hw-monitor:X.Y.Z` | ~150 MB | hw-monitor, published since 0.162.0 (`OCABRA_HW_MONITOR_IMAGE`; built locally when unset). |
| `ocabra-api:fat` (`backend/Dockerfile` + `docker-compose.fat.yml`) | tens of GB | Legacy: every backend baked into the image. Kept as a rollback; not needed any more, since every backend installs on slim. |
| `ghcr.io/successbyfailure/ocabra-node:X.Y.Z` (`backend/Dockerfile.node`) | ~2.3 GB | Self-contained node for rented GPUs (see [Federation](#federation-and-cloud-nodes)). |

## Ports and network

| Host port | Service | Variable |
|-----------|---------|----------|
| 8484 | Caddy: panel + API | `OCABRA_HTTP_PORT` |
| 8485 | Caddy: services portal | `SERVICES_PORTAL_PORT` |
| 127.0.0.1:7869 | Ollama, host only (it has no authentication) | `OLLAMA_BIND` |
| 9000 | gateway (optional) | `GATEWAY_PORT` |
| 8481 / 8188 / 7860 / 7862 / 8889 | TRELLIS.2 / ComfyUI / A1111 / ACE-Step / Unsloth Studio (optional) | `TRELLIS2_PORT`, `COMFYUI_PORT`, `A1111_PORT`, `ACESTEP_GRADIO_PORT`, `UNSLOTH_STUDIO_PORT` |

The api itself (8000), Postgres and Redis are only reachable on the compose
network. `/metrics` answers only to private addresses (Caddy returns 403
otherwise).

**Behind another reverse proxy.** Caddy only trusts `X-Forwarded-For` from the
proxies in `CADDY_TRUSTED_PROXIES` (space-separated CIDRs; default only
`127.0.0.1/32`). Set it to your proxy's address, e.g.
`CADDY_TRUSTED_PROXIES=10.0.8.5/32`, and recreate Caddy
(`docker compose up -d caddy`), or the api will see every request as coming
from the proxy (wrong client IPs in the stats, and `/metrics` reachable
through it if the proxy is on a private network). Then set `PUBLIC_URL` (absolute links
such as `response_format=url` images), `USE_HTTPS=true` if the panel is served
over HTTPS, and `AUTH_COOKIE_DOMAIN` if the panel and the service portals
share a parent domain.

## File ownership (non-root api)

Since v0.106.2 the api runs as `OCABRA_UID:OCABRA_GID` (1000 by default), so it
must own what it writes: `data/openai_files`, `data/image_outputs`,
`data/ollama`, `AI_MODELS_ROOT/ocabra/{models,hf_cache}`, the ACE-Step
checkpoints and the `backends_data` volume.

An install from before v0.106.2 has all that owned by root. Fix it once, from
the repo root, with the api stopped (or right before recreating it):

```bash
backend/scripts/chown-api-data.sh --dry-run   # list what would change
backend/scripts/chown-api-data.sh             # chown the api's read-write mounts
```

It reads the mounts from `docker compose config` and only changes owners (no
data is copied). For a root shell in the api container use
`docker compose exec -u 0 api bash`.

## Configuration

There are three places, and [docs/CONFIG.md](CONFIG.md) says for each of the
~380 variables which one it is:

1. **`.env`, required** — secrets, database, models folder, uid. `setup.sh`
   writes them.
2. **`.env`, per install, optional** — proxy, port, tokens, published images;
   commented in `.env.example`.
3. **The panel** (Settings, Backends, Federation) — idle times, API keys,
   privacy, VRAM thresholds, multi-GPU loading, backend defaults… Saved in the
   database, they **override `.env` at every start**. At the bottom of
   Settings → General, "Ajustes cambiados desde el panel" lists them next to
   the `.env`/default value and puts any of them back to the original.

Everything else is fine tuning with a sensible default; add it to `.env`
only if you need it. The ones most installs look at:

| Variable | Default | Description |
|----------|---------|-------------|
| `OCABRA_ADMIN_USER` / `OCABRA_ADMIN_PASS` | `ocabra` / `ocabra` | First admin; only used when the users table is empty. |
| `AI_MODELS_ROOT` | `<install>/data/ai-models` | Host folder holding `ocabra/models`, `ocabra/hf_cache` and `ollama` (absolute path). All model mounts derive from it; put it on another disk if needed, before the first start. |
| `ACESTEP_ROOT` | `<install>/data/ACE-Step-1.5` | ACE-Step checkout and weights (absolute path). |
| `HF_TOKEN` | *(empty)* | Hugging Face token for gated/private models. |
| `DEFAULT_GPU_INDEX` | `1` | GPU used when a model has no preference (NVML index, PCI order). `setup.sh` sets the one with the most VRAM; an index the machine lacks falls back to that one. |
| `OCABRA_HTTP_PORT` | `8484` | Host port of the panel and the API. |
| `CADDY_TRUSTED_PROXIES` | `127.0.0.1/32` | Reverse proxies in front of Caddy (see [Ports and network](#ports-and-network)). |
| `REQUIRE_API_KEY_OPENAI` / `REQUIRE_API_KEY_OLLAMA` | `true` | Require an API key on `/v1` and `/api`. |
| `IDLE_TIMEOUT_SECONDS` | `300` | Idle time before an on-demand model is unloaded. |
| `PRIVACY_MODE` | `functional` | `zero_data` keeps nothing about requests (and disables Files/Batches). |
| `SELF_UPDATE_POLICY` | `notify` | `off`, `notify` or `auto` (nodes on published images). |
| `LOG_LEVEL` | `INFO` | Backend log level. |

Model folders: models live under `AI_MODELS_ROOT/ocabra/models` (mounted as
`/data/models`); `MODELS_DIR` and `HF_CACHE_DIR` are fixed by compose. Setting
`OLLAMA_SHARED_MODELS_DIR=/data/ollama_models` (as `.env.example` does) also
offers the GGUFs Ollama already downloaded as llama.cpp models.

## First steps after install

1. Log in at `http://localhost:8484` with the admin credentials.
2. **Backends**: llama.cpp (the Makespace build, `llamacpp_mks`) installs
   itself in the background on the first start of a fresh install —
   pre-built with a GPU, compiled for CPU without one (`INITIAL_BACKENDS`).
   It runs GGUF files (Hugging Face and the Ollama library) on GPU, on
   several GPUs, or partly in RAM. Install other engines (vLLM, Whisper,
   Diffusers…) from here when you need them.
3. **Get models** (under Models): search Hugging Face and the Ollama library,
   filter by type (LLM, embeddings, rerank, image, audio, video), backend,
   size and quantization. Each file is marked against this machine: fits a
   GPU, needs RAM too, or too big. Pick the devices it may use and download;
   oCabra then writes its context presets from llama.cpp's own memory
   projection and shows any warning in the download panel.
4. Create an API key on the **API Keys** page and test:

   ```bash
   curl http://localhost:8484/v1/models -H "Authorization: Bearer YOUR_API_KEY"
   ```

### Choosing models for your hardware

The presets ("peldaños") are planned per machine, so the same model gets a
different setup on each:

| Machine | What to expect |
|---------|----------------|
| **One large GPU** (24–48 GB) | Models up to ~30B at Q4_K_M fit whole, with long contexts. Leave CPU unticked: everything on the GPU is fastest. |
| **Several GPUs** (e.g. 24 + 12 GB) | A model that fits the biggest card gets a `normal` preset there and, if all GPUs are ticked, an extra preset split across them with more context. Bigger models are split across the cards from the start. `DEFAULT_GPU_INDEX` should be the biggest card (`setup.sh` does it). |
| **Small GPU + plenty of RAM** (6–12 GB VRAM, 32 GB+ RAM) | Tick **CPU** too. Mixture-of-experts models (Qwen3 30B-A3B, gpt-oss 20B, gemma MoE…) run well with their experts in RAM (`--n-cpu-moe`); dense models move whole layers to RAM and slow down more. The plan never takes more RAM than is free. |

Rule of thumb for a GGUF file: VRAM ≈ file size + 10 % + the context's KV
cache (a few GB at 32k for a 30B model with a q8 cache).

## Updating

- **Stacks on published images** — `.env` sets
  `OCABRA_API_IMAGE=ghcr.io/successbyfailure/ocabra-api:X.Y.Z` and
  `OCABRA_FRONTEND_IMAGE=ghcr.io/successbyfailure/ocabra-frontend:X.Y.Z`. The
  node updates itself according to the update policy (**Settings**, "Actualizaciones de oCabra";
  `SELF_UPDATE_POLICY`): a one-shot `ocabra-updater` container fast-forwards
  the git checkout to the release tag, rewrites those two lines, pulls and
  recreates `api` and `frontend`, and rolls back if `/health` does not report
  the new version. A checkout with local changes is left alone. To move a
  stack to published images, add the two lines and run
  `docker compose pull api frontend && docker compose up -d api frontend`.
- **Stacks that build their own images** (no such variables) — the panel only
  announces new releases. Update with
  `git pull && docker compose build api frontend && docker compose up -d`.
  Build from a clean checkout: `docker compose build` copies the working tree,
  uncommitted changes included.

Installed backends are not touched by either; update them from the
**Backends** page.

## Federation and cloud nodes

Several oCabra servers can share their models (**Federation** page): a node
joins another with an invite, or by a join request that an admin accepts.
Peers that cannot be reached (no public URL) connect through an outbound
reverse tunnel. Rented GPUs (RunPod, from the cloud section of the **Federation** page) run the
`ocabra-node` image — API, Postgres, Redis and llama.cpp in one container, no
panel — which joins the hub on start with `FEDERATION_JOIN_URL` and
`FEDERATION_JOIN_INVITE`. Settings: the "Federación" section of `.env.example`.

**What another node may do here** is decided on this node, per peer (Federation →
the peer → rules): use, load and evict models, quotas, hours, and three
remote-panel permissions — **configure models** (download, edit, presets,
delete), **configure the system** (settings, backends, updates, GPUs) and
**remote diagnostics** (state, GPUs, stats, backend logs, smoke tests). Any of
them opens this node's panel to that peer; diagnostics alone is read-only.
Swarm peers get all three unless narrowed; «rules» peers none until granted.
On the other side, the peer card shows «Abrir panel» and «Diagnóstico» only
when granted.

## Troubleshooting

### Docker cannot access the GPU

- Linux: install the NVIDIA Container Toolkit, then
  `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
- WSL2: update WSL and the Windows NVIDIA driver; enable Docker Desktop's WSL2
  backend and the integration for your distribution.
- `nvidia-smi` missing on the host: install the driver (R580+) and reboot.

### The api is unhealthy

```bash
docker compose logs api docker-agent
docker compose ps
```

Usual causes: Postgres not ready yet (the entrypoint retries for 30 s),
`DATABASE_URL` not matching `POSTGRES_*` (re-run `setup.sh`, which rewrites
it), or data folders the api user does not own (`Permission denied` in the
logs: see [File ownership](#file-ownership-non-root-api)).

### Port 8484 is taken

Set `OCABRA_HTTP_PORT=8585` (any free port) in `.env` and re-run `setup.sh`
(or `docker compose up -d caddy`); the other ports have variables too (see
[Ports and network](#ports-and-network)).

### `permission denied` talking to Docker

Your user is not in the `docker` group:
`sudo usermod -aG docker $USER`, then open a new session (or `newgrp docker`).

### A backend fails to install

The install log is on the Backends page (`GET /ocabra/backends/{type}/logs`).
A source build needs disk space and time; an `oci` install that fails with an
authorization error means the repository is private and `BACKEND_OCI_TOKEN`
is missing.

### Models fail to load / out of VRAM

- The model editor (Models → edit) shows the memory plan per GPU before
  loading; use a smaller context preset or a more quantized file.
- For vLLM, lower `VLLM_GPU_MEMORY_UTILIZATION`.
- Unloaded idle models free VRAM after `IDLE_TIMEOUT_SECONDS`; PIN models stay
  loaded.

## Stopping and restarting

```bash
docker compose down        # stop (data, volumes and installed backends stay)
docker compose up -d       # start again
```
