# oCabra

Self-hosted AI model server for one or several NVIDIA GPUs. It serves LLMs,
embeddings, speech-to-text, text-to-speech, images and video behind
**OpenAI-compatible** (`/v1`) and **Ollama-compatible** (`/api`) APIs, with a
web panel to search, download, configure and monitor models.

- Loads and unloads models on demand, and places each one on the GPUs (and,
  when it does not fit, partly in system RAM) from a memory projection.
- Inference backends installed from the panel: llama.cpp, Ollama, vLLM,
  SGLang, faster-whisper, whisper.cpp, Diffusers, several TTS engines…
- API keys, user groups, usage statistics, Batches/Files, federation of
  several servers.

## Install

Requirements: Linux (or Windows 11 with WSL2), an NVIDIA GPU with driver
**R580+**, Docker with Compose **2.30+** and the NVIDIA Container Toolkit.
Details and hardware sizes: [docs/INSTALL.md](docs/INSTALL.md).

```bash
curl -fsSL https://raw.githubusercontent.com/successbyfailure/ocabra/main/install.sh | bash
```

That downloads the latest release into `./ocabra` (under the folder you run
it from), generates `.env` with its
secrets, asks where to keep the models and the admin password, pulls the
published images and starts the stack. Or by hand:

```bash
git clone https://github.com/successbyfailure/ocabra && cd ocabra
git checkout "$(git describe --tags --abbrev=0)"   # latest release
bash setup.sh
```

Then open **http://localhost:8484**:

1. **llama.cpp** installs itself in the background on the first start (pre-built;
   compiled for CPU without a GPU). **Backends** shows the progress; Ollama
   and the other engines are optional and installed from there.
2. **Models → Get models** → search Hugging Face and Ollama, filtered by type,
   size, format and backend. Each result says whether it fits your GPUs (or
   needs RAM); the install dialog preselects the file that fits best, and
   oCabra writes its context presets after the download.
3. **API Keys** → create a key and use it as any OpenAI client would:

```bash
curl http://localhost:8484/v1/chat/completions \
  -H "Authorization: Bearer $OCABRA_KEY" -H "Content-Type: application/json" \
  -d '{"model": "MODEL_NAME", "messages": [{"role": "user", "content": "Hola"}]}'
```

## Documentation

| | |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | Installation, configuration, updating, troubleshooting |
| [docs/API.md](docs/API.md) | Every route of the API |
| `http://localhost:8484/docs` | Swagger, `/docs/changelog` and `/docs/models` served by the server |
| [docs/tareas/](docs/tareas/) | Pending work, one file per work line (index: [docs/ROADMAP.md](docs/ROADMAP.md)) |
| [AGENTS.md](AGENTS.md), [docs/CONVENTIONS.md](docs/CONVENTIONS.md) | Contributing |
