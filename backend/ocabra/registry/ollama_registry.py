import asyncio
import json
import logging
import re
import tempfile
import time
from collections.abc import Callable
from html import unescape
from pathlib import Path

import httpx

from ocabra.config import settings
from ocabra.schemas.registry import OllamaModelCard, OllamaModelVariant

logger = logging.getLogger(__name__)

# Known popular models as fallback when the registry is unreachable
_FALLBACK_MODELS = [
    "llama3.3",
    "llama3.2",
    "llama3.1",
    "gemma3",
    "qwen2.5",
    "deepseek-r1",
    "mistral",
    "phi4",
    "phi4-mini",
    "llava",
    "nomic-embed-text",
    "mxbai-embed-large",
    "codellama",
]


_SEARCH_ITEM_RE = re.compile(r"<li\b[^>]*>(.*?)</li>", re.S)
_SEARCH_NAME_RE = re.compile(r'href="/library/([a-zA-Z0-9._-]+)"')
_SEARCH_DESC_RE = re.compile(r"<p\b[^>]*>(.*?)</p>", re.S)
_SEARCH_PULLS_RE = re.compile(r'title="([\d,.]+) downloads"')
_SEARCH_BADGE_RE = re.compile(r'<span\s+class="([^"]*rounded-md[^"]*)">([^<]+)</span>')
_PARAM_SIZE_RE = re.compile(r"^(?:e?\d+(?:\.\d+)?[mbt]|\d+x\d+(?:\.\d+)?b)$", re.I)


def parse_search_html(html: str) -> list[OllamaModelCard]:
    """Cards from ollama.com/search: name, description, capability badges
    (indigo: ``vision``, ``tools``…), parameter-size badges (``8b``) and the
    download count. Only the names were read before, so every card came
    back with no description, sizes or capabilities to filter by."""
    cards: list[OllamaModelCard] = []
    seen: set[str] = set()
    for block in _SEARCH_ITEM_RE.findall(html):
        name_match = _SEARCH_NAME_RE.search(block)
        if not name_match or name_match.group(1) in seen:
            continue
        name = name_match.group(1)
        seen.add(name)
        desc_match = _SEARCH_DESC_RE.search(block)
        description = (
            unescape(re.sub(r"<[^>]+>", "", desc_match.group(1))).strip() if desc_match else ""
        )
        pulls_match = _SEARCH_PULLS_RE.search(block)
        pulls = int(re.sub(r"[^\d]", "", pulls_match.group(1)) or 0) if pulls_match else 0
        capabilities: list[str] = []
        sizes: list[str] = []
        for _cls, text in _SEARCH_BADGE_RE.findall(block):
            label = unescape(text).strip().lower()
            if not label:
                continue
            if _PARAM_SIZE_RE.match(label):
                sizes.append(label)
            elif label not in capabilities:
                capabilities.append(label)
        cards.append(
            OllamaModelCard(
                name=name,
                description=description,
                tags=[*capabilities, *sizes],
                size_gb=None,
                pulls=pulls,
                capabilities=capabilities,
                sizes=sizes,
            )
        )
    return cards


class OllamaRegistry:
    _LIBRARY_RE = re.compile(r"/library/([a-zA-Z0-9._:-]+)")
    _MODEL_HREF_RE = re.compile(
        r"/library/(?P<name>[a-zA-Z0-9._-]+:[a-zA-Z0-9._-]+)",
        re.IGNORECASE,
    )
    _TEXT_RE = re.compile(r"<[^>]+>")
    _SIZE_RE = re.compile(r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>KB|MB|GB|TB)", re.IGNORECASE)
    _CTX_RE = re.compile(r"(\d+[kKmM])\s+context window")

    def __init__(self, base_url: str | None = None) -> None:
        self._base_url = (base_url or settings.ollama_base_url).rstrip("/")

    def _url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    async def search(self, query: str) -> list[OllamaModelCard]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    "https://ollama.com/search",
                    params={"q": query},
                )
                response.raise_for_status()
                html = response.text
        except Exception as e:
            logger.warning("ollama_search_unavailable: %s — returning fallback list", e)
            names = [n for n in _FALLBACK_MODELS if not query or query.lower() in n]
            return [
                OllamaModelCard(name=n, description="", tags=[], size_gb=None, pulls=0)
                for n in names
            ]

        cards = parse_search_html(html)
        if not cards:
            names = list(dict.fromkeys(self._LIBRARY_RE.findall(html)))
            if query:
                q = query.lower()
                names = [name for name in names if q in name.lower()]
            if not names:
                names = [n for n in _FALLBACK_MODELS if not query or query.lower() in n]
            cards = [
                OllamaModelCard(name=n, description="", tags=[], size_gb=None, pulls=0)
                for n in names
            ]
        return cards[:80]

    async def get_variants(self, model_name: str) -> list[OllamaModelVariant]:
        model_name = model_name.strip().lower()
        if ":" in model_name:
            model_name = model_name.split(":", 1)[0]

        async with httpx.AsyncClient(timeout=12.0) as client:
            response = await client.get(f"https://ollama.com/library/{model_name}/tags")
            response.raise_for_status()
            html = response.text

        variants: dict[str, OllamaModelVariant] = {}
        for match in self._MODEL_HREF_RE.finditer(html):
            full_name = str(match.group("name")).strip()
            if not full_name.startswith(f"{model_name}:"):
                continue

            idx = match.start()
            after_window = html[idx : min(len(html), idx + 1600)]
            around_window = html[max(0, idx - 1200) : min(len(html), idx + 1800)]
            plain_after = self._to_plain_text(after_window)
            plain_around = self._to_plain_text(around_window)
            plain = plain_after or plain_around
            if not plain:
                continue

            size_gb = self._extract_size_gb(plain_after) or self._extract_size_gb(plain_around)
            context_window = self._extract_context_window(
                plain_after
            ) or self._extract_context_window(plain_around)
            modality = self._extract_modality(plain_after) or self._extract_modality(plain_around)
            updated_hint = self._extract_updated_hint(plain_after) or self._extract_updated_hint(
                plain_around
            )

            tag = full_name.split(":", 1)[1]
            parameter_size = self._extract_parameter_size(tag)
            quantization = self._extract_quantization(tag)

            variants[full_name] = OllamaModelVariant(
                name=full_name,
                tag=tag,
                size_gb=size_gb,
                parameter_size=parameter_size,
                quantization=quantization,
                context_window=context_window,
                modality=modality,
                updated_hint=updated_hint,
            )

        if not variants:
            return [
                OllamaModelVariant(
                    name=f"{model_name}:latest",
                    tag="latest",
                    size_gb=None,
                    parameter_size=None,
                    quantization=None,
                    context_window=None,
                    modality=None,
                    updated_hint=None,
                )
            ]

        def _sort_key(v: OllamaModelVariant) -> tuple[int, float, str]:
            # Prefer generic tags first, then smaller binaries for faster install.
            generic = 0 if v.tag in {"latest", "8b", "7b", "4b", "3b", "2b", "1b"} else 1
            size = v.size_gb if v.size_gb is not None else 9999.0
            return (generic, size, v.name)

        ordered = sorted(variants.values(), key=_sort_key)
        await self._add_layer_sizes(model_name, ordered)
        return ordered

    async def _add_layer_sizes(
        self,
        model_name: str,
        variants: list[OllamaModelVariant],
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Weights and projector sizes from each tag's manifest (best effort).

        The tags page gives one figure, weights + vision projector: a 9B whose
        weights take 2.6 GB showed as 3.2 GB, and on a 6 GB card the install
        dialog said it did not fit (Mapache, 2026-11-30).
        """
        from ocabra.core.artifacts import ollama_manifest_relpath

        accept = (
            "application/vnd.docker.distribution.manifest.v2+json, "
            "application/vnd.oci.image.manifest.v1+json"
        )
        sem = asyncio.Semaphore(6)

        async def one(client: httpx.AsyncClient, variant: OllamaModelVariant) -> None:
            relpath = ollama_manifest_relpath(variant.name)
            host, _, rest = relpath.partition("/")
            repo, _, tag = rest.rpartition("/")
            async with sem:
                try:
                    resp = await client.get(
                        f"https://{host}/v2/{repo}/manifests/{tag}", headers={"Accept": accept}
                    )
                    if resp.status_code != 200:
                        return
                    layers = resp.json().get("layers") or []
                except Exception:  # noqa: BLE001 — the page's figure stays
                    return
            sizes: dict[str, int] = {}
            for layer in layers:
                kind = str(layer.get("mediaType") or "").rsplit(".", 1)[-1]
                sizes[kind] = sizes.get(kind, 0) + int(layer.get("size") or 0)
            if sizes.get("model"):
                variant.model_size_gb = round(sizes["model"] / 1024**3, 3)
                variant.projector_size_gb = (
                    round(sizes["projector"] / 1024**3, 3) if sizes.get("projector") else None
                )

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(8.0), follow_redirects=True, transport=transport
        ) as client:
            await asyncio.gather(*(one(client, v) for v in variants[:40]))

    def _extract_size_gb(self, text: str) -> float | None:
        m = self._SIZE_RE.search(text)
        if not m:
            return None
        num = float(m.group("num"))
        unit = m.group("unit").upper()
        if unit == "KB":
            return num / (1024**2)
        if unit == "MB":
            return num / 1024
        if unit == "GB":
            return num
        if unit == "TB":
            return num * 1024
        return None

    def _extract_context_window(self, text: str) -> str | None:
        m = self._CTX_RE.search(text)
        if not m:
            m2 = re.search(r"\b(\d+(?:\.\d+)?[kK])\b", text)
            return m2.group(1).upper() if m2 else None
        return m.group(1).upper()

    def _extract_modality(self, text: str) -> str | None:
        if "Text, Image" in text:
            return "text+image"
        if "Image" in text and "Text" not in text:
            return "image"
        if "Text" in text:
            return "text"
        return None

    def _extract_updated_hint(self, text: str) -> str | None:
        m = re.search(r"(\d+\s+(?:minute|hour|day|week|month|year)s?\s+ago)", text, re.IGNORECASE)
        if m:
            return m.group(1).lower()
        return None

    def _extract_parameter_size(self, tag: str) -> str | None:
        first = tag.split("-", 1)[0].lower()
        if re.fullmatch(r"\d+(?:\.\d+)?[bm]", first):
            return first
        m = re.search(r"(\d+(?:\.\d+)?[bm])", tag.lower())
        return m.group(1) if m else None

    def _extract_quantization(self, tag: str) -> str | None:
        low = tag.lower()
        for token in (
            "q2_k",
            "q3_k_s",
            "q3_k_m",
            "q3_k_l",
            "q4_0",
            "q4_1",
            "q4_k_s",
            "q4_k_m",
            "q5_0",
            "q5_1",
            "q5_k_s",
            "q5_k_m",
            "q6_k",
            "q8_0",
            "iq2",
            "iq3",
            "iq4",
            "bf16",
            "fp16",
            "qat",
        ):
            if token in low:
                return token.upper()
        return None

    def _to_plain_text(self, html: str) -> str:
        plain = self._TEXT_RE.sub(" ", html)
        return " ".join(plain.split())

    async def get_version(self) -> str | None:
        """Return the version reported by the local Ollama daemon, or ``None`` on error."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(self._url("/api/version"))
                response.raise_for_status()
                payload = response.json()
        except Exception as exc:
            logger.warning("ollama_version_unavailable: %s", exc)
            return None
        version = payload.get("version") if isinstance(payload, dict) else None
        return str(version) if version else None

    async def get_latest_version(self) -> str | None:
        """Return the latest released Ollama version (without leading ``v``)."""
        url = "https://api.github.com/repos/ollama/ollama/releases/latest"
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.get(url, headers={"Accept": "application/vnd.github+json"})
                response.raise_for_status()
                payload = response.json()
        except Exception as exc:
            logger.warning("ollama_latest_version_unavailable: %s", exc)
            return None
        tag = payload.get("tag_name") if isinstance(payload, dict) else None
        if not tag:
            return None
        tag = str(tag).strip()
        return tag.lstrip("v") or None

    async def list_installed_details(self) -> list[dict]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(self._url("/api/tags"))
            response.raise_for_status()
            payload = response.json()

        models = payload.get("models", []) if isinstance(payload, dict) else []
        details: list[dict] = []
        for item in models:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("model") or "").strip()
            if not name:
                continue
            details.append(
                {
                    "name": name,
                    "model": str(item.get("model") or name),
                    "size": int(item.get("size") or 0),
                    "modified_at": str(item.get("modified_at") or ""),
                }
            )
        return details

    async def list_installed(self) -> list[str]:
        details = await self.list_installed_details()
        return [d["name"] for d in details]

    async def list_loaded_details(self) -> list[dict]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(self._url("/api/ps"))
            response.raise_for_status()
            payload = response.json()

        models = payload.get("models", []) if isinstance(payload, dict) else []
        details: list[dict] = []
        for item in models:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("model") or "").strip()
            if not name:
                continue
            vram_bytes = int(item.get("size_vram") or item.get("vram") or item.get("size") or 0)
            # ``size`` is the model's total footprint; ``size_vram`` is the part
            # actually resident on GPU. When size_vram < size the model spilled
            # to CPU (partial offload) — the spill-reload monitor uses this gap.
            total_bytes = int(item.get("size") or vram_bytes)
            details.append(
                {
                    "name": name,
                    "model": str(item.get("model") or name),
                    "size_vram": vram_bytes,
                    "size_total": total_bytes,
                    "digest": str(item.get("digest") or ""),
                }
            )
        return details

    async def list_loaded(self) -> list[str]:
        details = await self.list_loaded_details()
        return [d["name"] for d in details]

    @staticmethod
    def _is_embed_model(model_ref: str) -> bool:
        name = model_ref.lower()
        return "embed" in name or "nomic-embed" in name or "mxbai-embed" in name

    async def load(
        self,
        model_ref: str,
        keep_alive: str | int | None = None,
        options: dict | None = None,
    ) -> None:
        keep_alive_value = settings.ollama_keep_alive if keep_alive is None else keep_alive
        # 300s covers cold starts of ~30B models with large KV reservations
        # (llama-server spawn + 20GB blob read from cold disk + 160k KV alloc
        # + first-of-day CUDA kernel compile). The previous 180s was tripping
        # gemma4:26b-ctx160k whenever Ollama needed to re-read the weights
        # from disk; successful loads were observed up to ~172s warm, so cold
        # starts legitimately overflow a 180s cap. Ollama does not cancel the
        # load on client disconnect, so a timeout here surfaces to the user as
        # a 503 even though the model finishes loading a minute later.
        async with httpx.AsyncClient(timeout=300.0) as client:
            if self._is_embed_model(model_ref):
                payload: dict[str, object] = {
                    "model": model_ref,
                    "input": "",
                    "keep_alive": keep_alive_value,
                }
                if options:
                    payload["options"] = options
                response = await client.post(self._url("/api/embed"), json=payload)
            else:
                payload = {
                    "model": model_ref,
                    "prompt": "",
                    "stream": False,
                    "keep_alive": keep_alive_value,
                }
                if options:
                    payload["options"] = options
                response = await client.post(self._url("/api/generate"), json=payload)
            response.raise_for_status()

    async def unload(self, model_ref: str) -> None:
        await self.load(model_ref, keep_alive=0)

    async def delete(self, model_ref: str) -> None:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.delete(self._url("/api/delete"), json={"model": model_ref})
            response.raise_for_status()

    async def pull(
        self,
        model_ref: str,
        progress_callback: Callable[[float, float | None], None],
    ) -> Path:
        """Download (or update) an Ollama tag into the shared Ollama store.

        oCabra fetches it from the registry itself (``pull_from_registry``):
        Ollama does not have to be installed or running to download from its
        library, and the store keeps Ollama's own layout, so a daemon started
        later lists and serves the same tags. The daemon is only a fallback
        when the direct download fails and it is enabled and running.
        """
        try:
            return await self.pull_from_registry(model_ref, progress_callback)
        except Exception as exc:
            if not settings.ollama_enabled:
                raise
            logger.warning(
                "direct registry pull of %s failed (%s); trying the Ollama daemon",
                model_ref,
                exc,
            )
            try:
                return await self._pull_via_daemon(model_ref, progress_callback)
            except httpx.ConnectError:
                raise exc from None

    async def pull_from_registry(
        self,
        model_ref: str,
        progress_callback: Callable[[float, float | None], None],
        *,
        root: str | Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> Path:
        """Download an Ollama tag without the daemon (OCI registry protocol).

        Writes ``<root>/manifests/<host>/<ns>/<name>/<tag>`` and
        ``<root>/blobs/sha256-<hex>`` exactly like ``ollama pull`` does, checking
        each blob's sha256. Blobs already present are skipped.
        """
        import hashlib

        from ocabra.core.artifacts import ollama_manifest_relpath, ollama_root

        store = Path(root or ollama_root())
        relpath = ollama_manifest_relpath(model_ref)
        host, _, rest = relpath.partition("/")
        repo, _, tag = rest.rpartition("/")
        base = f"https://{host}/v2/{repo}"
        accept = (
            "application/vnd.docker.distribution.manifest.v2+json, "
            "application/vnd.oci.image.manifest.v1+json"
        )
        started = time.monotonic()
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True, transport=transport
        ) as client:
            resp = await client.get(f"{base}/manifests/{tag}", headers={"Accept": accept})
            if resp.status_code == 404:
                raise RuntimeError(f"Ollama tag not found in the registry: {model_ref}")
            resp.raise_for_status()
            manifest_raw = resp.content
            manifest = json.loads(manifest_raw)
            blobs = [*(manifest.get("layers") or []), manifest.get("config") or {}]
            blobs = [b for b in blobs if b.get("digest")]
            total = float(sum(int(b.get("size") or 0) for b in blobs)) or 1.0
            done = 0.0
            (store / "blobs").mkdir(parents=True, exist_ok=True)
            for blob in blobs:
                digest = str(blob["digest"])
                algo, _, hexdigest = digest.partition(":")
                if algo != "sha256" or not re.fullmatch(r"[0-9a-f]{64}", hexdigest):
                    raise RuntimeError(f"unexpected blob digest {digest!r}")
                target = store / "blobs" / f"sha256-{hexdigest}"
                if target.exists() and target.stat().st_size == int(blob.get("size") or -1):
                    done += float(blob.get("size") or 0)
                    continue
                hasher = hashlib.sha256()
                async with client.stream("GET", f"{base}/blobs/{digest}") as r:
                    r.raise_for_status()
                    # Concurrent tags may share a blob. Publish only verified copies.
                    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
                        partial = Path(staging) / "blob"
                        with partial.open("wb") as fh:
                            async for chunk in r.aiter_bytes(1024 * 1024):
                                fh.write(chunk)
                                hasher.update(chunk)
                                done += len(chunk)
                                elapsed = max(time.monotonic() - started, 1e-6)
                                progress_callback(
                                    min(99.9, done / total * 100.0), done / (1024 * 1024) / elapsed
                                )
                        if hasher.hexdigest() != hexdigest:
                            raise RuntimeError(f"sha256 mismatch for {digest} of {model_ref}")
                        partial.replace(target)
        manifest_path = store / "manifests" / relpath
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes(manifest_raw)
        progress_callback(100.0, None)
        logger.info("ollama tag %s pulled from the registry into %s", model_ref, store)
        return Path(settings.models_dir) / "ollama" / model_ref.replace(":", "_")

    async def _pull_via_daemon(
        self,
        model_ref: str,
        progress_callback: Callable[[float, float | None], None],
    ) -> Path:
        started = time.monotonic()
        last_pct = 0.0
        saw_success = False

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST",
                self._url("/api/pull"),
                json={"model": model_ref, "stream": True},
            ) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    text_line = line.strip()
                    if not text_line:
                        continue

                    try:
                        data = json.loads(text_line)
                    except json.JSONDecodeError:
                        continue

                    if data.get("error"):
                        raise RuntimeError(str(data["error"]))
                    status = str(data.get("status") or "").lower()
                    if status == "success":
                        saw_success = True
                        continue
                    if status == "error":
                        error = str(data.get("error") or f"ollama pull failed for {model_ref}")
                        raise RuntimeError(error)

                    completed = float(data.get("completed") or 0.0)
                    total = float(data.get("total") or 0.0)
                    pct = last_pct
                    if total > 0:
                        pct = min(100.0, completed / total * 100.0)

                    elapsed = max(time.monotonic() - started, 1e-6)
                    speed = (completed / (1024 * 1024)) / elapsed if completed else None
                    progress_callback(pct, speed)
                    last_pct = pct

        if not saw_success:
            logger.warning("ollama_pull_missing_success_marker: %s", model_ref)

        progress_callback(100.0, None)
        return Path(settings.models_dir) / "ollama" / model_ref.replace(":", "_")
