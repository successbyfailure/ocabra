"""INF-09: the variable reference must describe the settings that really exist.

Since 2026-11-30 the full, commented list lives in ``docs/config-reference.env``
(source of ``docs/CONFIG.md``); ``.env.example`` is the short starting file
with only what an install sets (see ``ocabra.config_catalog``).


``Settings`` uses ``extra="ignore"``, so a variable that nothing reads (a
retired integration, a typo) is dropped without a word, and a setting added to
``config.py`` without a line in ``.env.example`` is invisible to operators. By
2026-11-16 the two had drifted to 313 fields against 213 variables. These tests
keep them in step:

- every key in ``.env.example`` is a setting, or a variable that compose,
  setup.sh, a build script or a direct ``os.environ`` lookup reads;
- every setting is in ``.env.example`` (APP_VERSION excepted: it is ignored);
- a commented ``# KEY=value`` shows the real default: the one in config.py, or
  the ``${KEY:-value}`` that docker-compose passes instead.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from ocabra.config import Settings

REPO = Path(__file__).resolve().parents[2]
ENV_EXAMPLE = REPO / "docs" / "config-reference.env"
SHORT_EXAMPLE = REPO / ".env.example"
# Where the variables that are not settings are read.
CONSUMERS = [
    REPO / "docker-compose.yml",
    REPO / "docker-compose.fat.yml",
    REPO / "setup.sh",
    *sorted((REPO / "backend" / "scripts").glob("*.sh")),
    # os.environ lookups outside Settings (BACKEND_OCI_TOKEN, OCABRA_ENV).
    *sorted((REPO / "backend" / "ocabra").rglob("*.py")),
]
# Settings deliberately left out of .env.example.
NOT_DOCUMENTED = {"APP_VERSION"}  # the validator ignores it: the version is the code's

_LINE = re.compile(r"^(?P<commented>#\s*)?(?P<key>[A-Z][A-Z0-9_]+)=(?P<value>.*)$")

pytestmark = pytest.mark.skipif(not ENV_EXAMPLE.exists(), reason="no docs/ (image build)")


def _entries() -> list[tuple[str, str, bool]]:
    out = []
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        match = _LINE.match(line.strip())
        if match:
            out.append((match["key"], match["value"].strip(), bool(match["commented"])))
    return out


@cache
def _consumers_text(*, shell_only: bool = False) -> str:
    paths = [p for p in CONSUMERS if not (shell_only and p.suffix == ".py")]
    return "\n".join(p.read_text(encoding="utf-8") for p in paths if p.exists())


def _compose_defaults(key: str) -> set[str]:
    text = _consumers_text(shell_only=True)
    return set(re.findall(r"\$\{" + re.escape(key) + r":-([^}]*)\}", text))


def test_cada_clave_del_env_example_la_lee_alguien():
    fields = {name.upper() for name in Settings.model_fields}
    text = _consumers_text()
    nadie = sorted({key for key, _, _ in _entries() if key not in fields and key not in text})
    assert not nadie, f"variables de .env.example que nada lee: {nadie}"


def test_cada_ajuste_esta_en_el_env_example():
    keys = {key for key, _, _ in _entries()}
    faltan = sorted(
        name.upper()
        for name in Settings.model_fields
        if name.upper() not in keys and name.upper() not in NOT_DOCUMENTED
    )
    assert not faltan, f"ajustes de config.py sin documentar en .env.example: {faltan}"


def test_sin_claves_repetidas():
    keys = [key for key, _, _ in _entries()]
    repetidas = sorted({k for k in keys if keys.count(k) > 1})
    assert not repetidas, f"claves repetidas en .env.example: {repetidas}"


def _parse(field, raw: str):
    if raw == "":
        return None
    annotation = field.annotation
    origin = getattr(annotation, "__origin__", None)
    if origin in (list, dict) or annotation in (list, dict):
        return json.loads(raw)
    return TypeAdapter(annotation).validate_python(raw)


def test_los_valores_comentados_son_los_por_defecto():
    fields = {name.upper(): field for name, field in Settings.model_fields.items()}
    mal = []
    for key, value, commented in _entries():
        if not commented:
            continue
        compose = _compose_defaults(key)
        if value in compose:
            continue
        field = fields.get(key)
        if field is None:
            if compose:
                mal.append(f"{key}={value} (compose: {sorted(compose)})")
            continue
        if field.default_factory is not None:
            continue
        default = field.default
        if _parse(field, value) != default and not (value == "" and default in ("", None)):
            mal.append(f"{key}={value} (config.py: {default!r})")
    assert not mal, f"valores comentados que no son el defecto: {mal}"


def test_el_env_example_corto_solo_trae_lo_de_la_instalacion():
    from ocabra.config_catalog import ENV_INSTALL, ENV_REQUIRED

    referencia = {key for key, _, _ in _entries()}
    corto = []
    for line in SHORT_EXAMPLE.read_text(encoding="utf-8").splitlines():
        match = _LINE.match(line.strip())
        if match:
            corto.append(match["key"])
    assert set(corto) <= referencia, sorted(set(corto) - referencia)
    sobran = sorted(set(corto) - set(ENV_REQUIRED) - set(ENV_INSTALL))
    assert not sobran, f".env.example lleva variables que no son de la instalación: {sobran}"
    faltan = sorted(set(ENV_REQUIRED) - set(corto))
    assert not faltan, f".env.example no menciona obligatorias: {faltan}"


def test_config_md_esta_al_dia():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen_config_docs", REPO / "backend" / "scripts" / "gen_config_docs.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    rendered = gen.render(ENV_EXAMPLE.read_text(encoding="utf-8"))
    assert (REPO / "docs" / "CONFIG.md").read_text(encoding="utf-8") == rendered, (
        "docs/CONFIG.md desactualizado: cd backend && python scripts/gen_config_docs.py"
    )


def test_la_api_siempre_numera_las_gpus_como_nvml():
    """Los workers que no fijan CUDA_DEVICE_ORDER (whisper, diffusers, TTS…) la
    heredan: sin ella CUDA ordena «la más rápida primero» y en el hub la GPU 0
    de oCabra (la 3060) era la 1 de CUDA (2026-11-30)."""
    import yaml

    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    env = compose["services"]["api"]["environment"]
    assert env["CUDA_DEVICE_ORDER"] == "${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
    bootstrap = (REPO / "backend" / "ocabra" / "bootstrap.py").read_text(encoding="utf-8")
    assert 'os.environ["CUDA_DEVICE_ORDER"]' in bootstrap
