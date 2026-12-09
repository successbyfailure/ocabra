"""Generate docs/CONFIG.md from docs/config-reference.env and ocabra.config_catalog.

    cd backend && python scripts/gen_config_docs.py          # write docs/CONFIG.md
    cd backend && python scripts/gen_config_docs.py --check  # exit 1 if stale

The reference file holds every variable with its default and a comment; the
catalog says where each one is changed (.env, which panel page, or nowhere
usually). backend/tests/test_env_example.py fails when CONFIG.md is stale.
"""

from __future__ import annotations

import re
import sys
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / "docs" / "config-reference.env"
OUTPUT = REPO / "docs" / "CONFIG.md"

_KEY = re.compile(r"^(?P<commented>#\s*)?(?P<key>[A-Z][A-Z0-9_]+)=(?P<value>.*)$")
_RULE = re.compile(r"^#\s*-{10,}\s*$")


def parse(text: str) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """``[(section, [(key, default, description)])]`` in file order."""
    sections: list[tuple[str, list[tuple[str, str, str]]]] = []
    lines = text.splitlines()
    comment: list[str] = []
    last_was_key = False
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if _RULE.match(line):
            # "# ----" / "# Title" / "# ----"
            if i + 2 < len(lines) and _RULE.match(lines[i + 2].rstrip()):
                sections.append((lines[i + 1].lstrip("# ").strip(), []))
                i += 3
                comment, last_was_key = [], False
                continue
            i += 1
            continue
        match = _KEY.match(line.strip())
        if match and sections:
            if not last_was_key and comment:
                description = " ".join(comment)
            elif last_was_key and sections[-1][1]:
                description = sections[-1][1][-1][2]
            else:
                description = ""
            sections[-1][1].append((match["key"], match["value"].strip(), description))
            comment, last_was_key = [], True
        elif line.startswith("#"):
            if last_was_key:
                comment, last_was_key = [], False
            comment.append(line.lstrip("#").strip())
        else:
            comment, last_was_key = [], False
        i += 1
    return sections


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render(text: str) -> str:
    sys.path.insert(0, str(REPO / "backend"))
    from ocabra.config_catalog import ENV_INSTALL, ENV_REQUIRED, PANEL_LOCATIONS, where

    sections = parse(text)
    total = sum(len(entries) for _, entries in sections)
    by_location: OrderedDict[str, list[str]] = OrderedDict()
    for key in PANEL_LOCATIONS:
        by_location.setdefault(PANEL_LOCATIONS[key], []).append(key.upper())

    out = [
        "# Configuración de oCabra",
        "",
        "<!-- Generado por backend/scripts/gen_config_docs.py desde "
        "docs/config-reference.env y backend/ocabra/config_catalog.py. No lo edites a mano. -->",
        "",
        f"oCabra lee {total} variables, pero una instalación solo necesita las de la",
        "primera lista, y `setup.sh` las escribe. Hay tres sitios donde se ajusta algo:",
        "",
        "1. **`.env`, obligatorias**: secretos y datos del host. Las genera `setup.sh`.",
        "2. **`.env`, de la instalación**: opcionales (proxy, puerto, tokens, imágenes",
        "   publicadas). Están comentadas en `.env.example`.",
        "3. **El panel**: lo que se guarda en Ajustes, Backends o Federación queda en la",
        "   base de datos y **gana a `.env` en cada arranque**. Al final de Ajustes →",
        "   General, «Ajustes cambiados desde el panel» lista esos valores y permite",
        "   volver al original (el de `.env` o el por defecto). Poner una de estas",
        "   variables en `.env` solo da el valor inicial.",
        "",
        "El resto son ajustes finos con un valor por defecto pensado para casi todo el",
        "mundo: se pueden añadir a `.env`, pero rara vez hace falta.",
        "",
        "## Obligatorias (`.env`, las escribe `setup.sh`)",
        "",
        ", ".join(f"`{k}`" for k in ENV_REQUIRED),
        "",
        "## De la instalación (`.env`, opcionales)",
        "",
        ", ".join(f"`{k}`" for k in ENV_INSTALL),
        "",
        "## Se cambian en el panel",
        "",
    ]
    for location, keys in by_location.items():
        out.append(f"- **{location}**: " + ", ".join(f"`{k}`" for k in keys))
    out += ["", "## Referencia completa", ""]
    for title, entries in sections:
        if not entries:
            continue
        out += [
            f"### {title}",
            "",
            "| Variable | Por defecto | Dónde | Descripción |",
            "|---|---|---|---|",
        ]
        for key, default, description in entries:
            shown = f"`{_cell(default)}`" if default else "—"
            out.append(f"| `{key}` | {shown} | {_cell(where(key))} | {_cell(description)} |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    rendered = render(REFERENCE.read_text(encoding="utf-8"))
    if "--check" in sys.argv[1:]:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
        if current != rendered:
            print(
                "docs/CONFIG.md is stale: run backend/scripts/gen_config_docs.py", file=sys.stderr
            )
            return 1
        return 0
    OUTPUT.write_text(rendered, encoding="utf-8")
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
