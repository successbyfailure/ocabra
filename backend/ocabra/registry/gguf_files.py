"""Which GGUF files of a Hugging Face repo are models, and what each one needs.

A GGUF repo mixes main models with files that only make sense next to one:
vision projectors (``mmproj-*``), speculative-decoding heads (MTP, DFlash,
DSpark, Gemma 4 "assistant" drafts), LoRA adapters and lookup tables (the
Qwen4 n-gram / per-layer-embedding table that a build loads as the second part
of its split). Offered as variants of their own they downloaded fine and then
failed to load ("CLIP cannot be used as main model", "illegal split file idx:
1", "Gemma4Assistant requires ctx_other"), so the variant list and the
download both go through this module.

A split GGUF (``X-00001-of-00003.gguf``) is one model: llama.cpp opens the first
part and expects the rest *next to it, under the same naming*. Repos do not
always store them like that: ISTA-DASLab's Qwen4 GSQ-RCO builds keep their
second part as a shared table in ``ngram/`` under a different name and tell
the user to link it. ``plan_artifact`` returns the repo files to fetch and the
links that rebuild the layout llama.cpp expects.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)

# Marker -> kind, matched as a whole token of the repo path (folders included)
# so "mtp-patch/" or "ngram/" mark their files, while a model name that merely
# contains the letters (e.g. "OpenAssistant") does not.
_COMPANION_MARKERS: dict[str, str] = {
    "mmproj": "projector",
    "mtp": "draft",
    "nextn": "draft",
    "draft": "draft",
    "dflash": "draft",
    "dspark": "draft",
    "assistant": "draft",
    "lora": "adapter",
    "imatrix": "imatrix",
    "ngram": "table",
    "n-gram": "table",
    "ple": "table",
}
_COMPANION_RE = re.compile(
    r"(?:^|[-_./ ])(" + "|".join(re.escape(m) for m in _COMPANION_MARKERS) + r")(?=[-_./ ]|$)",
    re.IGNORECASE,
)


def split_info(path: str) -> tuple[str, int, int] | None:
    """``(stem, part_no, part_count)`` of a split GGUF's basename, else ``None``."""
    match = _SPLIT_RE.match(PurePosixPath(path).name)
    if not match:
        return None
    return match.group("stem"), int(match.group("no")), int(match.group("count"))


# Draft markers also name main models that carry their own MTP layer
# ("...-CODER-MAX-MTP-Q4_K_M.gguf": 146 such files among the 25 most
# downloaded "MTP-GGUF" repos, 2026-12-22). A draft head is a folder or the
# start of its file name ("MTP/...", "mtp-gemma-...", "dflash-Qwen4-...").
# "assistant" stays a marker anywhere: Gemma 4's drafts are
# "gemma-4-E4B-it-assistant-Q8_0.gguf".
_PREFIX_ONLY = {"mtp", "nextn", "draft", "dflash", "dspark"}


def companion_kind(path: str) -> str | None:
    """Why a GGUF is not a main model (``projector``, ``draft``, ``adapter``,
    ``imatrix``, ``table``), or ``None`` when it is one."""
    lowered = path.lower()
    *folders, name = lowered.split("/")
    for match in _COMPANION_RE.finditer(lowered):
        marker = match.group(1)
        if marker in _PREFIX_ONLY:
            in_folder = marker in {f for folder in folders for f in re.split(r"[-_. ]", folder)}
            if not in_folder and not re.match(rf"{re.escape(marker)}[-_.]", name):
                continue
        return _COMPANION_MARKERS[marker]
    return None


def is_main_gguf(path: str) -> bool:
    """A GGUF llama.cpp can open as the model: not a companion file and, when
    split, the first part (the others are opened through it)."""
    if not path.lower().endswith(".gguf") or companion_kind(path) is not None:
        return False
    info = split_info(path)
    return info is None or info[1] == 1


@dataclass
class GgufPlan:
    """What installing one GGUF build takes."""

    primary: str
    # Repo files that make up the weights (every part of a split).
    files: list[str] = field(default_factory=list)
    # ``(local_path, repo_path)``: links that put a part where llama.cpp looks.
    links: list[tuple[str, str]] = field(default_factory=list)
    # Part numbers nothing in the repo provides.
    missing: list[int] = field(default_factory=list)
    # The lookup table used as the missing part, if any.
    table: str | None = None
    size: int = 0


def _part_name(stem: str, no: int, count: int) -> str:
    return f"{stem}-{no:05d}-of-{count:05d}.gguf"


def _sibling_path(primary: str, name: str) -> str:
    parent = PurePosixPath(primary).parent
    return name if str(parent) in {"", "."} else str(parent / name)


def table_candidates(sizes: dict[str, int]) -> list[str]:
    """Lookup-table GGUFs of the repo, smallest first (the cheaper download)."""
    tables = [n for n in sizes if n.lower().endswith(".gguf") and companion_kind(n) == "table"]
    return sorted(tables, key=lambda n: (sizes.get(n) or 0, n.lower()))


def plan_artifact(primary: str, sizes: dict[str, int], table: str | None = None) -> GgufPlan:
    """Files and links for *primary* given the repo listing ``{path: size}``.

    Split parts are found by basename anywhere in the repo. When exactly one
    part is missing and the repo ships lookup tables, *table* (or the smallest
    one) stands in for it, linked under the part's name.
    """
    plan = GgufPlan(primary=primary, files=[primary])
    info = split_info(primary)
    if info is not None:
        stem, _, count = info
        by_name: dict[str, list[str]] = {}
        for name in sizes:
            by_name.setdefault(PurePosixPath(name).name, []).append(name)
        primary_dir = PurePosixPath(primary).parent
        for no in range(2, count + 1):
            expected = _part_name(stem, no, count)
            candidates = by_name.get(expected, [])
            if not candidates:
                plan.missing.append(no)
                continue
            # Same folder as the first part first: that one needs no link.
            found = sorted(candidates, key=lambda n: PurePosixPath(n).parent != primary_dir)[0]
            plan.files.append(found)
            local = _sibling_path(primary, expected)
            if found != local:
                plan.links.append((local, found))
        if len(plan.missing) == 1:
            tables = table_candidates(sizes)
            chosen = table if table in tables else (tables[0] if tables else None)
            if chosen is not None:
                plan.table = chosen
                plan.files.append(chosen)
                plan.links.append(
                    (_sibling_path(primary, _part_name(stem, plan.missing[0], count)), chosen)
                )
                plan.missing = []
    plan.size = sum(sizes.get(name) or 0 for name in plan.files)
    return plan


def link_split_parts(root: Path, links: list[tuple[str, str]]) -> None:
    """Create each ``(local_path, repo_path)`` link under *root* (relative, so the
    folder can be moved). An existing file with the part's name is kept unless
    it is a link: re-pointing a link is how a later download switches tables.
    """
    for local, target in links:
        link = root / local
        real = root / target
        rel = os.path.relpath(real, link.parent)
        if link.is_symlink():
            if os.readlink(link) == rel:
                continue
            link.unlink()
        elif link.exists():
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(rel)
