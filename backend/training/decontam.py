"""Decontaminación de datasets de entrenamiento contra BFCL v4.

Carga las preguntas de BFCL (los ``BFCL_v4_*.json`` del repo
``ShishirPatil/gorilla`` en el commit que usa el runner de Benchmarks, o una
copia local) y construye un índice con:

- los n-gramas (13 por defecto) de cada mensaje de las preguntas, tras
  normalizar (NFKC, minúsculas, sin puntuación; cada carácter CJK cuenta como
  un token porque esos idiomas no separan palabras con espacios);
- las preguntas completas normalizadas (las cortas no tienen 13-gramas);
- por cada conjunto de nombres de función de BFCL, los n-gramas cortos de sus
  preguntas (mismo conjunto de funciones + misma pregunta = caso de BFCL).

No depende de nada fuera de la biblioteca estándar: corre igual en la imagen de
Unsloth que en el venv del backend.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

BFCL_COMMIT = "f7cf7359b7ac615a0b294831c5ba2bc95ee4a000"
BFCL_DATA_PATH = "berkeley-function-call-leaderboard/bfcl_eval/data"
BFCL_RAW_URL = "https://raw.githubusercontent.com/ShishirPatil/gorilla/{commit}/{path}/{name}"

# Ficheros de preguntas de BFCL v4 en ese commit (verificado con la API de
# GitHub el 2026-12-03). format_sensitivity es un índice de ids, no preguntas:
# se descarga igual y el lector lo ignora.
BFCL_QUESTION_FILES = [
    "BFCL_v4_format_sensitivity.json",
    "BFCL_v4_irrelevance.json",
    "BFCL_v4_live_irrelevance.json",
    "BFCL_v4_live_multiple.json",
    "BFCL_v4_live_parallel.json",
    "BFCL_v4_live_parallel_multiple.json",
    "BFCL_v4_live_relevance.json",
    "BFCL_v4_live_simple.json",
    "BFCL_v4_memory.json",
    "BFCL_v4_multi_turn_base.json",
    "BFCL_v4_multi_turn_long_context.json",
    "BFCL_v4_multi_turn_miss_func.json",
    "BFCL_v4_multi_turn_miss_param.json",
    "BFCL_v4_multiple.json",
    "BFCL_v4_parallel.json",
    "BFCL_v4_parallel_multiple.json",
    "BFCL_v4_simple_java.json",
    "BFCL_v4_simple_javascript.json",
    "BFCL_v4_simple_python.json",
    "BFCL_v4_web_search.json",
]
# Conversaciones previas de la categoría memory: también son texto de usuario
# que el modelo ve durante la evaluación.
BFCL_EXTRA_FILES = [
    "memory_prereq_conversation/memory_customer.json",
    "memory_prereq_conversation/memory_finance.json",
    "memory_prereq_conversation/memory_healthcare.json",
    "memory_prereq_conversation/memory_notetaker.json",
    "memory_prereq_conversation/memory_student.json",
]

_CJK = "぀-ヿ㐀-䶿一-鿿가-힯豈-﫿"
_TOKEN_RE = re.compile(rf"[{_CJK}]|[^\W_{_CJK}]+")


def tokenize(text: str) -> list[str]:
    """Normaliza (NFKC, minúsculas, sin puntuación) y parte en tokens."""
    if not text:
        return []
    return _TOKEN_RE.findall(unicodedata.normalize("NFKC", text).lower())


def ngram_hashes(tokens: list[str], n: int) -> set[int]:
    """Hashes de los n-gramas de ``tokens`` (vacío si hay menos de n)."""
    if len(tokens) < n:
        return set()
    return {hash(tuple(tokens[i : i + n])) for i in range(len(tokens) - n + 1)}


def normalize_function_name(name: str) -> str:
    """BFCL usa ``modulo.funcion``; los datasets suelen cambiar el punto."""
    return name.strip().lower().replace(".", "_")


class BfclIndex:
    """Índice de contaminación contra las preguntas de BFCL."""

    def __init__(self, n: int = 13, exact_min_tokens: int = 4, function_set_ngram: int = 6):
        self.n = n
        self.exact_min_tokens = exact_min_tokens
        self.function_set_ngram = function_set_ngram
        self.ngrams: set[int] = set()
        self.questions: set[str] = set()
        self.function_sets: dict[frozenset[str], set[int]] = {}
        self.function_set_questions: dict[frozenset[str], set[str]] = {}
        self.entries = 0
        self.files: list[str] = []

    # -- construcción ------------------------------------------------------
    def add_entry(self, texts: Iterable[str], function_names: Iterable[str] = ()) -> None:
        """Añade un caso de BFCL: sus textos y los nombres de sus funciones."""
        self.entries += 1
        names = frozenset(normalize_function_name(n) for n in function_names if n)
        for text in texts:
            tokens = tokenize(text)
            if not tokens:
                continue
            self.ngrams |= ngram_hashes(tokens, self.n)
            if len(tokens) >= self.exact_min_tokens:
                self.questions.add(" ".join(tokens))
            if names:
                self.function_sets.setdefault(names, set()).update(
                    ngram_hashes(tokens, self.function_set_ngram)
                )
                self.function_set_questions.setdefault(names, set()).add(" ".join(tokens))

    def add_file(self, path: Path) -> int:
        """Lee un fichero de BFCL (JSON por línea). Devuelve casos añadidos."""
        added = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue  # format_sensitivity: JSON multilínea sin preguntas
                if not isinstance(entry, dict) or "question" not in entry:
                    continue
                texts = list(_iter_question_texts(entry.get("question")))
                names = [
                    f.get("name", "") for f in entry.get("function") or [] if isinstance(f, dict)
                ]
                self.add_entry(texts, names)
                added += 1
        self.files.append(path.name)
        return added

    @classmethod
    def from_dir(cls, directory: Path, **kwargs) -> BfclIndex:
        index = cls(**kwargs)
        paths = sorted(directory.glob("BFCL_v4_*.json"))
        paths += sorted((directory / "memory_prereq_conversation").glob("*.json"))
        if not paths:
            raise FileNotFoundError(f"no hay ficheros BFCL_v4_*.json en {directory}")
        for path in paths:
            index.add_file(path)
        return index

    # -- consulta ----------------------------------------------------------
    def check(self, user_texts: Iterable[str], tool_names: Iterable[str] = ()) -> str | None:
        """Motivo de contaminación o None si el ejemplo está limpio."""
        token_lists = [t for t in (tokenize(x) for x in user_texts) if t]
        for tokens in token_lists:
            if ngram_hashes(tokens, self.n) & self.ngrams:
                return f"ngram{self.n}"
            if len(tokens) >= self.exact_min_tokens and " ".join(tokens) in self.questions:
                return "exact_question"
        names = frozenset(normalize_function_name(n) for n in tool_names if n)
        if names and names in self.function_sets:
            grams = self.function_sets[names]
            questions = self.function_set_questions[names]
            for tokens in token_lists:
                if " ".join(tokens) in questions or (
                    ngram_hashes(tokens, self.function_set_ngram) & grams
                ):
                    return "function_set+question"
        return None

    def shares_function_set(self, tool_names: Iterable[str]) -> bool:
        """Mismo conjunto de funciones que un caso de BFCL (solo informativo)."""
        names = frozenset(normalize_function_name(n) for n in tool_names if n)
        return bool(names) and names in self.function_sets

    def summary(self) -> dict:
        return {
            "entries": self.entries,
            "files": len(self.files),
            "ngram": self.n,
            "ngrams": len(self.ngrams),
            "questions": len(self.questions),
            "function_sets": len(self.function_sets),
        }


def _iter_question_texts(question) -> Iterable[str]:
    """Textos de ``question``: lista de turnos, cada uno lista de mensajes."""
    if isinstance(question, str):
        yield question
        return
    if not isinstance(question, list):
        return
    for turn in question:
        messages = turn if isinstance(turn, list) else [turn]
        for msg in messages:
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                yield msg["content"]
            elif isinstance(msg, str):
                yield msg


def fetch_bfcl(
    dest: Path,
    commit: str = BFCL_COMMIT,
    log: Callable[[str, int], None] | None = None,
) -> Path:
    """Descarga (si faltan) los ficheros de preguntas de BFCL a ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    names = BFCL_QUESTION_FILES + BFCL_EXTRA_FILES
    for i, name in enumerate(names, 1):
        target = dest / name
        if target.exists() and target.stat().st_size > 0:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = BFCL_RAW_URL.format(commit=commit, path=BFCL_DATA_PATH, name=name)
        req = urllib.request.Request(url, headers={"User-Agent": "ocabra-build-mix"})
        with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 - URL fija
            data = resp.read()
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        if log:
            log(name, i)
    return dest
