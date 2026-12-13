"""Anotações semânticas (annotations.jsonl): exclusão de intervalos e estado da revisão (I4-D).

Nunca alteram vídeo, tabelas ou a validade temporal. Intervalos em CLOCK_MONOTONIC, início
inclusivo e fim exclusivo, comparados com `capture_ns`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable

INTERVAL_STATUSES = ("candidate", "confirmed", "rejected")
REVIEW_STATUSES = ("pending", "approved")
_EXCLUSION_KEYS = {"type", "session_id", "start_ns", "end_ns", "reason", "origin", "status"}
_REVIEW_KEYS = {"type", "session_id", "status", "origin"}
_MAX_RECORDS = 10_000
CANONICALIZATION = "neuropilot-semantic-v1"


@dataclass(frozen=True)
class Exclusion:
    start_ns: int
    end_ns: int
    reason: str
    origin: str
    status: str

    def contains(self, capture_ns: int) -> bool:
        return self.start_ns <= capture_ns < self.end_ns


@dataclass(frozen=True)
class Annotations:
    exclusions: tuple[Exclusion, ...] = ()
    review_status: str = "pending"
    errors: tuple[str, ...] = ()
    present: bool = False
    approved_digest: str | None = None

    def status_of(self, capture_ns: int) -> str | None:
        """'confirmed', 'candidate' ou None (fora de intervalo não rejeitado)."""
        for item in self.exclusions:
            if item.status != "rejected" and item.contains(capture_ns):
                return item.status
        return None


def content_digest(
    session_id: str, exclusions: Iterable[Exclusion], artifacts: dict[str, str]
) -> str:
    """SHA-256 do conteúdo revisado.

    Canonicalização: JSON UTF-8 com chaves ordenadas, sem espaços, com a identidade da sessão
    (`session_id` e SHA-256 de `artifacts`) e todos os intervalos, inclusive `candidate` e
    `rejected`, como [start_ns, end_ns, status, reason, origin] em ordem crescente. O registro
    de revisão (e o próprio digest) fica de fora.
    """
    content = {
        "canonicalization": CANONICALIZATION,
        "session_id": session_id,
        "artifacts": artifacts,
        "exclusions": sorted(
            [e.start_ns, e.end_ns, e.status, e.reason, e.origin] for e in exclusions),
    }
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse(data: object, session_id: str) -> "Exclusion | tuple[str, str | None]":
    """Exclusion, ou (status, digest) de um registro de revisão. ValueError se inválido."""
    if not isinstance(data, dict):
        raise ValueError("registro deve ser um objeto JSON")
    keys = {"exclusion": _EXCLUSION_KEYS, "review": _REVIEW_KEYS}.get(data.get("type"))
    if keys is None:
        raise ValueError(f"tipo desconhecido: {data.get('type')!r}")
    # content_digest é opcional na leitura: aprovação sem ele fica pendente, não inválida.
    if set(data) - ({"content_digest"} if data["type"] == "review" else set()) != keys:
        raise ValueError(f"campos devem ser exatamente {sorted(keys)}")
    if data["session_id"] != session_id:
        raise ValueError("session_id de outra sessão")
    if not isinstance(data["origin"], str) or not data["origin"].strip():
        raise ValueError("origin obrigatório")
    if data["type"] == "review":
        if data["status"] not in REVIEW_STATUSES:
            raise ValueError(f"status de revisão inválido: {data['status']!r}")
        digest = data.get("content_digest")
        return data["status"], digest if isinstance(digest, str) else None
    start, end = data["start_ns"], data["end_ns"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end < 2**63:
        raise ValueError("start_ns/end_ns devem ser int64 com start_ns < end_ns")
    if data["status"] not in INTERVAL_STATUSES:
        raise ValueError(f"status de intervalo inválido: {data['status']!r}")
    if not isinstance(data["reason"], str) or not data["reason"].strip():
        raise ValueError("reason obrigatório")
    return Exclusion(start, end, data["reason"], data["origin"], data["status"])


def load_annotations(
    path: Path, session_id: str, *, session_start_ns: int | None, session_end_ns: int | None
) -> Annotations:
    """Arquivo ausente = revisão pendente. Erros são acumulados; nada é descartado em silêncio.

    `session_end_ns` é exclusivo (último capture_ns mais um intervalo nominal).
    """
    path = Path(path)
    if not path.exists():
        return Annotations()
    exclusions: list[Exclusion] = []
    reviews: list[tuple[str, str | None]] = []
    errors: list[str] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                if number > _MAX_RECORDS:
                    errors.append(f"mais de {_MAX_RECORDS} registros")
                    break
                try:
                    parsed = _parse(json.loads(line), session_id)
                except (ValueError, KeyError, TypeError) as exc:
                    errors.append(f"linha {number}: {exc}")
                    continue
                if isinstance(parsed, tuple):
                    reviews.append(parsed)
                elif session_start_ns is None or session_end_ns is None:
                    errors.append(f"linha {number}: limites da sessão indisponíveis")
                elif parsed.start_ns < session_start_ns or parsed.end_ns > session_end_ns:
                    errors.append(f"linha {number}: intervalo fora da sessão")
                else:
                    exclusions.append(parsed)
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"leitura: {exc}")
    exclusions.sort(key=lambda item: item.start_ns)
    active = [item for item in exclusions if item.status != "rejected"]
    for previous, current in zip(active, active[1:]):
        if current.start_ns < previous.end_ns:
            errors.append(f"intervalos sobrepostos a partir de {current.start_ns}")
    if len(reviews) > 1:
        errors.append("mais de um registro de revisão")
    return Annotations(
        exclusions=tuple(exclusions),
        review_status=reviews[0][0] if len(reviews) == 1 else "pending",
        approved_digest=reviews[0][1] if len(reviews) == 1 else None,
        errors=tuple(errors),
        present=True,
    )
