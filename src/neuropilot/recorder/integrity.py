"""Registro limitado e persistente de perdas irrecuperáveis de integridade (I4-A).

A memória é limitada (só as primeiras evidências são retidas), mas o limite nunca
oculta a falha: contagem total, contagem por tipo e indicador de truncamento são
sempre atualizados. Não existe operação para limpar o indicador.
"""

from __future__ import annotations

import threading

DEFAULT_MAX_INITIAL_EVENTS = 100


class IntegrityLedger:
    """Acumulador thread-safe de eventos de perda de integridade de uma sessão."""

    def __init__(self, max_initial_events: int = DEFAULT_MAX_INITIAL_EVENTS) -> None:
        if max_initial_events <= 0:
            raise ValueError("max_initial_events deve ser positivo.")
        self.max_initial_events = max_initial_events
        self.initial_events: list[dict] = []
        self._counts: dict[str, int] = {}
        self._total = 0
        self._lock = threading.Lock()

    def record(self, event_type: str, detail: dict | None = None) -> None:
        with self._lock:
            self._total += 1
            self._counts[event_type] = self._counts.get(event_type, 0) + 1
            if len(self.initial_events) < self.max_initial_events:
                entry = dict(detail or {})
                if "reason" in entry:
                    entry["cause"] = entry.pop("reason")
                entry["reason"] = event_type
                self.initial_events.append(entry)

    @property
    def total(self) -> int:
        return self._total

    @property
    def compromised(self) -> bool:
        return self._total > 0

    @property
    def truncated(self) -> bool:
        return self._total > len(self.initial_events)

    def counts_by_type(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "unrecoverable_integrity_loss": self._total > 0,
                "total": self._total,
                "counts_by_type": dict(self._counts),
                "initial_events": [dict(e) for e in self.initial_events],
                "truncated": self._total > len(self.initial_events),
            }
