"""Estatísticas com memória limitada (I4-D).

Percentis por histograma esparso: resolução de 1 µs até 100 ms de magnitude e de 100 µs até
10 s; acima disso, um único balde representado pelo extremo observado. Cada valor é
representado pela borda **superior** do seu balde, portanto o percentil nunca é menor que o
exato e a comparação `percentil <= limite` é exata para limites múltiplos de 1 µs (até 100 ms).
Contagem, mínimo, máximo e média são exatos. No máximo ~400 mil baldes.
"""

from __future__ import annotations

from collections import deque

_FINE_NS, _FINE_LIMIT_NS = 1_000, 100_000_000
_COARSE_NS, _COARSE_LIMIT_NS = 100_000, 10_000_000_000
_OVERFLOW_NS = _COARSE_LIMIT_NS + 1


def _bucket(value: int) -> int:
    """Borda superior do balde de `value`."""
    magnitude = abs(value)
    if magnitude > _COARSE_LIMIT_NS:
        return _OVERFLOW_NS if value > 0 else -_OVERFLOW_NS
    step = _FINE_NS if magnitude <= _FINE_LIMIT_NS else _COARSE_NS
    return -(-value // step) * step


class NsHistogram:
    """Distribuição de durações inteiras em nanossegundos."""

    def __init__(self) -> None:
        self._bins: dict[int, int] = {}
        self.count = 0
        self.total = 0
        self.min: int | None = None
        self.max: int | None = None

    def add(self, value: int) -> None:
        key = _bucket(value)
        self._bins[key] = self._bins.get(key, 0) + 1
        self.count += 1
        self.total += value
        if self.min is None or value < self.min:
            self.min = value
        if self.max is None or value > self.max:
            self.max = value

    @property
    def bins(self) -> int:
        return len(self._bins)

    def _representative(self, key: int) -> int:
        if key == _OVERFLOW_NS:
            return self.max
        return max(self.min, min(self.max, key))

    def quantiles(self, *qs: float) -> list[float | None]:
        """Percentis com interpolação linear entre posições; `qs` em ordem crescente."""
        bins = self._bins.copy()  # cópia atômica: o produtor pode estar acrescentando
        count = sum(bins.values())
        if not count:
            return [None] * len(qs)
        ranks = []
        for q in qs:
            position = (count - 1) * q
            low = int(position)
            ranks.append((low, min(low + 1, count - 1), position - low))
        wanted = sorted({r for low, high, _ in ranks for r in (low, high)})
        values: dict[int, int] = {}
        seen = index = 0
        for key in sorted(bins):
            seen += bins[key]
            while index < len(wanted) and wanted[index] < seen:
                values[wanted[index]] = self._representative(key)
                index += 1
        return [values[low] + (values[high] - values[low]) * frac for low, high, frac in ranks]

    def summary_ns(self) -> dict:
        """Valores para decisão: percentis conservadores, sem arredondar."""
        p95, p99 = self.quantiles(0.95, 0.99)
        return {"count": self.count, "p95": p95, "p99": p99}

    def summary_ms(self) -> dict:
        if not self.count:
            return {"count": 0}
        p50, p95, p99 = self.quantiles(0.50, 0.95, 0.99)
        return {
            "count": self.count,
            "min_ms": round(self.min / 1e6, 3),
            "p50_ms": round(p50 / 1e6, 3),
            "mean_ms": round(self.total / self.count / 1e6, 3),
            "p95_ms": round(p95 / 1e6, 3),
            "p99_ms": round(p99 / 1e6, 3),
            "max_ms": round(self.max / 1e6, 3),
        }


class FrameTiming:
    """Cadência dos frames: distribuição global e janela deslizante sobre o PTS.

    A janela é avaliada a cada frame, somente depois de decorrida uma janela completa desde o
    primeiro frame; a primeira janela completa cobre o início da sessão. Sessão mais curta que
    a janela não tem cadência local (indisponível).
    """

    def __init__(self, target_fps: int, window_ns: int = 1_000_000_000) -> None:
        self._slow_ns = 1_500_000_000 // target_fps
        self.window_ns = window_ns
        # Teto: PTS quase iguais não fazem a janela crescer (saturada, segue muito acima do mínimo).
        self._window: deque[int] = deque(maxlen=max(1000, 4 * target_fps))
        self._window_broken = False
        self.intervals = NsHistogram()
        self.first_ns: int | None = None
        self.last_ns: int | None = None
        self.min_window_frames: int | None = None
        self.windows_evaluated = self.zero_intervals = 0
        self.count = self.gaps = self.regressions = self.duplicates = self.slow = 0
        self.invalid = self.clock_unreliable = 0
        self.max_uncertainty_ns: int | None = None

    def add(self, frame) -> None:
        self.count += 1
        self.gaps += frame.gap_detected
        self.regressions += frame.timestamp_regression
        self.duplicates += frame.duplicate_frame
        self.invalid += not frame.valid
        self.clock_unreliable += not frame.clock_reliable
        self.max_uncertainty_ns = max(frame.conversion_uncertainty_ns, self.max_uncertainty_ns or 0)
        now = frame.pts_ns
        if self.last_ns is None:
            self.first_ns = now
        else:
            interval = now - self.last_ns
            self.intervals.add(interval)
            self.slow += interval > self._slow_ns
            self.zero_intervals += interval == 0
            if interval <= 0:  # sessão já reprovada; a janela local deixa de ser calculada
                self._window_broken = True
                self._window.clear()
        self.last_ns = now
        if self._window_broken:
            return
        self._window.append(now)
        while self._window[0] <= now - self.window_ns:
            self._window.popleft()
        if now - self.first_ns >= self.window_ns:
            frames = len(self._window)
            self.windows_evaluated += 1
            if self.min_window_frames is None or frames < self.min_window_frames:
                self.min_window_frames = frames

    @property
    def effective_fps(self) -> float | None:
        span = (self.last_ns - self.first_ns) if self.count > 1 else 0
        return (self.count - 1) * 1e9 / span if span > 0 else None

    @property
    def min_window_fps(self) -> float | None:
        if self.min_window_frames is None:
            return None
        return self.min_window_frames * 1e9 / self.window_ns

    def summary(self) -> dict:
        p50, p95, p99 = self.intervals.quantiles(0.50, 0.95, 0.99)
        stats = {
            name: None if value is None else round(value / 1e6, 3)
            for name, value in (("p50", p50), ("p95", p95), ("p99", p99), ("max", self.intervals.max))
        }
        fps = self.effective_fps
        return {
            "frames": self.count,
            "effective_fps": None if fps is None else round(fps, 3),
            "interval_ms": stats,
            "local_window_s": self.window_ns / 1e9,
            "local_windows_evaluated": self.windows_evaluated,
            "min_local_fps": self.min_window_fps,
            "intervals_over_1_5x_nominal": self.slow,
            "zero_intervals": self.zero_intervals,
            "gaps": self.gaps,
            "timestamp_regressions": self.regressions,
            "duplicate_content_frames": self.duplicates,
            "invalid_frames": self.invalid,
            "clock_unreliable_frames": self.clock_unreliable,
        }
