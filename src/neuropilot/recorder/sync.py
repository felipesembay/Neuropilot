"""Sincronização temporal causal entre frames de vídeo e comandos humanos (Etapa 03 — I3-R1).

Implementa:
- Conversão exata (aritmética inteira/racional) de timestamps e relógios
  CLOCK_REALTIME -> CLOCK_MONOTONIC com validação por amostra utilizada, limite
  conservador de extrapolação e separação entre deriva gradual e salto abrupto.
- Indexação de frames preservando timestamps/timebases originais sem contaminação
  de ponteiros por frames inválidos.
- Consolidação atômica de grupos SYN_REPORT com delimitador explícito de fechamento,
  separação entre atualizações dos quatro eixos de voo e eventos de botões/auxiliares,
  detecção de lacunas de action_id e propagação garantida de overflow/desconexão.
- Associação causal backward as-of em streaming: reordenação em O(M log K) tempo e
  O(K) memória (K = registros simultaneamente no heap, com limite explícito), seguida
  de merge causal O(N + M).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import heapq
import time
from typing import Iterable, Iterator

from neuropilot.recorder.config import (
    ClockSamplingConfig,
    validate_clock_limits,
    validate_max_gradual_drift_ppm,
    validate_unmodeled_slew_ppm,
)
from neuropilot.recorder.controller import ActionRecord
from neuropilot.recorder.integrity import DEFAULT_MAX_INITIAL_EVENTS, IntegrityLedger
from neuropilot.recorder.stats import NsHistogram

NS_PER_SECOND = 1_000_000_000
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1
VALID_ALIGNMENT_MODES = ("physical_event_time", "availability_time")


def ticks_to_ns(ticks: int, time_base_num: int, time_base_den: int) -> int:
    """Converte ticks inteiros em timebase racional para nanossegundos sem uso de float."""
    if time_base_num <= 0 or time_base_den <= 0:
        raise ValueError(f"Timebase inválida: {time_base_num}/{time_base_den}")
    num_ns = NS_PER_SECOND * time_base_num
    if num_ns % time_base_den == 0:
        return ticks * (num_ns // time_base_den)
    return int(round(Fraction(ticks * num_ns, time_base_den)))


def _interp_int(x: int, x0: int, y0: int, x1: int, y1: int) -> int:
    """Interpolação linear exata em aritmética racional/inteira."""
    if x1 == x0 or y1 == y0:
        return y0
    return y0 + int(round(Fraction((x - x0) * (y1 - y0), x1 - x0)))


@dataclass(frozen=True)
class ClockPairSample:
    """Amostra emparelhada CLOCK_REALTIME <-> CLOCK_MONOTONIC via bracketing."""

    mono_before_ns: int
    real_ns: int
    mono_after_ns: int

    def __post_init__(self) -> None:
        if self.mono_after_ns < self.mono_before_ns:
            raise ValueError(
                f"Bracket monotônico inválido: {self.mono_after_ns} < {self.mono_before_ns}"
            )

    @property
    def mono_mid_ns(self) -> int:
        return (self.mono_before_ns + self.mono_after_ns) // 2

    @property
    def uncertainty_ns(self) -> int:
        # Conservador: arredonda para cima a semi-largura do bracket
        return (self.mono_after_ns - self.mono_before_ns + 1) // 2

    @property
    def offset_ns(self) -> int:
        """Offset inteiro tal que real_ns ~= mono_mid_ns + offset_ns."""
        return self.real_ns - self.mono_mid_ns


def sample_clock_pair() -> ClockPairSample:
    """Captura uma amostra real CLOCK_REALTIME cercada por CLOCK_MONOTONIC."""
    mono_before = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    real_ns = time.clock_gettime_ns(time.CLOCK_REALTIME)
    mono_after = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    return ClockPairSample(
        mono_before_ns=mono_before,
        real_ns=real_ns,
        mono_after_ns=mono_after,
    )


@dataclass(frozen=True)
class ClockConversionSummary:
    """Diagnóstico da conversão CLOCK_REALTIME -> CLOCK_MONOTONIC na sessão."""

    sample_count: int
    offset_min_ns: int | None
    offset_max_ns: int | None
    offset_span_ns: int | None
    max_step_jump_ns: int | None
    max_excess_jump_ns: int | None
    max_bracket_uncertainty_ns: int | None
    unreliable_brackets_count: int
    bracket_warning: bool
    offset_warning: bool
    clock_jump_detected: bool
    reliable: bool
    reason: str | None
    max_sample_gap_ns: int | None = None
    sample_gap_exceeded: bool = False


class ClockMapper:
    """Converte timestamps CLOCK_REALTIME (ns) para CLOCK_MONOTONIC (ns) sem perda por float.

    Diferencia precisão aritmética (exata em inteiros/racionais) de confiabilidade física:
    - Rejeita brackets utilizados com incerteza > bracket_invalid_ns (padrão 2,0 ms).
    - Limita extrapolação temporal além da primeira/última amostra a max_extrapolation_ns
      (padrão 5,0 s, conservador para amostragem de relógio a 1 Hz).
    - Distingue deriva gradual contínua (até max_gradual_drift_ppm, padrão 100 ppm) de
      saltos abruptos (excesso > step_jump_invalid_ns, padrão 2,0 ms, ou regressão real_ns).
    - Não interpola entre amostras separadas por mais de max_interpolation_gap_ns
      (padrão 5,0 s): um salto dentro da lacuna ficaria escondido pela tolerância de deriva.
    - Reprova a conversão cuja incerteza final exceda max_conversion_uncertainty_ns (2,0 ms).
    Os limites são inclusivos: o valor exato do limite é aceito.
    """

    def __init__(
        self,
        samples: Iterable[ClockPairSample],
        *,
        bracket_warn_ns: int = 500_000,
        bracket_invalid_ns: int = 2_000_000,
        offset_warn_ns: int = 1_000_000,
        offset_invalid_ns: int = 2_000_000,
        max_gradual_drift_ppm: int = 100,
        max_extrapolation_ns: int = 5_000_000_000,
        unmodeled_slew_ppm: int = 10,
        max_interpolation_gap_ns: int = 5_000_000_000,
        max_conversion_uncertainty_ns: int = 2_000_000,
    ) -> None:
        validate_clock_limits(
            max_interpolation_gap_ns=max_interpolation_gap_ns,
            max_extrapolation_ns=max_extrapolation_ns,
            max_conversion_uncertainty_ns=max_conversion_uncertainty_ns,
        )
        validate_max_gradual_drift_ppm(max_gradual_drift_ppm)
        validate_unmodeled_slew_ppm(unmodeled_slew_ppm)
        self._samples = sorted(samples, key=lambda s: s.mono_mid_ns)
        self._bracket_warn_ns = bracket_warn_ns
        self._bracket_invalid_ns = bracket_invalid_ns
        self._offset_warn_ns = offset_warn_ns
        self._step_jump_invalid_ns = offset_invalid_ns
        self._max_gradual_drift_ppm = max_gradual_drift_ppm
        self._max_extrapolation_ns = max_extrapolation_ns
        self._unmodeled_slew_ppm = unmodeled_slew_ppm
        self._max_interpolation_gap_ns = max_interpolation_gap_ns
        self._max_conversion_uncertainty_ns = max_conversion_uncertainty_ns
        self._summary = self._compute_summary()

    @classmethod
    def from_config(
        cls, samples: Iterable[ClockPairSample], config: ClockSamplingConfig
    ) -> "ClockMapper":
        return cls(
            samples,
            bracket_warn_ns=config.bracket_warn_ns,
            bracket_invalid_ns=config.bracket_invalid_ns,
            offset_warn_ns=config.offset_warn_ns,
            offset_invalid_ns=config.offset_invalid_ns,
            max_gradual_drift_ppm=config.max_gradual_drift_ppm,
            max_extrapolation_ns=config.max_extrapolation_ns,
            max_interpolation_gap_ns=config.max_interpolation_gap_ns,
            max_conversion_uncertainty_ns=config.max_conversion_uncertainty_ns,
        )

    def _pair_excess_jump_ns(self, a: ClockPairSample, b: ClockPairSample) -> int:
        """Excesso de variação de offset acima da deriva gradual permitida e brackets."""
        dt_mono_ns = max(0, b.mono_mid_ns - a.mono_mid_ns)
        delta_off = abs(b.offset_ns - a.offset_ns)
        allowed_drift = (dt_mono_ns * self._max_gradual_drift_ppm) // 1_000_000
        return max(0, delta_off - allowed_drift - a.uncertainty_ns - b.uncertainty_ns)

    def _compute_summary(self) -> ClockConversionSummary:
        if not self._samples:
            return ClockConversionSummary(
                sample_count=0,
                offset_min_ns=None,
                offset_max_ns=None,
                offset_span_ns=None,
                max_step_jump_ns=None,
                max_excess_jump_ns=None,
                max_bracket_uncertainty_ns=None,
                unreliable_brackets_count=0,
                bracket_warning=False,
                offset_warning=False,
                clock_jump_detected=False,
                reliable=False,
                reason="no_clock_samples",
            )

        offsets = [s.offset_ns for s in self._samples]
        uncertainties = [s.uncertainty_ns for s in self._samples]
        offset_min = min(offsets)
        offset_max = max(offsets)
        offset_span = offset_max - offset_min
        max_unc = max(uncertainties)
        unreliable_brackets = sum(1 for u in uncertainties if u > self._bracket_invalid_ns)

        step_jumps = [abs(b - a) for a, b in zip(offsets, offsets[1:])]
        max_step_jump = max(step_jumps) if step_jumps else 0
        excess_jumps = [
            self._pair_excess_jump_ns(a, b) for a, b in zip(self._samples, self._samples[1:])
        ]
        # Verifica também saltos entre amostras consecutivas com bracket confiável
        # (evita que um bracket ruidoso intermediário mascare um salto NTP real).
        clean_samples = [s for s in self._samples if s.uncertainty_ns <= self._bracket_invalid_ns]
        clean_excess_jumps = [
            self._pair_excess_jump_ns(a, b) for a, b in zip(clean_samples, clean_samples[1:])
        ]
        all_excess = excess_jumps + clean_excess_jumps
        max_excess_jump = max(all_excess) if all_excess else 0

        real_regression = any(
            b.real_ns < a.real_ns for a, b in zip(self._samples, self._samples[1:])
        )
        jump_detected = real_regression or (max_excess_jump > self._step_jump_invalid_ns)

        bracket_warn = max_unc > self._bracket_warn_ns
        offset_warn = max_excess_jump > self._offset_warn_ns or offset_span > self._offset_warn_ns
        all_brackets_bad = unreliable_brackets == len(self._samples)

        reliable = (not jump_detected) and (unreliable_brackets == 0)
        reason: str | None = None
        if real_regression:
            reason = "realtime_clock_regression"
        elif jump_detected:
            reason = "clock_offset_jump_exceeded"
        elif all_brackets_bad or unreliable_brackets > 0:
            reason = "clock_bracket_uncertainty_exceeded"

        max_gap = max(
            (b.mono_mid_ns - a.mono_mid_ns for a, b in zip(self._samples, self._samples[1:])),
            default=0,
        )

        return ClockConversionSummary(
            max_sample_gap_ns=max_gap,
            sample_gap_exceeded=max_gap > self._max_interpolation_gap_ns,
            sample_count=len(self._samples),
            offset_min_ns=offset_min,
            offset_max_ns=offset_max,
            offset_span_ns=offset_span,
            max_step_jump_ns=max_step_jump,
            max_excess_jump_ns=max_excess_jump,
            max_bracket_uncertainty_ns=max_unc,
            unreliable_brackets_count=unreliable_brackets,
            bracket_warning=bracket_warn,
            offset_warning=offset_warn,
            clock_jump_detected=jump_detected,
            reliable=reliable,
            reason=reason,
        )

    @property
    def summary(self) -> ClockConversionSummary:
        return self._summary

    def realtime_to_monotonic_ns_detailed(self, real_ns: int) -> tuple[int, int, bool, str | None]:
        """Converte real_ns para (mono_ns, uncertainty_ns, reliable, reason) em aritmética inteira."""
        mono_ns, unc, reliable, reason = self._convert(real_ns)
        if type(mono_ns) is not int:
            raise ValueError(f"Conversão de relógio não produziu inteiro: {mono_ns!r}")
        # Fail-closed: int64 é o tipo do contrato; incerteza inválida ou não
        # representável satura no máximo, nunca em valor aparentemente bom.
        unc_ok = type(unc) is int and 0 <= unc <= INT64_MAX
        if not unc_ok or not INT64_MIN <= mono_ns <= INT64_MAX:
            mono_ns = max(INT64_MIN, min(INT64_MAX, mono_ns))
            return mono_ns, unc if unc_ok else INT64_MAX, False, "clock_arithmetic_invalid"
        if reliable and unc > self._max_conversion_uncertainty_ns:
            return mono_ns, unc, False, "clock_uncertainty_exceeded"
        return mono_ns, unc, reliable, reason

    def _convert(self, real_ns: int) -> tuple[int, int, bool, str | None]:
        if not self._samples:
            raise ValueError("ClockMapper não possui amostras para conversão.")

        # Se houve regressão de CLOCK_REALTIME, toda a sessão fica não confiável
        if self._summary.reason == "realtime_clock_regression":
            offsets_sorted = sorted(s.offset_ns for s in self._samples)
            mid_off = offsets_sorted[len(offsets_sorted) // 2]
            unc = (self._summary.max_bracket_uncertainty_ns or 0) + (self._summary.offset_span_ns or 0)
            return real_ns - mid_off, unc, False, "realtime_clock_regression"

        if len(self._samples) == 1:
            s0 = self._samples[0]
            extrap_ns = abs(real_ns - s0.real_ns)
            drift_unc = (extrap_ns * self._max_gradual_drift_ppm) // 1_000_000
            unc = s0.uncertainty_ns + drift_unc
            if s0.uncertainty_ns > self._bracket_invalid_ns:
                return real_ns - s0.offset_ns, unc, False, "clock_bracket_uncertainty_exceeded"
            if extrap_ns > self._max_extrapolation_ns:
                return real_ns - s0.offset_ns, unc, False, "clock_extrapolation_exceeded"
            return real_ns - s0.offset_ns, unc, True, None

        # Antes da primeira amostra (extrapolação à esquerda)
        if real_ns < self._samples[0].real_ns:
            s0 = self._samples[0]
            extrap_ns = s0.real_ns - real_ns
            drift_unc = (extrap_ns * self._max_gradual_drift_ppm) // 1_000_000
            unc = s0.uncertainty_ns + drift_unc
            if self._summary.clock_jump_detected:
                return real_ns - s0.offset_ns, unc, False, self._summary.reason
            if s0.uncertainty_ns > self._bracket_invalid_ns:
                return real_ns - s0.offset_ns, unc, False, "clock_bracket_uncertainty_exceeded"
            if extrap_ns > self._max_extrapolation_ns:
                return real_ns - s0.offset_ns, unc, False, "clock_extrapolation_exceeded"
            return real_ns - s0.offset_ns, unc, True, None

        # Depois da última amostra (extrapolação à direita)
        if real_ns > self._samples[-1].real_ns:
            sn = self._samples[-1]
            extrap_ns = real_ns - sn.real_ns
            drift_unc = (extrap_ns * self._max_gradual_drift_ppm) // 1_000_000
            unc = sn.uncertainty_ns + drift_unc
            if self._summary.clock_jump_detected:
                return real_ns - sn.offset_ns, unc, False, self._summary.reason
            if sn.uncertainty_ns > self._bracket_invalid_ns:
                return real_ns - sn.offset_ns, unc, False, "clock_bracket_uncertainty_exceeded"
            if extrap_ns > self._max_extrapolation_ns:
                return real_ns - sn.offset_ns, unc, False, "clock_extrapolation_exceeded"
            return real_ns - sn.offset_ns, unc, True, None

        # Busca binária dentro do intervalo coberto [s_0, s_n]
        lo = 0
        hi = len(self._samples) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self._samples[mid].real_ns <= real_ns:
                lo = mid
            else:
                hi = mid

        s_lo = self._samples[lo]
        s_hi = self._samples[hi]
        interp_offset = _interp_int(
            real_ns, s_lo.real_ns, s_lo.offset_ns, s_hi.real_ns, s_hi.offset_ns
        )
        dt_local_ns = max(0, s_hi.mono_mid_ns - s_lo.mono_mid_ns)
        slew_unc = (dt_local_ns * self._unmodeled_slew_ppm) // 1_000_000
        local_excess_jump = self._pair_excess_jump_ns(s_lo, s_hi)
        used_bracket_unc = max(s_lo.uncertainty_ns, s_hi.uncertainty_ns)
        unc = used_bracket_unc + slew_unc + local_excess_jump

        if self._summary.clock_jump_detected:
            return real_ns - interp_offset, unc, False, self._summary.reason
        if used_bracket_unc > self._bracket_invalid_ns:
            return real_ns - interp_offset, unc, False, "clock_bracket_uncertainty_exceeded"
        if local_excess_jump > self._step_jump_invalid_ns:
            return real_ns - interp_offset, unc, False, "clock_offset_jump_exceeded"
        if dt_local_ns > self._max_interpolation_gap_ns:
            return real_ns - interp_offset, unc, False, "clock_interpolation_gap_exceeded"
        return real_ns - interp_offset, unc, True, None

    def realtime_to_monotonic_ns(self, real_ns: int) -> tuple[int, int, bool]:
        """Converte real_ns para (mono_ns, uncertainty_ns, reliable) em aritmética inteira."""
        mono_ns, unc, reliable, _reason = self.realtime_to_monotonic_ns_detailed(real_ns)
        return mono_ns, unc, reliable


@dataclass(frozen=True)
class RawVideoFrame:
    """Metadados brutos de um frame capturado (entrada para indexação em frames.parquet)."""

    session_id: str
    frame_id: int
    source_pts_raw: int
    source_time_base_num: int = 1
    source_time_base_den: int = 1_000_000
    source_clock: str = "CLOCK_REALTIME"  # "CLOCK_REALTIME" ou "CLOCK_MONOTONIC"
    pts_raw: int | None = None
    pts_time_base_num: int = 1
    pts_time_base_den: int = 1_000_000
    raw_checksum: str | None = None
    source_valid: bool = True


@dataclass(frozen=True)
class FrameRecord:
    """Registro indexado de frame compatível com frames.parquet (DATASET.md) + diagnósticos."""

    session_id: str
    frame_id: int
    capture_ns: int
    pts_ns: int
    valid: bool
    source_pts_raw: int
    source_time_base_num: int
    source_time_base_den: int
    source_clock: str
    source_timestamp_ns: int
    pts_raw: int | None
    pts_time_base_num: int
    pts_time_base_den: int
    conversion_uncertainty_ns: int
    clock_reliable: bool
    frame_interval_ns: int | None
    duplicate_frame: bool
    gap_detected: bool
    timestamp_regression: bool
    raw_checksum: str | None
    invalid_reason: str | None
    clock_reason: str | None = None


@dataclass(frozen=True)
class SyncConfig:
    """Parâmetros da sincronização temporal (I3-R1)."""

    alignment_mode: str = "physical_event_time"
    max_frame_gap_ns: int = 100_000_000            # 100 ms (lacuna de vídeo)
    max_control_age_ns: int | None = 250_000_000   # 250 ms sem nenhum snapshot/evento
    reorder_horizon_ns: int = 500_000_000          # 500 ms janela deslizante para eventos atrasados
    max_reorder_heap_size: int = 65_536            # Limite explícito de K (memória O(K))
    max_pending_group_size: int = 256              # Limite explícito de eventos em um SYN_REPORT
    check_action_id_continuity: bool = True        # Detecta lacunas de action_id (perda na fila)
    action_id_gap_window: int = 64                 # Tolerância para reordenação concorrente entre 2 threads
    clock_bracket_warn_ns: int = 500_000           # 0,5 ms
    clock_bracket_invalid_ns: int = 2_000_000      # 2,0 ms
    clock_offset_warn_ns: int = 1_000_000          # 1,0 ms
    clock_offset_invalid_ns: int = 2_000_000       # 2,0 ms

    def __post_init__(self) -> None:
        if self.alignment_mode not in VALID_ALIGNMENT_MODES:
            raise ValueError(
                f"alignment_mode inválido: {self.alignment_mode!r}. Use {VALID_ALIGNMENT_MODES}."
            )
        if self.max_frame_gap_ns <= 0:
            raise ValueError("max_frame_gap_ns deve ser positivo.")
        if self.max_control_age_ns is not None and self.max_control_age_ns <= 0:
            raise ValueError("max_control_age_ns deve ser positivo ou None.")
        if self.reorder_horizon_ns < 0:
            raise ValueError("reorder_horizon_ns não pode ser negativo.")
        if self.max_reorder_heap_size <= 0:
            raise ValueError("max_reorder_heap_size deve ser positivo.")
        if self.max_pending_group_size <= 0:
            raise ValueError("max_pending_group_size deve ser positivo.")
        if self.action_id_gap_window < 0:
            raise ValueError("action_id_gap_window não pode ser negativo.")


def build_frame_records(
    raw_frames: Iterable[RawVideoFrame],
    *,
    clock_mapper: ClockMapper | None = None,
    max_frame_gap_ns: int = 100_000_000,
) -> Iterator[FrameRecord]:
    """Converte frames brutos em FrameRecord em streaming O(N), sem estimação por FPS.

    Frames inválidos na origem ou com relógio não confiável NÃO avançam os ponteiros
    temporais (prev_capture_ns, prev_pts_ns, first_source_ns) para não contaminar
    frames válidos subsequentes (P2-5).
    """
    prev_capture_ns: int | None = None
    prev_pts_ns: int | None = None
    prev_checksum: str | None = None
    first_source_ns: int | None = None

    for rf in raw_frames:
        source_ts_ns = ticks_to_ns(
            rf.source_pts_raw, rf.source_time_base_num, rf.source_time_base_den
        )

        if rf.source_clock == "CLOCK_MONOTONIC":
            capture_ns = source_ts_ns
            conv_unc_ns = 0
            clock_reliable = True
            clock_reason: str | None = None
        elif rf.source_clock == "CLOCK_REALTIME":
            if clock_mapper is None:
                raise ValueError(
                    "Frame com source_clock='CLOCK_REALTIME' requer clock_mapper para conversão."
                )
            capture_ns, conv_unc_ns, clock_reliable, clock_reason = (
                clock_mapper.realtime_to_monotonic_ns_detailed(source_ts_ns)
            )
        else:
            raise ValueError(f"source_clock desconhecido: {rf.source_clock!r}")

        if rf.pts_raw is not None:
            pts_ns = ticks_to_ns(rf.pts_raw, rf.pts_time_base_num, rf.pts_time_base_den)
        else:
            base_src = first_source_ns if first_source_ns is not None else source_ts_ns
            pts_ns = source_ts_ns - base_src

        # Frame já inválido na origem ou por relógio não confiável não contamina ponteiros
        if not rf.source_valid or not clock_reliable:
            invalid_reason = "source_frame_invalid" if not rf.source_valid else "clock_unreliable"
            yield FrameRecord(
                session_id=rf.session_id,
                frame_id=rf.frame_id,
                capture_ns=capture_ns,
                pts_ns=pts_ns,
                valid=False,
                source_pts_raw=rf.source_pts_raw,
                source_time_base_num=rf.source_time_base_num,
                source_time_base_den=rf.source_time_base_den,
                source_clock=rf.source_clock,
                source_timestamp_ns=source_ts_ns,
                pts_raw=rf.pts_raw,
                pts_time_base_num=rf.pts_time_base_num,
                pts_time_base_den=rf.pts_time_base_den,
                conversion_uncertainty_ns=conv_unc_ns,
                clock_reliable=clock_reliable,
                frame_interval_ns=None,
                duplicate_frame=False,
                gap_detected=False,
                timestamp_regression=False,
                raw_checksum=rf.raw_checksum,
                invalid_reason=invalid_reason,
                clock_reason=clock_reason,
            )
            continue

        if first_source_ns is None:
            first_source_ns = source_ts_ns
            if rf.pts_raw is None:
                pts_ns = 0

        frame_interval_ns = None if prev_capture_ns is None else (capture_ns - prev_capture_ns)
        capture_regression = prev_capture_ns is not None and capture_ns < prev_capture_ns
        pts_regression = prev_pts_ns is not None and pts_ns < prev_pts_ns
        ts_regression = capture_regression or pts_regression

        gap_detected = (
            frame_interval_ns is not None and frame_interval_ns > max_frame_gap_ns
        )
        # Prioriza checksum pré-H.264 conforme ressalva aprovada de I1
        duplicate_frame = (
            rf.raw_checksum is not None
            and prev_checksum is not None
            and rf.raw_checksum == prev_checksum
        )

        invalid_reason = "frame_timestamp_regression" if ts_regression else None
        valid = invalid_reason is None

        yield FrameRecord(
            session_id=rf.session_id,
            frame_id=rf.frame_id,
            capture_ns=capture_ns,
            pts_ns=pts_ns,
            valid=valid,
            source_pts_raw=rf.source_pts_raw,
            source_time_base_num=rf.source_time_base_num,
            source_time_base_den=rf.source_time_base_den,
            source_clock=rf.source_clock,
            source_timestamp_ns=source_ts_ns,
            pts_raw=rf.pts_raw,
            pts_time_base_num=rf.pts_time_base_num,
            pts_time_base_den=rf.pts_time_base_den,
            conversion_uncertainty_ns=conv_unc_ns,
            clock_reliable=clock_reliable,
            frame_interval_ns=frame_interval_ns,
            duplicate_frame=duplicate_frame,
            gap_detected=gap_detected,
            timestamp_regression=ts_regression,
            raw_checksum=rf.raw_checksum,
            invalid_reason=invalid_reason,
        )

        # Só avança referências monotônicas em frames válidos sem regressão
        if not capture_regression:
            prev_capture_ns = capture_ns
        if not pts_regression:
            prev_pts_ns = pts_ns
        prev_checksum = rf.raw_checksum


@dataclass(frozen=True)
class ConsolidatedControlState:
    """Estado atômico elegível para associação temporal (pós-SYN_REPORT, snapshot ou invalidação)."""

    session_id: str
    action_id: int
    effective_ns: int            # Instante de referência na semântica escolhida
    physical_ns: int             # Instante físico de referência (kernel_ts ou snapshot_ts)
    available_ns: int            # Instante em que ficou disponível ao recorder (received_ns / snapshot_ts)
    record_type: str             # "event" ou "snapshot"
    record_subtype: str          # "initial_snapshot", "periodic_snapshot", "resync_snapshot", "syn_report_group", "other_event_group", "syn_dropped", "queue_overflow", "disconnect", "action_id_gap"
    state_valid: bool
    is_invalidation: bool
    invalidation_reason: str | None
    has_flight_axis_update: bool  # True apenas quando os 4 eixos de voo foram atualizados (P1-2)
    throttle_raw: int | None
    yaw_raw: int | None
    pitch_raw: int | None
    roll_raw: int | None
    throttle: float | None
    yaw: float | None
    pitch: float | None
    roll: float | None
    throttle_updated_ns: int | None
    yaw_updated_ns: int | None
    pitch_updated_ns: int | None
    roll_updated_ns: int | None
    last_physical_event_ns: int | None  # Última atualização dos 4 eixos de voo (P1-2)
    syn_group_id: int
    retroactive_invalidation: bool = False


@dataclass(frozen=True)
class SynchronizedSample:
    """Linha do dataset.parquet (contrato DATASET.md + colunas diagnósticas aprovadas)."""

    # Colunas oficiais de DATASET.md
    session_id: str
    frame_id: int
    capture_ns: int
    action_id: int | None
    action_ns: int | None
    delta_ns: int | None         # action_ns - capture_ns (sempre <= 0 quando válido)
    throttle: float | None
    yaw: float | None
    pitch: float | None
    roll: float | None
    valid: bool

    # Colunas diagnósticas adicionais (sem alterar semântica das colunas oficiais)
    pts_ns: int
    elapsed_ms: float | None
    throttle_raw: int | None
    yaw_raw: int | None
    pitch_raw: int | None
    roll_raw: int | None
    control_age_ms: float | None
    last_physical_event_ns: int | None
    last_physical_event_age_ms: float | None
    action_record_type: str | None
    action_record_subtype: str | None
    action_available_ns: int | None
    event_received_after_frame: bool
    frame_interval_ms: float | None
    duplicate_frame: bool
    gap_detected: bool
    clock_reliable: bool
    conversion_uncertainty_ns: int
    invalid_reason: str | None
    invalidation_action_id: int | None

    def __post_init__(self) -> None:
        # DATASET.md v1.1: linha inválida nunca carrega alvo supervisionado.
        if not self.valid and any(
            v is not None for v in (self.throttle, self.yaw, self.pitch, self.roll)
        ):
            raise ValueError("Amostra com valid=False deve ter throttle/yaw/pitch/roll nulos.")


@dataclass
class SyncMetrics:
    """Métricas agregadas e estado de integridade da sessão sincronizada."""

    total_frames: int = 0
    valid_samples: int = 0
    invalid_samples: int = 0
    future_action_violations: int = 0
    future_state_rejections: int = 0
    frame_timestamp_regressions: int = 0
    action_timestamp_regressions: int = 0
    stale_snapshots_superseded: int = 0
    late_events_associated: int = 0
    duplicate_frames_count: int = 0
    frame_gaps_count: int = 0
    overflow_markers_seen: int = 0
    action_id_gaps_detected: int = 0
    max_reorder_heap_observed: int = 0
    session_valid: bool = True
    unrecoverable_integrity_loss: bool = False
    session_rejection_reasons: list[str] | None = None
    integrity_loss_events: list[dict] | None = None
    invalid_reasons: dict[str, int] | None = None
    delta_ns: NsHistogram = field(default_factory=NsHistogram)
    control_age_ns: NsHistogram = field(default_factory=NsHistogram)
    physical_event_age_ns: NsHistogram = field(default_factory=NsHistogram)
    max_integrity_events: int = DEFAULT_MAX_INITIAL_EVENTS

    def __setattr__(self, name: str, value: object) -> None:
        # A rejeição global é definitiva: nenhum caminho pode revertê-la.
        if self.__dict__.get("unrecoverable_integrity_loss") and (
            (name == "session_valid" and value)
            or (name == "unrecoverable_integrity_loss" and not value)
        ):
            raise AttributeError("Rejeição de sessão é definitiva e não pode ser revertida.")
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        if self.session_rejection_reasons is None:
            self.session_rejection_reasons = []
        self._ledger = IntegrityLedger(self.max_integrity_events)
        # Somente as primeiras max_integrity_events evidências; totais ficam no ledger.
        self.integrity_loss_events = self._ledger.initial_events
        if self.invalid_reasons is None:
            self.invalid_reasons = {}

    def reject_session(self, reason: str, detail: dict | None = None) -> None:
        """Marca a sessão como rejeitada por perda irrecuperável de integridade (P1-3)."""
        self.session_valid = False
        self.unrecoverable_integrity_loss = True
        assert self.session_rejection_reasons is not None
        if reason not in self.session_rejection_reasons:
            self.session_rejection_reasons.append(reason)
        self._ledger.record(reason, detail)

    @property
    def integrity_loss_total(self) -> int:
        return self._ledger.total

    @property
    def integrity_loss_counts(self) -> dict[str, int]:
        return self._ledger.counts_by_type()

    @property
    def integrity_events_truncated(self) -> bool:
        return self._ledger.truncated

    def summary_dict(self, *, clock_summary: ClockConversionSummary | None = None) -> dict:
        valid_ratio = (self.valid_samples / self.total_frames) if self.total_frames else 0.0
        return {
            "session_valid": self.session_valid,
            "unrecoverable_integrity_loss": self.unrecoverable_integrity_loss,
            "session_rejection_reasons": list(self.session_rejection_reasons or []),
            "integrity_loss_events_count": self.integrity_loss_total,
            "integrity_loss_counts_by_type": self.integrity_loss_counts,
            "integrity_loss_events": [dict(e) for e in self.integrity_loss_events or []],
            "integrity_loss_events_truncated": self.integrity_events_truncated,
            "total_frames": self.total_frames,
            "valid_samples": self.valid_samples,
            "invalid_samples": self.invalid_samples,
            "valid_ratio": round(valid_ratio, 6),
            "future_action_violations": self.future_action_violations,
            "future_state_rejections": self.future_state_rejections,
            "frame_timestamp_regressions": self.frame_timestamp_regressions,
            "action_timestamp_regressions": self.action_timestamp_regressions,
            "stale_snapshots_superseded": self.stale_snapshots_superseded,
            "late_events_associated": self.late_events_associated,
            "duplicate_frames_count": self.duplicate_frames_count,
            "frame_gaps_count": self.frame_gaps_count,
            "overflow_markers_seen": self.overflow_markers_seen,
            "action_id_gaps_detected": self.action_id_gaps_detected,
            "max_reorder_heap_observed": self.max_reorder_heap_observed,
            "invalid_reasons": dict(self.invalid_reasons or {}),
            "control_age_ms": self.control_age_ns.summary_ms(),
            "physical_event_age_ms": self.physical_event_age_ns.summary_ms(),
            "clock_conversion": (
                {
                    "sample_count": clock_summary.sample_count,
                    "offset_span_ns": clock_summary.offset_span_ns,
                    "max_step_jump_ns": clock_summary.max_step_jump_ns,
                    "max_excess_jump_ns": clock_summary.max_excess_jump_ns,
                    "max_bracket_uncertainty_ns": clock_summary.max_bracket_uncertainty_ns,
                    "unreliable_brackets_count": clock_summary.unreliable_brackets_count,
                    "bracket_warning": clock_summary.bracket_warning,
                    "offset_warning": clock_summary.offset_warning,
                    "clock_jump_detected": clock_summary.clock_jump_detected,
                    "reliable": clock_summary.reliable,
                    "reason": clock_summary.reason,
                    "max_sample_gap_ns": clock_summary.max_sample_gap_ns,
                    "sample_gap_exceeded": clock_summary.sample_gap_exceeded,
                }
                if clock_summary is not None
                else None
            ),
        }


def _max_axis_updated_ns(rec: ActionRecord) -> int:
    observed = (
        rec.throttle_updated_ns,
        rec.yaw_updated_ns,
        rec.pitch_updated_ns,
        rec.roll_updated_ns,
    )
    return max((v for v in observed if v is not None), default=0)


def _consolidate_syn_group(
    group: list[ActionRecord],
    *,
    alignment_mode: str,
    metrics: SyncMetrics | None = None,
) -> ConsolidatedControlState:
    """Consolida atomicamente todos os eventos de um mesmo SYN_REPORT em um único estado.

    - physical_ns = max(timestamp_ns, syn_report_timestamp_ns) do grupo (evita vazamento futuro).
    - available_ns = max(received_ns) do grupo.
    - Separa grupos com atualização nos 4 eixos de voo (has_flight_axis_update=True) de
      grupos exclusivamente de botões/auxiliares (P1-2), impedindo invalidação artificial
      de snapshots subsequentes.
    - Segunda barreira P0-1: rejeita estado se max(axis_updated_ns) > effective_ns.
    """
    last = group[-1]
    ev_max_ts = max(r.timestamp_ns for r in group)
    syn_rep_ts = max((r.syn_report_timestamp_ns for r in group if r.syn_report_timestamp_ns is not None), default=ev_max_ts)
    physical_ns = max(ev_max_ts, syn_rep_ts)
    available_ns = max(r.received_ns for r in group)
    effective_ns = physical_ns if alignment_mode == "physical_event_time" else available_ns

    has_axis = any(r.record_subtype == "axis_event" for r in group)
    axis_upd_ns = _max_axis_updated_ns(last)
    subtype = "syn_report_group" if has_axis else "other_event_group"

    # Segunda barreira P0-1: nenhum eixo pode ter timestamp de atualização posterior à referência
    if axis_upd_ns > physical_ns or (alignment_mode == "availability_time" and axis_upd_ns > available_ns):
        if metrics is not None:
            metrics.future_state_rejections += 1
            metrics.reject_session(
                "future_axis_timestamp_in_event",
                {
                    "action_id": last.action_id,
                    "axis_updated_ns": axis_upd_ns,
                    "effective_ns": effective_ns,
                },
            )
        return ConsolidatedControlState(
            session_id=last.session_id,
            action_id=last.action_id,
            effective_ns=effective_ns,
            physical_ns=physical_ns,
            available_ns=available_ns,
            record_type="event",
            record_subtype=subtype,
            state_valid=False,
            is_invalidation=True,
            invalidation_reason="future_axis_timestamp_in_event",
            has_flight_axis_update=False,
            throttle_raw=None,
            yaw_raw=None,
            pitch_raw=None,
            roll_raw=None,
            throttle=None,
            yaw=None,
            pitch=None,
            roll=None,
            throttle_updated_ns=None,
            yaw_updated_ns=None,
            pitch_updated_ns=None,
            roll_updated_ns=None,
            last_physical_event_ns=None,
            syn_group_id=last.syn_group_id,
        )

    all_valid = all(r.state_valid for r in group)
    return ConsolidatedControlState(
        session_id=last.session_id,
        action_id=last.action_id,
        effective_ns=effective_ns,
        physical_ns=physical_ns,
        available_ns=available_ns,
        record_type="event",
        record_subtype=subtype,
        state_valid=all_valid,
        is_invalidation=not all_valid,
        invalidation_reason=None if all_valid else (last.invalid_reason or "invalid_event_group"),
        has_flight_axis_update=has_axis and all_valid,
        throttle_raw=last.throttle_raw if all_valid else None,
        yaw_raw=last.yaw_raw if all_valid else None,
        pitch_raw=last.pitch_raw if all_valid else None,
        roll_raw=last.roll_raw if all_valid else None,
        throttle=last.throttle if all_valid else None,
        yaw=last.yaw if all_valid else None,
        pitch=last.pitch if all_valid else None,
        roll=last.roll if all_valid else None,
        throttle_updated_ns=last.throttle_updated_ns if all_valid else None,
        yaw_updated_ns=last.yaw_updated_ns if all_valid else None,
        pitch_updated_ns=last.pitch_updated_ns if all_valid else None,
        roll_updated_ns=last.roll_updated_ns if all_valid else None,
        # P1-2: apenas atualização real dos 4 eixos de voo (nunca timestamp de botão!)
        last_physical_event_ns=axis_upd_ns if all_valid else None,
        syn_group_id=last.syn_group_id,
    )


def _record_to_state(
    rec: ActionRecord,
    *,
    alignment_mode: str,
    metrics: SyncMetrics | None = None,
) -> ConsolidatedControlState:
    """Converte snapshot ou marcador de invalidação em ConsolidatedControlState."""
    if rec.record_subtype == "syn_dropped":
        phys_ns = rec.kernel_timestamp_ns if rec.kernel_timestamp_ns is not None else rec.timestamp_ns
        eff_ns = phys_ns if alignment_mode == "physical_event_time" else rec.received_ns
        # I4-A: SYN_DROPPED reprova a sessão inteira; a ressincronização é só operacional.
        if metrics is not None:
            metrics.reject_session(
                "syn_dropped_detected",
                {"action_id": rec.action_id, "timestamp_ns": phys_ns},
            )
        return ConsolidatedControlState(
            session_id=rec.session_id,
            action_id=rec.action_id,
            effective_ns=eff_ns,
            physical_ns=phys_ns,
            available_ns=rec.received_ns,
            record_type=rec.record_type,
            record_subtype="syn_dropped",
            state_valid=False,
            is_invalidation=True,
            invalidation_reason="syn_dropped_invalidation",
            has_flight_axis_update=False,
            throttle_raw=None,
            yaw_raw=None,
            pitch_raw=None,
            roll_raw=None,
            throttle=None,
            yaw=None,
            pitch=None,
            roll=None,
            throttle_updated_ns=None,
            yaw_updated_ns=None,
            pitch_updated_ns=None,
            roll_updated_ns=None,
            last_physical_event_ns=None,
            syn_group_id=rec.syn_group_id,
        )

    if rec.record_subtype == "queue_overflow":
        if metrics is not None:
            metrics.overflow_markers_seen += 1
            metrics.reject_session(
                "queue_overflow_detected",
                {
                    "action_id": rec.action_id,
                    "timestamp_ns": rec.timestamp_ns,
                    "dropped_count": rec.event_value,
                },
            )
        eff_ns = rec.timestamp_ns if alignment_mode == "physical_event_time" else rec.received_ns
        return ConsolidatedControlState(
            session_id=rec.session_id,
            action_id=rec.action_id,
            effective_ns=eff_ns,
            physical_ns=rec.timestamp_ns,
            available_ns=rec.received_ns,
            record_type=rec.record_type,
            record_subtype="queue_overflow",
            state_valid=False,
            is_invalidation=True,
            invalidation_reason="queue_overflow",
            has_flight_axis_update=False,
            throttle_raw=None,
            yaw_raw=None,
            pitch_raw=None,
            roll_raw=None,
            throttle=None,
            yaw=None,
            pitch=None,
            roll=None,
            throttle_updated_ns=None,
            yaw_updated_ns=None,
            pitch_updated_ns=None,
            roll_updated_ns=None,
            last_physical_event_ns=None,
            syn_group_id=rec.syn_group_id,
        )

    if rec.record_subtype == "disconnect":
        eff_ns = rec.timestamp_ns if alignment_mode == "physical_event_time" else rec.received_ns
        return ConsolidatedControlState(
            session_id=rec.session_id,
            action_id=rec.action_id,
            effective_ns=eff_ns,
            physical_ns=rec.timestamp_ns,
            available_ns=rec.received_ns,
            record_type=rec.record_type,
            record_subtype="disconnect",
            state_valid=False,
            is_invalidation=True,
            invalidation_reason="controller_disconnected",
            has_flight_axis_update=False,
            throttle_raw=None,
            yaw_raw=None,
            pitch_raw=None,
            roll_raw=None,
            throttle=None,
            yaw=None,
            pitch=None,
            roll=None,
            throttle_updated_ns=None,
            yaw_updated_ns=None,
            pitch_updated_ns=None,
            roll_updated_ns=None,
            last_physical_event_ns=None,
            syn_group_id=rec.syn_group_id,
        )

    # Snapshots (initial_snapshot, periodic_snapshot, resync_snapshot)
    snap_ns = rec.snapshot_timestamp_ns if rec.snapshot_timestamp_ns is not None else rec.timestamp_ns
    eff_ns = snap_ns if alignment_mode == "physical_event_time" else rec.received_ns
    axis_upd_ns = _max_axis_updated_ns(rec)
    is_valid = bool(rec.state_valid)

    # Segunda barreira P0-1: snapshot jamais pode carregar atualização de eixo futura!
    if is_valid and (axis_upd_ns > snap_ns or (alignment_mode == "availability_time" and axis_upd_ns > rec.received_ns)):
        if metrics is not None:
            metrics.future_state_rejections += 1
            metrics.reject_session(
                "future_axis_timestamp_in_snapshot",
                {
                    "action_id": rec.action_id,
                    "snapshot_ns": snap_ns,
                    "axis_updated_ns": axis_upd_ns,
                },
            )
        return ConsolidatedControlState(
            session_id=rec.session_id,
            action_id=rec.action_id,
            effective_ns=eff_ns,
            physical_ns=snap_ns,
            available_ns=rec.received_ns,
            record_type="snapshot",
            record_subtype=rec.record_subtype,
            state_valid=False,
            is_invalidation=True,
            invalidation_reason="future_axis_timestamp_in_snapshot",
            has_flight_axis_update=False,
            throttle_raw=None,
            yaw_raw=None,
            pitch_raw=None,
            roll_raw=None,
            throttle=None,
            yaw=None,
            pitch=None,
            roll=None,
            throttle_updated_ns=None,
            yaw_updated_ns=None,
            pitch_updated_ns=None,
            roll_updated_ns=None,
            last_physical_event_ns=None,
            syn_group_id=rec.syn_group_id,
        )

    is_reset_snapshot = rec.record_subtype in ("initial_snapshot", "resync_snapshot")
    last_phys = snap_ns if is_reset_snapshot else axis_upd_ns
    return ConsolidatedControlState(
        session_id=rec.session_id,
        action_id=rec.action_id,
        effective_ns=eff_ns,
        physical_ns=snap_ns,
        available_ns=rec.received_ns,
        record_type="snapshot",
        record_subtype=rec.record_subtype,
        state_valid=is_valid,
        is_invalidation=not is_valid,
        invalidation_reason=None if is_valid else (rec.invalid_reason or "invalid_snapshot_state"),
        has_flight_axis_update=is_reset_snapshot and is_valid,
        throttle_raw=rec.throttle_raw if is_valid else None,
        yaw_raw=rec.yaw_raw if is_valid else None,
        pitch_raw=rec.pitch_raw if is_valid else None,
        roll_raw=rec.roll_raw if is_valid else None,
        throttle=rec.throttle if is_valid else None,
        yaw=rec.yaw if is_valid else None,
        pitch=rec.pitch if is_valid else None,
        roll=rec.roll if is_valid else None,
        throttle_updated_ns=rec.throttle_updated_ns if is_valid else None,
        yaw_updated_ns=rec.yaw_updated_ns if is_valid else None,
        pitch_updated_ns=rec.pitch_updated_ns if is_valid else None,
        roll_updated_ns=rec.roll_updated_ns if is_valid else None,
        last_physical_event_ns=last_phys if is_valid else None,
        syn_group_id=rec.syn_group_id,
    )


def iter_consolidated_control_states(
    actions: Iterable[ActionRecord],
    *,
    alignment_mode: str = "physical_event_time",
    disconnect_ns: int | None = None,
    session_id: str | None = None,
    reorder_horizon_ns: int = 500_000_000,
    max_reorder_heap_size: int = 65_536,
    max_pending_group_size: int = 256,
    check_action_id_continuity: bool = True,
    action_id_gap_window: int = 64,
    metrics: SyncMetrics | None = None,
) -> Iterator[ConsolidatedControlState]:
    """Consolida grupos SYN_REPORT e ordena em janela deslizante O(M log K), memória O(K).

    K representa o número de registros simultaneamente armazenados no heap de reordenação,
    limitado explicitamente por max_reorder_heap_size.
    """
    pending_group: list[ActionRecord] = []
    pending_group_id: int | None = None
    last_event_kernel_ts: int | None = None
    max_action_id = -1
    inferred_session_id = session_id or ""

    # Detector de lacunas de action_id (P2-1): tolera reordenação entre 2 threads dentro de gap_window
    expected_next_aid = 0
    seen_ahead_aids: set[int] = set()
    any_action_seen = False

    def track_action_id(rec: ActionRecord) -> ConsolidatedControlState | None:
        nonlocal expected_next_aid, any_action_seen
        if not check_action_id_continuity:
            return None
        any_action_seen = True
        aid = rec.action_id
        if aid == expected_next_aid:
            expected_next_aid += 1
            while expected_next_aid in seen_ahead_aids:
                seen_ahead_aids.remove(expected_next_aid)
                expected_next_aid += 1
            return None
        if aid > expected_next_aid:
            seen_ahead_aids.add(aid)
            if (aid - expected_next_aid) > action_id_gap_window:
                missing_from = expected_next_aid
                # Avança expected_next_aid até o menor id presente para evitar alertas duplicados por evento
                min_present = min(seen_ahead_aids)
                missing_count = min_present - missing_from
                expected_next_aid = min_present
                while expected_next_aid in seen_ahead_aids:
                    seen_ahead_aids.remove(expected_next_aid)
                    expected_next_aid += 1
                if metrics is not None:
                    metrics.action_id_gaps_detected += 1
                    metrics.reject_session(
                        "action_id_gap_detected",
                        {
                            "missing_from_action_id": missing_from,
                            "missing_count": missing_count,
                            "observed_action_id": aid,
                        },
                    )
                eff_ns = rec.timestamp_ns if alignment_mode == "physical_event_time" else rec.received_ns
                return ConsolidatedControlState(
                    session_id=rec.session_id,
                    action_id=missing_from,
                    effective_ns=eff_ns,
                    physical_ns=rec.timestamp_ns,
                    available_ns=rec.received_ns,
                    record_type="event",
                    record_subtype="action_id_gap",
                    state_valid=False,
                    is_invalidation=True,
                    invalidation_reason="action_id_gap_detected",
                    has_flight_axis_update=False,
                    throttle_raw=None,
                    yaw_raw=None,
                    pitch_raw=None,
                    roll_raw=None,
                    throttle=None,
                    yaw=None,
                    pitch=None,
                    roll=None,
                    throttle_updated_ns=None,
                    yaw_updated_ns=None,
                    pitch_updated_ns=None,
                    roll_updated_ns=None,
                    last_physical_event_ns=None,
                    syn_group_id=rec.syn_group_id,
                )
        return None

    def flush_pending_group() -> Iterator[ConsolidatedControlState]:
        nonlocal pending_group, pending_group_id
        if pending_group:
            yield _consolidate_syn_group(
                pending_group, alignment_mode=alignment_mode, metrics=metrics
            )
            pending_group = []
            pending_group_id = None

    def emit_raw_states() -> Iterator[ConsolidatedControlState]:
        nonlocal pending_group, pending_group_id, last_event_kernel_ts
        nonlocal max_action_id, inferred_session_id, expected_next_aid

        last_ts_seen = 0
        for rec in actions:
            if not inferred_session_id:
                inferred_session_id = rec.session_id
            if rec.action_id > max_action_id:
                max_action_id = rec.action_id
            last_ts_seen = rec.timestamp_ns

            gap_state = track_action_id(rec)
            if gap_state is not None:
                yield from flush_pending_group()
                yield gap_state

            # Delimitador explícito de fechamento externo (record_subtype == "syn_report")
            if rec.record_type == "event" and rec.record_subtype == "syn_report":
                yield from flush_pending_group()
                continue

            is_native_group_event = (
                rec.record_type == "event"
                and rec.record_subtype in ("axis_event", "other_event")
            )
            if is_native_group_event:
                if (
                    last_event_kernel_ts is not None
                    and rec.timestamp_ns < last_event_kernel_ts
                    and metrics is not None
                ):
                    metrics.action_timestamp_regressions += 1
                last_event_kernel_ts = rec.timestamp_ns

                if pending_group and rec.syn_group_id == pending_group_id:
                    pending_group.append(rec)
                else:
                    yield from flush_pending_group()
                    pending_group = [rec]
                    pending_group_id = rec.syn_group_id

                # Limite explícito de pending_group (P3)
                if len(pending_group) > max_pending_group_size:
                    if metrics is not None:
                        metrics.reject_session(
                            "pending_group_capacity_exceeded",
                            {
                                "syn_group_id": pending_group_id,
                                "size": len(pending_group),
                                "limit": max_pending_group_size,
                            },
                        )
                    yield from flush_pending_group()
                    continue

                # P1-1: fechamento imediato ao receber o delimitador explícito syn_group_end=True
                if rec.syn_group_end is True:
                    yield from flush_pending_group()
                continue

            # Um periodic_snapshot intercalado entre eventos do mesmo SYN_REPORT não quebra
            # o agrupamento quando o produtor ainda sinaliza syn_group_end=False.
            # Para registros legados sem syn_group_end (None), fecha se o snapshot avançou
            # além de um limite curto (50 ms) evitando retenção além do horizonte!
            if rec.record_type == "snapshot" and rec.record_subtype == "periodic_snapshot":
                if (
                    pending_group
                    and pending_group[-1].syn_group_end is None
                    and (rec.timestamp_ns - pending_group[-1].timestamp_ns) > 50_000_000
                ):
                    yield from flush_pending_group()
                yield _record_to_state(rec, alignment_mode=alignment_mode, metrics=metrics)
                continue

            # Fecha grupo pendente antes de initial/resync snapshot, syn_dropped, overflow ou disconnect
            yield from flush_pending_group()
            yield _record_to_state(rec, alignment_mode=alignment_mode, metrics=metrics)

        yield from flush_pending_group()

        # Verifica lacunas residuais de action_id no fim do fluxo (P2-1)
        if check_action_id_continuity and any_action_seen and seen_ahead_aids:
            missing_from = expected_next_aid
            min_present = min(seen_ahead_aids)
            missing_count = min_present - missing_from
            if metrics is not None:
                metrics.action_id_gaps_detected += 1
                metrics.reject_session(
                    "action_id_gap_detected",
                    {
                        "missing_from_action_id": missing_from,
                        "missing_count": missing_count,
                        "detected_at_eof": True,
                    },
                )
            yield ConsolidatedControlState(
                session_id=inferred_session_id,
                action_id=missing_from,
                effective_ns=last_ts_seen,
                physical_ns=last_ts_seen,
                available_ns=last_ts_seen,
                record_type="event",
                record_subtype="action_id_gap",
                state_valid=False,
                is_invalidation=True,
                invalidation_reason="action_id_gap_detected",
                has_flight_axis_update=False,
                throttle_raw=None,
                yaw_raw=None,
                pitch_raw=None,
                roll_raw=None,
                throttle=None,
                yaw=None,
                pitch=None,
                roll=None,
                throttle_updated_ns=None,
                yaw_updated_ns=None,
                pitch_updated_ns=None,
                roll_updated_ns=None,
                last_physical_event_ns=None,
                syn_group_id=0,
            )

        if disconnect_ns is not None:
            yield ConsolidatedControlState(
                session_id=inferred_session_id,
                action_id=max_action_id + 1,
                effective_ns=disconnect_ns,
                physical_ns=disconnect_ns,
                available_ns=disconnect_ns,
                record_type="event",
                record_subtype="disconnect",
                state_valid=False,
                is_invalidation=True,
                invalidation_reason="controller_disconnected",
                has_flight_axis_update=False,
                throttle_raw=None,
                yaw_raw=None,
                pitch_raw=None,
                roll_raw=None,
                throttle=None,
                yaw=None,
                pitch=None,
                roll=None,
                throttle_updated_ns=None,
                yaw_updated_ns=None,
                pitch_updated_ns=None,
                roll_updated_ns=None,
                last_physical_event_ns=None,
                syn_group_id=0,
            )

    # Min-heap deslizante por (effective_ns, action_id): O(M log K) tempo, O(K) memória
    heap: list[tuple[int, int, ConsolidatedControlState]] = []
    max_seen_ns: int | None = None
    last_yielded_ns: int | None = None

    for st in emit_raw_states():
        # P1-3: nunca descartar silenciosamente invalidações ou eventos além do horizonte!
        if last_yielded_ns is not None and st.effective_ns < last_yielded_ns:
            if st.is_invalidation or not st.state_valid:
                if metrics is not None:
                    metrics.reject_session(
                        "late_invalidation_beyond_horizon",
                        {
                            "action_id": st.action_id,
                            "record_subtype": st.record_subtype,
                            "original_effective_ns": st.effective_ns,
                            "last_yielded_ns": last_yielded_ns,
                            "reason": st.invalidation_reason,
                        },
                    )
                # Emite a invalidação imediatamente no ponto atual (sem descartar!)
                clamped = ConsolidatedControlState(
                    session_id=st.session_id,
                    action_id=st.action_id,
                    effective_ns=last_yielded_ns,
                    physical_ns=st.physical_ns,
                    available_ns=st.available_ns,
                    record_type=st.record_type,
                    record_subtype=st.record_subtype,
                    state_valid=False,
                    is_invalidation=True,
                    invalidation_reason=st.invalidation_reason or "late_invalidation_beyond_horizon",
                    has_flight_axis_update=False,
                    throttle_raw=None,
                    yaw_raw=None,
                    pitch_raw=None,
                    roll_raw=None,
                    throttle=None,
                    yaw=None,
                    pitch=None,
                    roll=None,
                    throttle_updated_ns=None,
                    yaw_updated_ns=None,
                    pitch_updated_ns=None,
                    roll_updated_ns=None,
                    last_physical_event_ns=None,
                    syn_group_id=st.syn_group_id,
                    retroactive_invalidation=True,
                )
                yield clamped
                continue

            # Evento regular atrasado além do horizonte: rejeita sessão explicitamente
            if metrics is not None:
                metrics.action_timestamp_regressions += 1
                metrics.reject_session(
                    "event_exceeded_reorder_horizon",
                    {
                        "action_id": st.action_id,
                        "record_subtype": st.record_subtype,
                        "effective_ns": st.effective_ns,
                        "last_yielded_ns": last_yielded_ns,
                    },
                )
            continue

        heapq.heappush(heap, (st.effective_ns, st.action_id, st))
        if metrics is not None and len(heap) > metrics.max_reorder_heap_observed:
            metrics.max_reorder_heap_observed = len(heap)

        # Limite explícito de capacidade do heap (P3)
        if len(heap) > max_reorder_heap_size:
            if metrics is not None:
                metrics.reject_session(
                    "reorder_heap_capacity_exceeded",
                    {"heap_size": len(heap), "limit": max_reorder_heap_size},
                )
            _, _, out = heapq.heappop(heap)
            last_yielded_ns = out.effective_ns
            yield out

        if max_seen_ns is None or st.effective_ns > max_seen_ns:
            max_seen_ns = st.effective_ns

        cutoff = max_seen_ns - reorder_horizon_ns
        while heap and heap[0][0] <= cutoff:
            _, _, out = heapq.heappop(heap)
            last_yielded_ns = out.effective_ns
            yield out

    while heap:
        _, _, out = heapq.heappop(heap)
        last_yielded_ns = out.effective_ns
        yield out


def synchronize_stream(
    frames: Iterable[FrameRecord],
    actions: Iterable[ActionRecord],
    *,
    config: SyncConfig | None = None,
    disconnect_ns: int | None = None,
    metrics: SyncMetrics | None = None,
    collect_distributions: bool = True,
) -> Iterator[SynchronizedSample]:
    """Associa causalmente frames e ações (backward as-of) em streaming.

    Complexidade: O(M log K) para reordenação em janela (K = registros simultâneos no heap,
    limitado por max_reorder_heap_size) + O(N + M) para merge causal de dois ponteiros.
    """
    cfg = config or SyncConfig()
    m = metrics if metrics is not None else SyncMetrics()

    states_iter = iter_consolidated_control_states(
        actions,
        alignment_mode=cfg.alignment_mode,
        disconnect_ns=disconnect_ns,
        reorder_horizon_ns=cfg.reorder_horizon_ns,
        max_reorder_heap_size=cfg.max_reorder_heap_size,
        max_pending_group_size=cfg.max_pending_group_size,
        check_action_id_continuity=cfg.check_action_id_continuity,
        action_id_gap_window=cfg.action_id_gap_window,
        metrics=m,
    )
    next_state: ConsolidatedControlState | None = next(states_iter, None)

    active_state: ConsolidatedControlState | None = None
    invalidation_reason: str | None = None
    invalidation_action_id: int | None = None
    permanently_disconnected = False
    latest_axis_state_ns: int | None = None

    first_valid_capture_ns: int | None = None
    max_frame_capture_ns: int | None = None
    expected_session_id: str | None = None

    def apply_state(st: ConsolidatedControlState) -> None:
        nonlocal active_state, invalidation_reason, invalidation_action_id
        nonlocal permanently_disconnected, latest_axis_state_ns

        if expected_session_id is not None and st.session_id and st.session_id != expected_session_id:
            raise ValueError(
                f"Violação de fronteira de sessão: frame={expected_session_id!r}, action={st.session_id!r}"
            )

        if st.record_subtype == "disconnect":
            permanently_disconnected = True
            active_state = None
            invalidation_reason = "controller_disconnected"
            invalidation_action_id = st.action_id
            return

        if permanently_disconnected:
            return

        if st.is_invalidation or not st.state_valid:
            # Snapshot periódico obsoleto de um syn_group_id anterior ao resync não re-invalida
            if (
                st.record_subtype == "periodic_snapshot"
                and active_state is not None
                and st.syn_group_id < active_state.syn_group_id
                and st.invalidation_reason != "future_axis_timestamp_in_snapshot"
            ):
                m.stale_snapshots_superseded += 1
                return
            # Se já estamos dentro de uma invalidação ativa (ex.: SYN_DROPPED), um periodic_snapshot
            # com state_valid=False apenas reflete essa mesma invalidação e preserva a causa raiz.
            if (
                invalidation_reason is not None
                and st.record_subtype == "periodic_snapshot"
                and st.invalidation_reason != "future_axis_timestamp_in_snapshot"
            ):
                return
            active_state = None
            invalidation_reason = st.invalidation_reason or "invalid_control_state"
            invalidation_action_id = st.action_id
            return

        # Somente initial_snapshot ou resync_snapshot podem encerrar uma invalidação
        if invalidation_reason is not None:
            if st.record_subtype in ("resync_snapshot", "initial_snapshot"):
                invalidation_reason = None
                invalidation_action_id = None
                active_state = st
                latest_axis_state_ns = st.last_physical_event_ns
            return

        # Em physical_event_time, um periodic_snapshot criado antes da leitura de um evento
        # atrasado dos 4 eixos de voo NÃO reverte o estado físico.
        # P1-2: compara exclusivamente com latest_axis_state_ns (nunca com timestamps de botões!).
        if (
            cfg.alignment_mode == "physical_event_time"
            and st.record_subtype == "periodic_snapshot"
            and active_state is not None
            and latest_axis_state_ns is not None
            and st.last_physical_event_ns is not None
            and st.last_physical_event_ns < latest_axis_state_ns
        ):
            m.stale_snapshots_superseded += 1
            return

        active_state = st
        if st.has_flight_axis_update and st.last_physical_event_ns is not None:
            if latest_axis_state_ns is None or st.last_physical_event_ns > latest_axis_state_ns:
                latest_axis_state_ns = st.last_physical_event_ns

    def record_invalid(reason: str) -> None:
        assert m.invalid_reasons is not None
        m.invalid_samples += 1
        m.invalid_reasons[reason] = m.invalid_reasons.get(reason, 0) + 1

    def make_invalid_sample(
        frame: FrameRecord,
        reason: str,
        *,
        elapsed_ms: float | None,
        frame_interval_ms: float | None,
        inv_action_id: int | None = None,
        action_id: int | None = None,
        action_ns: int | None = None,
        delta_ns: int | None = None,
        raw_state: ConsolidatedControlState | None = None,
        control_age_ms: float | None = None,
        last_phys_ns: int | None = None,
        last_phys_age_ms: float | None = None,
        received_after: bool = False,
    ) -> SynchronizedSample:
        # P2-3: amostras inválidas NUNCA fornecem alvos supervisionados (throttle..roll=None);
        # dados brutos podem ser preservados para auditoria quando aplicável (ex.: control_age_exceeded).
        return SynchronizedSample(
            session_id=frame.session_id,
            frame_id=frame.frame_id,
            capture_ns=frame.capture_ns,
            action_id=action_id,
            action_ns=action_ns,
            delta_ns=delta_ns,
            throttle=None,
            yaw=None,
            pitch=None,
            roll=None,
            valid=False,
            pts_ns=frame.pts_ns,
            elapsed_ms=elapsed_ms,
            throttle_raw=raw_state.throttle_raw if raw_state is not None else None,
            yaw_raw=raw_state.yaw_raw if raw_state is not None else None,
            pitch_raw=raw_state.pitch_raw if raw_state is not None else None,
            roll_raw=raw_state.roll_raw if raw_state is not None else None,
            control_age_ms=control_age_ms,
            last_physical_event_ns=last_phys_ns,
            last_physical_event_age_ms=last_phys_age_ms,
            action_record_type=raw_state.record_type if raw_state is not None else None,
            action_record_subtype=raw_state.record_subtype if raw_state is not None else None,
            action_available_ns=raw_state.available_ns if raw_state is not None else None,
            event_received_after_frame=received_after,
            frame_interval_ms=frame_interval_ms,
            duplicate_frame=frame.duplicate_frame,
            gap_detected=frame.gap_detected,
            clock_reliable=frame.clock_reliable,
            conversion_uncertainty_ns=frame.conversion_uncertainty_ns,
            invalid_reason=reason,
            invalidation_action_id=inv_action_id,
        )

    for frame in frames:
        m.total_frames += 1
        if expected_session_id is None:
            expected_session_id = frame.session_id
        elif frame.session_id != expected_session_id:
            raise ValueError(
                f"Violação de fronteira de sessão entre frames: "
                f"{expected_session_id!r} vs {frame.session_id!r}"
            )

        frame_interval_ms = (
            None if frame.frame_interval_ns is None else frame.frame_interval_ns / 1e6
        )
        if frame.duplicate_frame:
            m.duplicate_frames_count += 1
        if frame.gap_detected:
            m.frame_gaps_count += 1

        # P2-5: frames já inválidos (ex.: timestamp espúrio, relógio não confiável, source_valid=False)
        # NÃO avançam max_frame_capture_ns nem os ponteiros de states_iter!
        if not frame.valid:
            if frame.timestamp_regression:
                m.frame_timestamp_regressions += 1
            reason = frame.invalid_reason or "frame_invalid"
            record_invalid(reason)
            elapsed_ms = (
                None
                if first_valid_capture_ns is None
                else (frame.capture_ns - first_valid_capture_ns) / 1e6
            )
            yield make_invalid_sample(
                frame,
                reason,
                elapsed_ms=elapsed_ms,
                frame_interval_ms=frame_interval_ms,
                inv_action_id=invalidation_action_id,
            )
            continue

        # Detecta regressão de capture_ns no fluxo de frames válidos
        if max_frame_capture_ns is not None and frame.capture_ns < max_frame_capture_ns:
            m.frame_timestamp_regressions += 1
            reason = "frame_timestamp_regression"
            record_invalid(reason)
            elapsed_ms = (
                None
                if first_valid_capture_ns is None
                else (frame.capture_ns - first_valid_capture_ns) / 1e6
            )
            yield make_invalid_sample(
                frame,
                reason,
                elapsed_ms=elapsed_ms,
                frame_interval_ms=frame_interval_ms,
            )
            continue

        if first_valid_capture_ns is None:
            first_valid_capture_ns = frame.capture_ns
        elapsed_ms = (frame.capture_ns - first_valid_capture_ns) / 1e6
        max_frame_capture_ns = frame.capture_ns

        # Avança ponteiro causal de estados: somente effective_ns <= frame.capture_ns
        while next_state is not None and next_state.effective_ns <= frame.capture_ns:
            apply_state(next_state)
            next_state = next(states_iter, None)

        # Controle invalidado (SYN_DROPPED / overflow / desconexão) ou sem estado inicial
        if active_state is None:
            reason = invalidation_reason or "no_control_state"
            record_invalid(reason)
            yield make_invalid_sample(
                frame,
                reason,
                elapsed_ms=elapsed_ms,
                frame_interval_ms=frame_interval_ms,
                inv_action_id=invalidation_action_id,
            )
            continue

        action_ns = active_state.effective_ns
        delta_ns = action_ns - frame.capture_ns
        if delta_ns > 0:
            m.future_action_violations += 1
            raise AssertionError(
                f"Violação de causalidade detectada: action_ns={action_ns} > capture_ns={frame.capture_ns}"
            )

        control_age_ns = -delta_ns
        control_age_ms = control_age_ns / 1e6
        last_phys_ns = active_state.last_physical_event_ns
        last_phys_age_ns = (
            None if last_phys_ns is None else (frame.capture_ns - last_phys_ns)
        )
        last_phys_age_ms = None if last_phys_age_ns is None else last_phys_age_ns / 1e6
        received_after = active_state.available_ns > frame.capture_ns
        if received_after:
            m.late_events_associated += 1

        if cfg.max_control_age_ns is not None and control_age_ns > cfg.max_control_age_ns:
            reason = "control_age_exceeded"
            record_invalid(reason)
            yield make_invalid_sample(
                frame,
                reason,
                elapsed_ms=elapsed_ms,
                frame_interval_ms=frame_interval_ms,
                action_id=active_state.action_id,
                action_ns=action_ns,
                delta_ns=delta_ns,
                raw_state=active_state,
                control_age_ms=control_age_ms,
                last_phys_ns=last_phys_ns,
                last_phys_age_ms=last_phys_age_ms,
                received_after=received_after,
            )
            continue

        m.valid_samples += 1
        if collect_distributions:
            m.delta_ns.add(delta_ns)
            m.control_age_ns.add(control_age_ns)
            if last_phys_age_ns is not None:
                m.physical_event_age_ns.add(last_phys_age_ns)

        yield SynchronizedSample(
            session_id=frame.session_id,
            frame_id=frame.frame_id,
            capture_ns=frame.capture_ns,
            action_id=active_state.action_id,
            action_ns=action_ns,
            delta_ns=delta_ns,
            throttle=active_state.throttle,
            yaw=active_state.yaw,
            pitch=active_state.pitch,
            roll=active_state.roll,
            valid=True,
            pts_ns=frame.pts_ns,
            elapsed_ms=elapsed_ms,
            throttle_raw=active_state.throttle_raw,
            yaw_raw=active_state.yaw_raw,
            pitch_raw=active_state.pitch_raw,
            roll_raw=active_state.roll_raw,
            control_age_ms=control_age_ms,
            last_physical_event_ns=last_phys_ns,
            last_physical_event_age_ms=last_phys_age_ms,
            action_record_type=active_state.record_type,
            action_record_subtype=active_state.record_subtype,
            action_available_ns=active_state.available_ns,
            event_received_after_frame=received_after,
            frame_interval_ms=frame_interval_ms,
            duplicate_frame=frame.duplicate_frame,
            gap_detected=frame.gap_detected,
            clock_reliable=frame.clock_reliable,
            conversion_uncertainty_ns=frame.conversion_uncertainty_ns,
            invalid_reason=None,
            invalidation_action_id=None,
        )

    # Drena estados remanescentes após o último frame para não perder detecção de
    # lacunas de action_id ou eventos críticos tardios no fim da sessão (P1-3 / P2-1).
    while next_state is not None:
        next_state = next(states_iter, None)
