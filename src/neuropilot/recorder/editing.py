"""Edição física destrutiva de uma sessão (DATASET.md, extensão 1.5).

A sessão nova é montada e validada por inteiro numa área temporária e só então trocada com a
oficial numa única chamada atômica. Antes da troca nada na sessão oficial muda; depois dela os
dados removidos são apagados. O chamador mantém a trava exclusiva da sessão.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from contextlib import contextmanager
import ctypes
import errno
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Callable

from evdev import ecodes

from neuropilot.recorder import segments as seg
from neuropilot.recorder import session_guard as guard
from neuropilot.recorder.annotations import content_digest
from neuropilot.recorder.config import ClockSamplingConfig, EDIT_SCHEMA_VERSION, SessionPaths
from neuropilot.recorder.controller import ActionRecord
from neuropilot.recorder.stats import FrameTiming, NsHistogram
from neuropilot.recorder.storage import (
    ACTIONS_SCHEMA,
    DATASET_SCHEMA,
    FEEDBACK_SCHEMA,
    FRAMES_SCHEMA,
    ParquetBatchWriter,
    iter_clock_samples,
    iter_rows,
    write_json_atomic,
)
from neuropilot.recorder.sync import ClockMapper, FrameRecord, SyncMetrics
from neuropilot.recorder.validator import (
    HASHED,
    SEMANTIC_PENDING,
    ValidationError,
    file_digest,
    publish_verdict,
    validate_session,
)
from neuropilot.recorder.video import _probe, video_time_base

MIN_PSNR_DB = 30.0  # conferência de correspondência dos frames, não é critério científico
_AXES = ("throttle", "yaw", "pitch", "roll")
# Campos do dataset que dependem só do controle: precisam sobreviver ao corte sem mudança.
_SAME_SAMPLE = (
    "capture_ns", "action_id", "action_ns", "delta_ns", *_AXES, *(f"{a}_raw" for a in _AXES),
    "valid", "invalid_reason", "invalidation_action_id", "action_record_type",
    "action_record_subtype", "action_available_ns", "event_received_after_frame",
    "last_physical_event_ns", "control_age_ms",
)


class PublicationUncertain(OSError):
    """A troca ocorreu, mas sua persistência requer recuperação."""


class CleanupPending(OSError):
    """A remoção da área temporária precisa ser repetida."""


class EditError(RuntimeError):
    """A edição não foi publicada; a sessão oficial anterior permanece."""


# Somente reprovações comprovadamente localizadas de cadência ou lacunas de captura são
# candidatas à recuperação condicionada (allowlist fail-closed).
RECOVERABLE_QUALITY_REASONS = frozenset({
    "effective_fps_below_minimum",
    "frame_interval_p95_exceeded",
    "frame_interval_p99_exceeded",
    "frame_gap_exceeded",
    "local_fps_below_minimum",
})


def check_editable(report: dict) -> None:
    """Permite edição de sessão íntegra ou recuperação condicionada de cadência/lacunas localizadas."""
    sync = report.get("synchronization") or {}
    clock = sync.get("clock_conversion") or {}
    video = report.get("video") or {}
    ctrl_ev = (report.get("controller") or {}).get("recorder_evidence") or {}
    quality = list(report.get("quality_reasons") or [])
    unrecoverable_quality = [r for r in quality if r not in RECOVERABLE_QUALITY_REASONS]
    controller_loss = any(
        ctrl_ev.get(k) not in (0, None, False)
        for k in ("disconnected", "syn_dropped_count", "queue_overflow_count",
                  "dropped_events_count", "dropped_snapshots_count",
                  "critical_records_dropped_count", "kernel_ts_regressions")
    )
    sync_compromised = (
        sync.get("session_valid") is not True
        or sync.get("unrecoverable_integrity_loss") is not False
        or sync.get("integrity_loss_events_count", 0) != 0
        or sync.get("future_action_violations", 0) != 0
        or sync.get("future_state_rejections", 0) != 0
        or sync.get("frame_timestamp_regressions", 0) != 0
        or sync.get("action_timestamp_regressions", 0) != 0
        or sync.get("overflow_markers_seen", 0) != 0
        or sync.get("action_id_gaps_detected", 0) != 0
        or clock.get("reliable") is not True
        or bool(clock.get("sample_gap_exceeded"))
        or video.get("timestamp_regressions", 0) != 0
        or video.get("zero_intervals", 0) != 0
        or video.get("clock_unreliable_frames", 0) != 0
        or (report.get("technical_status") != "approved" and sync.get("invalid_samples", 0) != 0)
    )
    if (report["terminal_rejection"] or report["structural_reasons"] or report["execution_errors"]
            or report["session_status"] != "completed" or not report["session_writable"]
            or unrecoverable_quality or controller_loss or sync_compromised
            or report["failures"] or report["interruptions"] or report["rejections"]):
        raise EditError("Sessão sem reconstrução confiável: " +
                        ", ".join(report["technical_reasons"] or report["rejection_reasons"]
                                  or unrecoverable_quality or ["integridade_ou_sincronizacao"]))


def _compact_metrics(report: dict) -> dict:
    """Resumo completo das métricas oficiais de um relatório para histórico e conferência."""
    video = dict(report.get("video") or {})
    video.pop("capture", None)
    controller = dict(report.get("controller") or {})
    controller.pop("recorder_evidence", None)
    sync = report.get("synchronization") or {}
    fb = report.get("force_feedback") or {}
    return {
        "duration_s": report.get("duration_s"),
        "frames": dict(report.get("frames") or {}),
        "video": video,
        "controller": controller,
        "synchronization": {
            "delta_ns_ms": sync.get("delta_ns_ms"),
            "control_age_ms": sync.get("control_age_ms"),
            "valid_ratio": sync.get("valid_ratio"),
            "invalid_samples": sync.get("invalid_samples"),
        },
        "force_feedback": {
            "status": fb.get("status"),
            "events_observed": fb.get("events_observed"),
        } if fb else None,
    }


def _technical_verdict(report: dict) -> dict:
    """Preserva integralmente o parecer técnico e métricas originais antes de qualquer edição."""
    return {
        "schema_version": report.get("schema_version"),
        "provisional": report.get("provisional"),
        "session_status": report.get("session_status"),
        "stop_reason": report.get("stop_reason"),
        "technical_status": report.get("technical_status"),
        "semantic_review": report.get("semantic_review"),
        "eligible_for_training": report.get("eligible_for_training"),
        "technical_reasons": list(report.get("technical_reasons") or []),
        "structural_reasons": list(report.get("structural_reasons") or []),
        "quality_reasons": list(report.get("quality_reasons") or []),
        "rejection_reasons": list(report.get("rejection_reasons") or []),
        "execution_errors": list(report.get("execution_errors") or []),
        "terminal_rejection": report.get("terminal_rejection"),
        "failures": list(report.get("failures") or []),
        "interruptions": list(report.get("interruptions") or []),
        "rejections": list(report.get("rejections") or []),
        "metrics": {
            "duration_s": report.get("duration_s"),
            "video": report.get("video"),
            "frames": report.get("frames"),
            "controller": report.get("controller"),
            "synchronization": report.get("synchronization"),
            "force_feedback": report.get("force_feedback"),
            "storage": report.get("storage"),
            "thresholds": report.get("thresholds"),
        },
    }


def _prove_localized_recovery(
    frames: list[dict], previous: dict | None, before_report: dict, kept_ids: list[int]
) -> dict | None:
    """Para sessão tecnicamente reprovada, exige prova de localização da falha de cadência/lacuna."""
    if before_report.get("technical_status") == "approved":
        return None
    reasons = list(before_report.get("quality_reasons") or [])
    if not reasons or any(r not in RECOVERABLE_QUALITY_REASONS for r in reasons):
        raise EditError("Reprovação original não é elegível para recuperação condicionada.")
    thresholds = before_report.get("thresholds") or {}
    p95_ns = round(float(thresholds.get("max_interval_p95_ms", 20.0)) * 1_000_000)
    gap_ns = round(float(thresholds.get("max_frame_gap_ms", 100.0)) * 1_000_000)
    window_ns = round(float(thresholds.get("local_window_s", 1.0)) * 1_000_000_000)
    min_win_frames = float(thresholds.get("min_window_fps", 54.0)) * (window_ns / 1e9)
    boundaries = {s["first"] for s in previous["segments"][1:]} if previous else set()

    # Transições consecutivas que permanecem contíguas dentro dos segmentos mantidos.
    kept_pairs: set[tuple[int, int]] = set()
    kept_set = set(kept_ids)
    for a, b in zip(kept_ids, kept_ids[1:]):
        if b == a + 1 and b not in boundaries:
            kept_pairs.add((a, b))

    gap_pairs: set[tuple[int, int]] = set()
    slow_pairs: set[tuple[int, int]] = set()
    degraded_frames: set[int] = set()
    duplicate_frames: set[int] = set()
    window: deque[tuple[int, int]] = deque()
    seg_first_pts: int | None = None
    for i, frame in enumerate(frames):
        pts = frame["pts_ns"]
        if frame.get("duplicate_frame"):
            duplicate_frames.add(i)
        if i == 0 or i in boundaries:
            window.clear()
            seg_first_pts = pts
        else:
            dt = pts - frames[i - 1]["pts_ns"]
            if dt > gap_ns or frame.get("gap_detected"):
                gap_pairs.add((i - 1, i))
            if dt > p95_ns:
                slow_pairs.add((i - 1, i))
        window.append((i, pts))
        while window and window[0][1] <= pts - window_ns:
            window.popleft()
        if seg_first_pts is not None and pts - seg_first_pts >= window_ns and len(window) < min_win_frames:
            degraded_frames.add(i)

    localized_pairs = gap_pairs | slow_pairs
    removed_gaps = gap_pairs - kept_pairs
    removed_slow = slow_pairs - kept_pairs
    removed_degraded = degraded_frames - kept_set
    removed_duplicates = duplicate_frames - kept_set
    if not (localized_pairs or degraded_frames or duplicate_frames):
        raise EditError("A validação oficial impede a recuperação: localização da falha não demonstrada.")
    if "frame_gap_exceeded" in reasons and (not gap_pairs or gap_pairs & kept_pairs):
        raise EditError("A validação oficial impede a recuperação: a edição não removeu todas as lacunas de captura reprovadas.")
    if not (removed_gaps or removed_slow or removed_degraded or removed_duplicates):
        raise EditError("A validação oficial impede a recuperação: nenhum trecho afetado pela reprovação original foi removido.")
    return {
        "from_rejected": True,
        "original_quality_reasons": reasons,
        "localized_gap_transitions": len(gap_pairs),
        "removed_gap_transitions": len(removed_gaps),
        "localized_slow_transitions": len(slow_pairs),
        "removed_slow_transitions": len(removed_slow),
        "localized_degraded_windows": len(degraded_frames),
        "removed_degraded_windows": len(removed_degraded),
        "duplicate_frames_removed": len(removed_duplicates),
    }


def kept_ranges(total: int, cuts: list[tuple[int, int]], boundaries) -> list[tuple[int, int]]:
    """Complemento inclusivo dos cortes, dividido nas fronteiras que já existiam."""
    removed = bytearray(total)
    for first, last in cuts:
        if not 0 <= first <= last < total:
            raise EditError("Intervalo fora da sessão.")
        removed[first:last + 1] = b"\x01" * (last - first + 1)
    ranges: list[list[int]] = []
    for i in range(total):
        if removed[i]:
            continue
        if ranges and ranges[-1][1] == i - 1 and i not in boundaries:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    if not ranges:
        raise EditError("Nada seria mantido. Descarte a sessão inteira.")
    if len(ranges) == 1 and ranges[0] == [0, total - 1]:
        raise EditError("Nenhum frame a remover.")
    if len(ranges) > 200:
        raise EditError("Muitos segmentos numa só edição (máximo 200).")
    return [tuple(r) for r in ranges]


def _run(args: list[str]) -> str:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise EditError(f"{args[0]} falhou: {result.stderr.strip()[-600:]}")
    return result.stdout


def _pixels(path: Path) -> list[tuple[str, str]]:
    out = _run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                "-fps_mode", "passthrough", "-f", "framemd5", "-"])
    rows = (line.replace(" ", "").split(",") for line in out.splitlines() if not line.startswith("#"))
    return [(r[2], r[5]) for r in rows]


def _packets(path: Path) -> int:
    """Pacotes realmente gravados, sem que uma edit list esconda frames."""
    out = _run(["ffprobe", "-v", "error", "-ignore_editlist", "1", "-select_streams", "v:0",
                "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0",
                str(path)])
    return int(out.strip().split(",")[0])


def cut_video(source: Path, target: Path, ranges, config: dict, *, allow_copy=True) -> dict:
    """Corte exato. Stream copy só para remover o final, com prova de pixels idênticos."""
    num, den = video_time_base(source)
    pts = [int(value) for value in _probe(source, "frame=pts")]
    movflags = (["-movflags", "+frag_keyframe+empty_moov+default_base_moof"]
                if config.get("fragmented_mp4") else [])
    count = sum(b - a + 1 for a, b in ranges)
    reorder = next(_probe(source, "stream=has_b_frames")) != "0"
    nominal = round(den / (num * config["target_fps"]))
    expected, offsets, position = [], [], 0
    for a, b in ranges:
        start = expected[-1] + nominal if expected else 0
        offsets.append((position, pts[a] - start))
        expected.extend(pts[i] - pts[a] + start for i in range(a, b + 1))
        position += b - a + 1
    if allow_copy and len(ranges) == 1 and ranges[0][0] == 0 and not reorder:
        _run(["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:v:0", "-c", "copy",
              "-frames:v", str(count), "-video_track_timescale", str(den), *movflags, str(target)])
        original, copied = _pixels(source)[:count], _pixels(target)
        if original != copied:
            raise EditError("Stream copy não preservou pixels e tempos.")
        method = {"method": "stream_copy", "pixels": "identical"}
    else:
        chosen = "+".join(rf"between(n\,{a}\,{b})" for a, b in ranges)
        shift = str(offsets[0][1]) + "".join(
            rf"+gte(N\,{at})*{delta - offsets[i][1]}" for i, (at, delta) in enumerate(offsets[1:]))
        settings = {key: config[key] for key in (
            "encoder", "preset", "tune", "bframes", "gop_size", "rate_control", "cq", "pix_fmt")}
        args = ["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:v:0", "-an",
                "-vf", f"select={chosen},setpts=PTS-({shift})", "-c:v", settings["encoder"],
                "-preset", settings["preset"]]
        if settings["encoder"].endswith("nvenc"):
            args += ["-tune", settings["tune"], "-rc", settings["rate_control"],
                     "-cq", str(settings["cq"]), "-b:v", "0"]
        else:
            args += ["-crf", str(settings["cq"])]
        _run(args + ["-bf", str(settings["bframes"]), "-g", str(settings["gop_size"]),
                     "-pix_fmt", settings["pix_fmt"], "-fps_mode", "passthrough",
                     "-enc_time_base", f"{num}/{den}", "-video_track_timescale", str(den),
                     *movflags, str(target)])
        with tempfile.TemporaryDirectory(dir=target.parent.parent) as temp:
            stats = Path(temp) / "psnr.log"
            _run(["ffmpeg", "-v", "error", "-i", str(target), "-i", str(source), "-filter_complex",
                  f"[1:v]select={chosen},settb=1/1000,setpts=N[r];[0:v]settb=1/1000,setpts=N[d];"
                  f"[d][r]psnr=shortest=1:stats_file={stats}", "-f", "null", "-"])
            values = [float(v) for v in re.findall(r"psnr_avg:(\S+)", stats.read_text())]
        if len(values) != count or min(values) < MIN_PSNR_DB:
            raise EditError("Vídeo recodificado não corresponde aos frames escolhidos.")
        finite = [v for v in values if v != float("inf")]
        method = {"method": "reencode", **settings, "psnr_min_db": round(min(finite), 2) if finite else None,
                  "psnr_mean_db": round(sum(finite) / len(finite), 2) if finite else None}
    found = [int(value) for value in _probe(target, "frame=pts")]
    if found != expected[:count] or _packets(target) != count or len(found) != count:
        raise EditError("Contagem ou PTS do vídeo cortado divergem do esperado.")
    return method


def _write(path: Path, schema, rows) -> None:
    with ParquetBatchWriter(path, schema) as writer:
        for row in rows:
            writer.add(row)


def _lines(path: Path) -> list[str]:
    with path.open(encoding="utf-8", errors="surrogateescape", newline="") as handle:
        return handle.readlines()


def _save_lines(path: Path, lines) -> None:
    with path.open("w", encoding="utf-8", errors="surrogateescape", newline="") as handle:
        handle.writelines(lines)


def _f32_row(sample) -> dict:
    return {k: (ctypes.c_float(v).value if k in _AXES and v is not None else v)
            for k, v in asdict(sample).items()}


def _context(prior: list, body: list, frames: list, expected: list[dict], origin_ns: int):
    """Menor contexto anterior ao corte que reproduz exatamente as amostras originais."""
    groups: dict[int, list] = {}
    held: dict[tuple, ActionRecord] = {}
    for a in prior:
        if a.record_type == "event":
            groups.setdefault(a.syn_group_id, []).append(a)
            if a.record_subtype == "other_event":
                held[(a.event_type, a.event_code)] = a
    # Botões ainda pressionados e demais eixos fora do voo no instante do corte.
    required_ids = {row[key] for row in expected for key in ("action_id", "invalidation_action_id")}
    required_ids.update(a.action_id for a in held.values() if a.event_type == ecodes.EV_ABS or a.event_value)
    required = [a for a in prior if a.action_id in required_ids]

    def matches(context):
        result = seg.samples(frames, seg.stream(context, body), origin_ns)
        rows = (_f32_row(s) for s in result)
        return result if all(r[k] == e[k] for r, e in zip(rows, expected, strict=True)
                             for k in _SAME_SAMPLE) else None

    size = 0
    while True:
        chosen = {a.action_id: a for a in required}
        for a in prior[len(prior) - size:]:
            for member in groups.get(a.syn_group_id, [a]) if a.record_type == "event" else [a]:
                chosen[member.action_id] = member
        for a in list(chosen.values()):
            if a.record_type == "event":
                chosen.update({m.action_id: m for m in groups[a.syn_group_id]})
        context = list(chosen.values())
        result = matches(context)
        if result is not None:
            # O crescimento exponencial só localiza contexto suficiente. Excluir
            # grupos dispensáveis antes de gravar quaisquer registros anteriores.
            for a in context:
                if a.action_id not in chosen:
                    continue
                group = groups[a.syn_group_id] if a.record_type == "event" else [a]
                ids = {member.action_id for member in group}
                if ids & required_ids:
                    continue
                smaller = [row for key, row in chosen.items() if key not in ids]
                trial = matches(smaller)
                if trial is not None:
                    result = trial
                    for key in ids:
                        del chosen[key]
            return sorted(chosen.values(), key=lambda a: a.action_id), result
        if size >= len(prior):
            raise EditError("Não foi possível reconstruir os comandos na fronteira do corte.")
        size = min(len(prior), max(1, size * 2))


def effect(session_dir: Path, cuts: list[tuple[int, int]]) -> dict:
    """O que a confirmação apagaria, antes de apagar. Bytes são estimativa; só leitura."""
    paths = SessionPaths(Path(session_dir))
    previous = seg.load(paths)
    frames = list(iter_rows(paths.frames, FRAMES_SCHEMA))
    boundaries = {p["first"] for p in previous["segments"]} if previous else {0}
    ranges = kept_ranges(len(frames), cuts, boundaries)
    kept = {i for first, last in ranges for i in range(first, last + 1)}
    removed = [i for i in range(len(frames)) if i not in kept]
    times = [f["capture_ns"] for f in frames]
    ends = seg.frame_ends(times, previous, 60)
    spans = [(times[i], ends[i]) for i in removed]
    starts = [s for s, _ in spans]
    actions = total_actions = 0
    for row in iter_rows(paths.actions, ACTIONS_SCHEMA):
        total_actions += 1
        at = bisect_right(starts, row["timestamp_ns"]) - 1
        actions += at >= 0 and row["timestamp_ns"] < spans[at][1]
    packets = subprocess.run(
        ["ffprobe", "-v", "error", "-ignore_editlist", "1", "-select_streams", "v:0",
         "-show_entries", "packet=size", "-of", "csv=p=0", str(paths.video)],
        capture_output=True, text=True, check=True, timeout=600).stdout.split()
    video = sum(int(packets[i].strip(",")) for i in removed if i < len(packets))
    others = sum(p.stat().st_size for p in (
        paths.frames, paths.dataset, paths.actions, paths.actions_journal,
        paths.showinfo_raw, paths.recorder_log) if p.exists())
    share = (len(removed) / len(frames) + actions / max(total_actions, 1)) / 2
    lossless = len(ranges) == 1 and ranges[0][0] == 0 and previous is None
    lossless = lossless and next(_probe(paths.video, "stream=has_b_frames")) == "0"
    return dict(frames=len(removed), kept=len(kept), actions=actions,
                duration_ns=str(sum(e - s for s, e in spans)),
                estimated_bytes=video + int(others * share), video_bytes=paths.video.stat().st_size,
                reencode=not lossless, segments=len(ranges))


def build(source: Path, target: Path, cuts: list[tuple[int, int]],
          phase: Callable[[str], None] = lambda _m: None, *,
          before_report: dict | None = None,
          reasons: dict[tuple[int, int], str] | None = None) -> dict:
    """Monta em `target` (vazio, mesmo nome da sessão) a sessão sem os frames de `cuts`."""
    old, new = SessionPaths(source), SessionPaths(target)
    name = source.name
    metadata = json.loads(old.metadata.read_text(encoding="utf-8"))
    previous = seg.load(old)
    if before_report is None:
        before_report = validate_session(source)
    frames = list(iter_rows(old.frames, FRAMES_SCHEMA))
    dataset = list(iter_rows(old.dataset, DATASET_SCHEMA))
    actions = [ActionRecord(**row) for row in iter_rows(old.actions, ACTIONS_SCHEMA)]
    parents = previous["segments"] if previous else [dict(
        first=0, count=len(frames), source_first=0, source_pts_ns=frames[0]["pts_ns"])]
    ranges = kept_ranges(len(frames), cuts, {p["first"] for p in parents})
    fps = metadata["target_fps"]
    ends = seg.frame_ends([f["capture_ns"] for f in frames], previous, fps)
    kept_ids = [i for a, b in ranges for i in range(a, b + 1)]
    recovery = _prove_localized_recovery(frames, previous, before_report, kept_ids)
    previous_checksums = {n: file_digest(source / n) for n in HASHED if (source / n).is_file()}

    phase("Cortando o vídeo")
    method = cut_video(old.video, new.video, ranges,
                       {**metadata["video_config"], "target_fps": fps}, allow_copy=previous is None)

    phase("Filtrando índices e comandos")
    spans, segments, first = [], [], 0
    for a, b in ranges:
        parent = next(p for p in parents if p["first"] <= a < p["first"] + p["count"])
        source_first = parent["source_first"] + a - parent["first"]
        count = b - a + 1
        segments.append(dict(
            first=first, last=first + count - 1, count=count,
            source_first=source_first, source_last=source_first + count - 1,
            start_ns=frames[a]["capture_ns"], end_ns=ends[b],
            source_pts_ns=parent["source_pts_ns"] + frames[a]["pts_ns"] - frames[parent["first"]]["pts_ns"],
            pts_ns=0, context_action_ids=[]))
        spans.append((a, b))
        first += count

    def _source_id(frame_idx: int) -> int:
        parent = next(p for p in parents if p["first"] <= frame_idx < p["first"] + p["count"])
        return parent["source_first"] + frame_idx - parent["first"]

    cut_reasons = reasons or {}
    removed_intervals = []
    for a, b in sorted(cuts):
        reason = cut_reasons.get((a, b), "manual")
        # Divide o intervalo removido nas fronteiras de segmentos anteriores para manter IDs originais contíguos.
        pos = a
        while pos <= b:
            parent = next(p for p in parents if p["first"] <= pos < p["first"] + p["count"])
            seg_end = min(b, parent["first"] + parent["count"] - 1)
            src_a = _source_id(pos)
            removed_intervals.append(dict(
                first=pos, last=seg_end, count=seg_end - pos + 1,
                source_first=src_a, source_last=src_a + (seg_end - pos),
                start_ns=frames[pos]["capture_ns"], end_ns=ends[seg_end],
                reason=reason))
            pos = seg_end + 1

    showinfo = _lines(old.showinfo_raw)
    _save_lines(new.showinfo_raw, (
        json.dumps({**json.loads(showinfo[i]), "n": n}) + "\n" for n, i in enumerate(kept_ids)))
    shutil.copyfile(old.clock_samples, new.clock_samples)
    shutil.copyfile(old.capture_evidence, new.capture_evidence)
    mapper = ClockMapper.from_config(
        iter_clock_samples(new.clock_samples),
        ClockSamplingConfig(**{f: metadata["clock"][f]
                               for f in ClockSamplingConfig.__dataclass_fields__}))
    records = seg.frame_records(seg.raw_frames(new, name, segments), mapper)
    for segment, part in zip(segments, records):
        segment["pts_ns"] = part[0].pts_ns
        for record in part:
            original = frames[kept_ids[record.frame_id]]
            if any(getattr(record, k) != original[k] for k in (
                    "capture_ns", "source_timestamp_ns", "raw_checksum", "clock_reliable",
                    "conversion_uncertainty_ns")):
                raise EditError("Frame reconstruído diverge do original.")
    flat = [r for part in records for r in part]
    _write(new.frames, FRAMES_SCHEMA, flat)

    origin_ns = next(f.capture_ns for f in flat if f.valid)
    times = seg.row_times(actions)
    used: dict[int, ActionRecord] = {}
    result, contexts = [], 0
    sync_metrics = SyncMetrics()
    for segment, part, (a, b) in zip(segments, records, spans):
        body = [x for x, t in zip(actions, times) if segment["start_ns"] <= t < segment["end_ns"]]
        prior = [x for x, t in zip(actions, times) if t < segment["start_ns"]]
        context, samples = _context(prior, body, part, dataset[a:b + 1], origin_ns)
        in_body = {x.action_id for x in body}
        segment["context_action_ids"] = [x.action_id for x in context if x.action_id not in in_body]
        contexts += len(segment["context_action_ids"])
        used.update({x.action_id: x for x in [*context, *body]})
        result.extend(seg.samples(part, seg.stream(context, body), origin_ns, sync_metrics))
    kept_actions = [used[i] for i in sorted(used)]
    _write(new.actions, ACTIONS_SCHEMA, kept_actions)
    _write(new.dataset, DATASET_SCHEMA, result)
    _save_lines(new.actions_journal, (
        line for line in _lines(old.actions_journal) if json.loads(line)["action_id"] in used))

    events = None
    if old.feedback.is_file():
        events = [row for row in iter_rows(old.feedback, FEEDBACK_SCHEMA)
                  if any(s["start_ns"] <= row["feedback_timestamp_ns"] < s["end_ns"] for s in segments)]
        events = [{**row, "feedback_id": i} for i, row in enumerate(events)]
        _write(new.feedback, FEEDBACK_SCHEMA, events)
    if old.recorder_log.is_file():
        _save_lines(new.recorder_log, _filter_log(_lines(old.recorder_log), len(frames), set(kept_ids)))

    window_s = float((before_report.get("thresholds") or {}).get("local_window_s", 1.0))
    window_ns = int(window_s * 1e9)
    timing = FrameTiming(fps, window_ns)
    segment_timings = []
    for part in records:
        st = FrameTiming(fps, window_ns)
        for record in part:
            timing.add(record)
            st.add(record)
        segment_timings.append(st)
    removed = len(frames) - len(flat)
    counts = dict(
        frames=len(flat), actions=len(kept_actions),
        native_events=sum(a.record_type == "event" for a in kept_actions),
        snapshots=sum(a.record_type == "snapshot" for a in kept_actions),
        periodic_snapshots=sum(a.record_subtype == "periodic_snapshot" for a in kept_actions),
        feedback=None if events is None else len(events), context_actions=contexts)
    if previous is not None:
        # Proveniência inicial é imutável em reedições.
        original = previous["original"]
    else:
        evidence = json.loads(old.capture_evidence.read_text(encoding="utf-8"))
        original = dict(
            session_id=name,
            schema_version=metadata.get("schema_version"),
            started_at=metadata.get("started_at"),
            frames=len(frames), actions=len(actions),
            bytes=sum(p.stat().st_size for p in source.iterdir() if p.is_file()),
            checksums=evidence.get("checksums"),
            technical_verdict=_technical_verdict(before_report))

    feedback = dict(metadata.get("force_feedback") or {})
    if events is not None and feedback.get("status") in ("captured_events", "available_no_events"):
        feedback.update(events_observed=len(events),
                        status="captured_events" if events else "available_no_events")

    # Métricas posteriores determinísticas (conferidas contra validate_session em apply()).
    latency_hist, snap_intervals, delta_hist = NsHistogram(), NsHistogram(), NsHistogram()
    for a in kept_actions:
        if a.record_type == "event" and a.kernel_timestamp_ns is not None:
            latency_hist.add(a.received_ns - a.kernel_timestamp_ns)
    periodic_total = span_total = 0
    for _ctx, body in seg.split_actions(kept_actions, segments):
        stimes = [a.timestamp_ns for a in body if a.record_subtype == "periodic_snapshot"]
        for before_t, after_t in zip(stimes, stimes[1:]):
            snap_intervals.add(after_t - before_t)
        periodic_total += len(stimes)
        if len(stimes) > 1:
            span_total += stimes[-1] - stimes[0]
    valid_count = 0
    for s in result:
        if s.valid:
            valid_count += 1
            if s.delta_ns is not None and s.delta_ns <= 0:
                delta_hist.add(s.delta_ns)
    duration_s = sum(st.last_ns - st.first_ns for st in segment_timings) / 1e9
    metrics_after = dict(
        duration_s=duration_s,
        frames=dict(
            total=len(flat), temporally_valid=valid_count,
            temporally_invalid=len(flat) - valid_count,
            semantically_excluded=0, in_candidate_intervals=0,
            training_candidates=valid_count),
        video=dict(max_conversion_uncertainty_ns=timing.max_uncertainty_ns, **timing.summary()),
        controller=dict(
            records=len(kept_actions), events=counts["native_events"], snapshots=counts["snapshots"],
            effective_snapshot_hz_from_artifacts=(
                (periodic_total - len(segments)) * 1e9 / span_total if span_total > 0 else None),
            snapshot_interval_ms=snap_intervals.summary_ms(),
            event_receive_latency_ms=latency_hist.summary_ms()),
        synchronization=dict(
            delta_ns_ms=delta_hist.summary_ms(),
            control_age_ms=sync_metrics.control_age_ns.summary_ms(),
            valid_ratio=round(valid_count / len(flat), 6) if flat else 0.0,
            invalid_samples=len(flat) - valid_count),
        force_feedback=(dict(status=feedback.get("status"), events_observed=feedback.get("events_observed"))
                        if feedback else None))

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    duration_removed = sum(
        ends[i] - frames[i]["capture_ns"] for i in set(range(len(frames))) - set(kept_ids))
    kept_intervals = [dict(
        first=s["first"], last=s["last"], count=s["count"],
        source_first=s["source_first"], source_last=s["source_last"],
        start_ns=s["start_ns"], end_ns=s["end_ns"]) for s in segments]
    new_checksums = {n: file_digest(target / n) for n in HASHED if (target / n).is_file()}
    operation = dict(
        at=now_iso, removed_frames=removed,
        removed_ns=duration_removed, removed_actions=len(actions) - len(kept_actions),
        previous_video_sha256=previous_checksums["session.mp4"]["sha256"],
        previous_checksums=previous_checksums,
        video_bytes_before=old.video.stat().st_size, video_bytes_after=new.video.stat().st_size,
        removed_intervals=removed_intervals, kept_intervals=kept_intervals,
        metrics_before=_compact_metrics(before_report),
        metrics_after=metrics_after,
        recovery=recovery,
        **method)
    operations = [*(previous["operations"] if previous else []), operation]
    reencodes = dict(
        count=sum(1 for op in operations if op.get("method") == "reencode"),
        methods=[op.get("method") for op in operations],
        psnr_min_db=[op.get("psnr_min_db") for op in operations if op.get("method") == "reencode"])
    resulting_verdict = dict(
        technical_status="approved",
        semantic_review="approved",
        eligible_for_training=True,
        technical_reasons=[], structural_reasons=[], quality_reasons=[], rejection_reasons=[],
        metrics=metrics_after)
    semantic_approval = dict(
        status="approved", origin="dataset_explorer", approved_at=now_iso,
        confirmed_with_edit=True,
        artifacts_sha256={
            "session.mp4": new_checksums["session.mp4"]["sha256"],
            "frames.parquet": new_checksums["frames.parquet"]["sha256"],
        })
    write_json_atomic(new.edit_manifest, dict(
        schema_version=EDIT_SCHEMA_VERSION, session_id=name, segments=segments, counts=counts,
        original=original, operations=operations, reencodes=reencodes,
        result=resulting_verdict, semantic_approval=semantic_approval,
        checksums=new_checksums))

    write_json_atomic(new.metadata, {
        **metadata, "schema_version": EDIT_SCHEMA_VERSION, "eligible_for_training": False,
        "rejection_reasons": [SEMANTIC_PENDING], "effective_fps": timing.effective_fps,
        "force_feedback": feedback or None})
    approve_digest(new, name)
    return operation


def approve_digest(paths: SessionPaths, name: str) -> None:
    """A confirmação humana vale para exatamente este vídeo, índice e manifesto."""
    identity = {p.name: file_digest(p)["sha256"]
                for p in (paths.video, paths.frames, paths.edit_manifest)}
    paths.annotations.write_text(json.dumps(dict(
        type="review", session_id=name, origin="dataset_explorer", status="approved",
        content_digest=content_digest(name, (), identity))) + "\n", encoding="utf-8")


def _filter_log(lines: list[str], total: int, kept: set[int]) -> list[str]:
    """O log tem uma linha showinfo por frame capturado, na ordem dos frames."""
    per_frame = [i for i, line in enumerate(lines)
                 if line.startswith("[Parsed_showinfo") and "config " not in line]
    keep = set(range(len(lines))) - set(per_frame)
    if len(per_frame) != total:
        raise EditError("Não foi possível identificar as linhas showinfo dos frames.")
    keep |= {per_frame[i] for i in kept}
    return [line for i, line in enumerate(lines) if i in keep]


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def exchange(staged: Path, official: Path) -> None:
    """Troca atômica de dois diretórios: não existe estado intermediário visível."""
    for item in staged.iterdir():
        _sync(item)
    _sync(staged)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(staged), -100, os.fsencode(official), 2):
        error = ctypes.get_errno()
        if error == errno.EIO:
            raise PublicationUncertain("Falha de E/S na troca. Ambas as entradas requerem conferência.")
        raise OSError(error, os.strerror(error))
    try:
        _sync(official.parent)
        _sync(staged.parent)
    except OSError as exc:
        raise PublicationUncertain("Troca realizada. Persistência pendente de recuperação.") from exc


@contextmanager
def staging(root: Path, token: str, name: str):
    """Área temporária da operação, travada enquanto viver e sempre removida ao sair."""
    base = root / "staging"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    if base.resolve() != base.absolute():
        raise EditError("Área temporária insegura.")
    holder = base / token
    holder.mkdir(mode=0o700)
    with guard.session_lock(holder):
        remove = True
        try:
            (holder / name).mkdir()
            yield holder / name
        except PublicationUncertain:
            remove = False
            raise
        finally:
            # Se a troca ainda não estiver durável, a versão anterior é a reserva.
            if remove:
                try:
                    shutil.rmtree(holder)
                    _sync(base)
                except OSError as exc:
                    raise CleanupPending("Confira a sessão publicada. Limpeza temporária pendente.") from exc


def recover(root: Path, sessions: Path | None = None) -> int:
    """Após queda: o que sobrou é versão nunca publicada ou já substituída. Ambas saem."""
    base = root / "staging"
    removed = 0
    sessions = sessions or root.parent / "sessions"
    if base.is_dir() and base.resolve() == base.absolute():
        for holder in base.iterdir():
            try:
                if not re.fullmatch("[0-9a-f]{12}|[0-9a-f]{32}", holder.name):
                    continue
                with guard.session_lock(holder):
                    entries = list(holder.iterdir())
                    if entries:
                        if len(entries) != 1 or entries[0].is_symlink() or not entries[0].is_dir():
                            continue
                        official = sessions / entries[0].name
                        with guard.session_lock(official, read=True):
                            guard.snapshot(official)
                            report = validate_session(official)
                            paths = SessionPaths(official)
                            stored = json.loads(paths.quality_report.read_text())
                            metadata = json.loads(paths.metadata.read_text())
                            if (report["structural_reasons"] or report["execution_errors"]
                                    or report["session_id"] != official.name or stored != report
                                    or metadata.get("eligible_for_training") != report["eligible_for_training"]
                                    or metadata.get("rejection_reasons") != report["rejection_reasons"]):
                                logging.warning("Recuperação preservou %s: sessão oficial inconsistente", holder)
                                continue
                            _sync(sessions)
                            _sync(holder)
                            shutil.rmtree(holder)
                    else:
                        holder.rmdir()
                    _sync(base)
                    removed += 1
            except guard.Busy:
                continue
            except (ValidationError, OSError, ValueError) as exc:
                logging.warning("Recuperação pendente em %s: %s", holder, exc)
    return removed


def apply(session_dir: Path, cuts, staged: Path, phase: Callable[[str], None] = lambda _m: None,
          validate: Callable = validate_session, *,
          reasons: dict[tuple[int, int], str] | None = None) -> tuple[dict, dict]:
    """Valida o original, monta, valida o resultado e troca. Devolve (operação, relatório)."""
    session_dir = Path(session_dir)
    needed = 2 * sum(p.stat().st_size for p in session_dir.iterdir() if p.is_file())
    if shutil.disk_usage(staged).free < needed:
        raise EditError("Espaço livre insuficiente para montar a sessão editada.")
    original = guard.snapshot(session_dir)
    known = {*HASHED, "capture_evidence.json", "metadata.json", "quality_report.json",
             "annotations.jsonl", "edit_manifest.json", "rejection.json"}
    if set(original[-1]) - known:
        raise EditError("A sessão contém arquivos fora do contrato de edição.")
    phase("Validando a sessão antes da edição")
    before_report = validate(session_dir)
    check_editable(before_report)
    operation = build(session_dir, staged, cuts, phase,
                      before_report=before_report, reasons=reasons)
    phase("Validando a sessão editada")
    report = validate(staged)
    if report["eligible_for_training"] and report["frames"]["training_candidates"] != report["frames"]["total"]:
        raise EditError("Há frames mantidos inelegíveis.")
    if not report["eligible_for_training"]:
        raise EditError("O resultado não passa na validação oficial: " +
                        ", ".join(report["rejection_reasons"]))
    manifest = seg.load(SessionPaths(staged))
    expected_after = _compact_metrics(report)
    # max_pts_error_ns é medido na validação do vídeo; os demais campos devem coincidir exatamente.
    expected_after["video"].pop("max_pts_error_ns", None)
    if manifest is None or manifest["result"]["metrics"] != expected_after:
        raise EditError("Métricas registradas no manifesto divergem do parecer oficial.")
    publish_verdict(staged, report)
    published = SessionPaths(staged)
    meta = json.loads(published.metadata.read_text())
    if (json.loads(published.quality_report.read_text()) != report
            or meta.get("eligible_for_training") is not True or meta.get("rejection_reasons") != []):
        raise EditError("Parecer da edição não foi publicado por inteiro.")
    if guard.snapshot(session_dir) != original:
        raise ValidationError("A sessão mudou durante a edição.")
    phase("Publicando e apagando o que foi removido")
    with guard.session_lock(staged):
        for parent in (staged.parent, staged.parent.parent, staged.parent.parent.parent, session_dir.parent.parent):
            _sync(parent)
        exchange(staged, session_dir)
    return operation, report
