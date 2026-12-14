"""Sessões editadas (schema 1.5): segmentos contínuos descritos em edit_manifest.json.

Os schemas Parquet não mudam. `frame_id` é renumerado; o manifesto liga cada segmento aos
frames originais. Frames e amostras de um segmento são reconstruídos pelas mesmas funções do
recorder, sem atravessar a fronteira. Este módulo só lê.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import zip_longest
import json
from pathlib import Path
from typing import Iterator

from neuropilot.recorder.config import EDIT_SCHEMA_VERSION, SessionPaths
from neuropilot.recorder.sync import (
    RawVideoFrame,
    SyncConfig,
    SyncMetrics,
    build_frame_records,
    synchronize_stream,
    ticks_to_ns,
)
from neuropilot.recorder.video import FrameCorrespondenceError, _probe, video_time_base

_SEGMENT_KEYS = ("first", "count", "source_first", "start_ns", "end_ns", "source_pts_ns", "pts_ns")


def load(paths: SessionPaths) -> dict | None:
    """None sem manifesto. ValueError se o manifesto não descrever segmentos coerentes."""
    if not paths.edit_manifest.exists():
        return None
    data = json.loads(paths.edit_manifest.read_text(encoding="utf-8"))
    segments = data.get("segments") if isinstance(data, dict) else None
    if (not segments or data.get("schema_version") != EDIT_SCHEMA_VERSION
            or not isinstance(data.get("counts"), dict)
            or not isinstance(data.get("checksums"), dict)):
        raise ValueError("manifesto de edição incompleto")
    next_first, source_end, time_end = 0, -1, -1
    for segment in segments:
        if any(type(segment.get(k)) is not int or segment[k] < 0 for k in _SEGMENT_KEYS):
            raise ValueError("segmento com campos inválidos")
        # Só há fronteira onde frames originais foram de fato removidos.
        if (segment["first"] != next_first or not segment["count"]
                or segment["source_first"] <= source_end
                or segment["start_ns"] < time_end or segment["end_ns"] <= segment["start_ns"]
                or not isinstance(segment.get("context_action_ids"), list)):
            raise ValueError("segmentos incoerentes")
        next_first += segment["count"]
        source_end = segment["source_first"] + segment["count"]
        time_end = segment["end_ns"]
    original = data.get("original")
    operations = data.get("operations")
    verdict = original.get("technical_verdict") if isinstance(original, dict) else None
    result = data.get("result")
    approval = data.get("semantic_approval")
    reencodes = data.get("reencodes")
    if (not isinstance(original, dict) or type(original.get("frames")) is not int
            or type(original.get("actions")) is not int
            or not isinstance(original.get("session_id"), str)
            or not isinstance(original.get("checksums"), dict)
            or not isinstance(verdict, dict)
            or verdict.get("technical_status") not in ("approved", "rejected")
            or not isinstance(verdict.get("technical_reasons"), list)
            or not isinstance(verdict.get("structural_reasons"), list)
            or not isinstance(verdict.get("quality_reasons"), list)
            or not isinstance(verdict.get("rejection_reasons"), list)
            or not isinstance(verdict.get("metrics"), dict)
            or not isinstance(operations, list)
            or not operations or source_end > original["frames"]
            or next_first != data["counts"].get("frames")
            or any(not isinstance(op, dict) or type(op.get("removed_frames")) is not int
                   or op["removed_frames"] <= 0
                   or not isinstance(op.get("removed_intervals"), list)
                   or not isinstance(op.get("kept_intervals"), list)
                   or not isinstance(op.get("previous_checksums"), dict)
                   or not isinstance(op.get("metrics_before"), dict)
                   or not isinstance(op.get("metrics_after"), dict)
                   for op in operations)
            or next_first + sum(op["removed_frames"] for op in operations) != original["frames"]
            or not isinstance(result, dict)
            or result.get("technical_status") not in ("approved", "rejected")
            or not isinstance(result.get("metrics"), dict)
            or not isinstance(approval, dict)
            or approval.get("status") != "approved"
            or not isinstance(approval.get("artifacts_sha256"), dict)
            or not isinstance(reencodes, dict)
            or reencodes.get("count") != sum(1 for op in operations if op.get("method") == "reencode")):
        raise ValueError("contagens ou proveniência do manifesto inválidas")
    return data


def frame_ends(captures, manifest: dict | None, fps: int):
    """Limites exclusivos de captura, inclusive no último frame de cada segmento."""
    ends = captures[1:]
    ends.append(captures[-1] + 10**9 // fps)
    if manifest:
        for part in manifest["segments"]:
            ends[part["first"] + part["count"] - 1] = part["end_ns"]
    return ends


def starts(paths: SessionPaths) -> frozenset[int]:
    """frame_id que abrem um segmento depois do primeiro: nada temporal atravessa estes pontos."""
    manifest = load(paths)
    return frozenset() if manifest is None else frozenset(
        s["first"] for s in manifest["segments"][1:])


def raw_frames(
    paths: SessionPaths, session_id: str, segments: list[dict], *, tolerance_us: int = 10
) -> list[list[RawVideoFrame]]:
    """Pareia showinfo[i] com o PTS do arquivo; o PTS relativo é conferido dentro do segmento."""
    num, den = video_time_base(paths.video)
    lines: Iterator = iter(())
    result: list[list[RawVideoFrame]] = [[] for _ in segments]
    ends = [s["first"] + s["count"] for s in segments]
    current, first, index = 0, None, 0
    with paths.showinfo_raw.open(encoding="utf-8") as showinfo:
        lines = zip_longest(showinfo, _probe(paths.video, "frame=pts"))
        for index, (line, pts_text) in enumerate(lines):
            if line is None or pts_text is None or index >= ends[-1]:
                raise FrameCorrespondenceError(f"Contagens diferentes no frame {index}.")
            if index == ends[current]:
                current, first = current + 1, None
            info = json.loads(line)
            tb = (info["time_base_num"], info["time_base_den"])
            if info["n"] != index or type(info["pts"]) is not int:
                raise FrameCorrespondenceError(f"Registro inválido no frame {index}.")
            pts_raw = int(pts_text)
            source_ns, pts_ns = ticks_to_ns(info["pts"], *tb), ticks_to_ns(pts_raw, num, den)
            first = first or (source_ns, pts_ns)
            if abs((source_ns - first[0]) - (pts_ns - first[1])) > tolerance_us * 1000:
                raise FrameCorrespondenceError(f"Frame {index}: PTS relativo diverge.")
            result[current].append(RawVideoFrame(
                session_id=session_id, frame_id=index, source_pts_raw=info["pts"],
                source_time_base_num=tb[0], source_time_base_den=tb[1],
                source_clock="CLOCK_REALTIME", pts_raw=pts_raw, pts_time_base_num=num,
                pts_time_base_den=den, raw_checksum=info.get("checksum")))
    if sum(map(len, result)) != ends[-1]:
        raise FrameCorrespondenceError("Vídeo menor que os segmentos declarados.")
    return result


def frame_records(raw: list[list[RawVideoFrame]], clock_mapper) -> list[list]:
    """Cada segmento começa sem frame anterior: a lacuna do corte não é uma falha de captura."""
    return [list(build_frame_records(
        part, clock_mapper=clock_mapper, max_frame_gap_ns=SyncConfig().max_frame_gap_ns))
        for part in raw]


def row_times(actions: list) -> list[int]:
    """Instante de cada linha; um grupo SYN_REPORT nunca é partido."""
    groups: dict[int, int] = {}
    for a in actions:
        if a.record_type == "event":
            groups[a.syn_group_id] = min(a.timestamp_ns, groups.get(a.syn_group_id, a.timestamp_ns))
    return [groups[a.syn_group_id] if a.record_type == "event" else a.timestamp_ns for a in actions]


def split_actions(actions: list, segments: list[dict]) -> list[tuple[list, list]]:
    """(contexto de sincronização, corpo) de cada segmento, na ordem de action_id."""
    times = row_times(actions)
    by_id = {a.action_id: a for a in actions}
    result = []
    for segment in segments:
        body = [a for a, t in zip(actions, times) if segment["start_ns"] <= t < segment["end_ns"]]
        context = [by_id[i] for i in segment["context_action_ids"]]
        result.append((context, body))
    return result


def stream(context: list, body: list) -> list:
    return sorted({a.action_id: a for a in [*context, *body]}.values(), key=lambda a: a.action_id)


def samples(frames: list, actions: list, origin_ns: int, metrics: SyncMetrics | None = None) -> list:
    """Sincronização oficial de um segmento. elapsed_ms continua no relógio original."""
    result = synchronize_stream(
        frames, actions, metrics=metrics,
        config=SyncConfig(check_action_id_continuity=False))
    return [replace(s, elapsed_ms=(s.capture_ns - origin_ns) / 1e6) for s in result]
