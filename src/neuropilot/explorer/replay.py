"""Leitura projetada e associação estrita dos artefatos publicados."""
from array import array
from bisect import bisect_right
from functools import lru_cache
import json
import math
import os
import stat
from contextlib import contextmanager
import subprocess

import pyarrow.parquet as pq

from neuropilot.recorder.storage import DATASET_SCHEMA, FRAMES_SCHEMA, FEEDBACK_SCHEMA
from neuropilot.recorder.sync import ticks_to_ns

AXES = ("throttle", "yaw", "pitch", "roll")
KEY = ["session_id", "frame_id", "pts_ns", "capture_ns"]
FIELDS = KEY + ["action_id", "action_ns", "delta_ns", "control_age_ms", "valid",
                "invalid_reason", "event_received_after_frame", *AXES]


@contextmanager
def artifact(path):
    parent = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("artefato inseguro")
        yield stream


def rows(path, schema, columns, start=0, limit=None):
    with artifact(path) as stream:
        with pq.ParquetFile(stream) as table:
            if not table.schema_arrow.equals(schema):
                raise ValueError("schema")
            offset = 0
            for group in range(table.num_row_groups):
                count = table.metadata.row_group(group).num_rows
                if offset + count <= start:
                    offset += count
                    continue
                for batch in table.iter_batches(2048, row_groups=[group], columns=columns):
                    skip = max(0, start - offset)
                    offset += len(batch)
                    part = batch.slice(min(skip, len(batch)), limit)
                    yield from part.to_pylist()
                    if limit is not None:
                        limit -= len(part)
                        if not limit:
                            return


@lru_cache(maxsize=2)
def index(paths, revision):
    with artifact(paths.video) as video:
        fd = video.fileno()
        probe = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-f", "mov",
            "-read_intervals", "%+#4", "-show_entries",
            "frame=pts:stream=time_base,start_pts,width,height:format=start_time",
            "-of", "json", f"/proc/self/fd/{fd}"], pass_fds=(fd,), check=True,
            timeout=8, capture_output=True)
    data = json.loads(probe.stdout)
    stream = data["streams"][0]
    tb = tuple(map(int, stream["time_base"].split("/")))
    if stream["width"] * stream["height"] > 4096 * 2160:
        raise ValueError("resolução")
    if (stream["start_pts"] != 0 or float(data["format"]["start_time"]) != 0
            or data["frames"][0]["pts"] != 0):
        raise ValueError("origem não confirmada")
    pts = array("q")
    for r in rows(paths.frames, FRAMES_SCHEMA, KEY + ["pts_raw", "pts_time_base_num", "pts_time_base_den"]):
        if (len(pts) >= 5_500_000 or r["frame_id"] != len(pts)
                or r["session_id"] != paths.session_dir.name or r["pts_raw"] is None
                or (r["pts_time_base_num"], r["pts_time_base_den"]) != tb
                or ticks_to_ns(r["pts_raw"], *tb) != r["pts_ns"]
                or (r["pts_ns"] <= pts[-1] if pts else r["pts_ns"] != 0)):
            raise ValueError("índice PTS ambíguo")
        pts.append(r["pts_ns"])
    if not pts:
        raise ValueError("sem frames")
    return pts, tb


def decimal(row):
    return {k: str(v) if v is not None and k.endswith(("_ns", "_id")) else v for k, v in row.items()}


def sample(frame, data):
    if any(frame[k] != data[k] for k in KEY):
        raise ValueError("divergência entre tabelas")
    t = data["action_ns"]
    valid = (frame["valid"] and frame["clock_reliable"] and data["valid"]
             and t is not None and data["action_id"] is not None
             and t - frame["capture_ns"] == data["delta_ns"] <= 0
             and all(data[k] is not None and math.isfinite(data[k])
                     and (0 if k == "throttle" else -1) <= data[k] <= 1 for k in AXES))
    if data["control_age_ms"] is not None and not math.isfinite(data["control_age_ms"]):
        data["control_age_ms"] = None
        valid = False
    if not valid:
        data.update(dict.fromkeys(AXES))
        data["invalid_reason"] = data["invalid_reason"] or frame["invalid_reason"] or "inconsistent_sample"
    return decimal({**frame, **data, "valid": bool(valid), "events": []})


@lru_cache(maxsize=2)
def feedback(paths, revision):
    with artifact(paths.quality_report) as stream:
        report = json.load(stream)["force_feedback"]
    status = report["status"]
    events = []
    if status not in ("captured_events", "available_no_events", "unavailable", "compromised"):
        return "unavailable", []
    if status in ("captured_events", "available_no_events"):
        for event in rows(paths.feedback, FEEDBACK_SCHEMA, None):
            if (len(events) >= 8192 or event["session_id"] != paths.session_dir.name
                    or event["feedback_id"] != len(events)):
                return "compromised", []
            events.append(event)
        if len(events) != report["events_observed"] or bool(events) != (status == "captured_events"):
            return "compromised", []
    return status, events


def samples(paths, revision, start, limit):
    pts, _ = index(paths, revision)
    count = min(len(pts) - start, limit)
    if count <= 0:
        raise ValueError("intervalo")
    frames = list(rows(paths.frames, FRAMES_SCHEMA, KEY + ["valid", "invalid_reason", "clock_reliable",
        "duplicate_frame", "gap_detected", "conversion_uncertainty_ns"], start, count + 1))
    data = rows(paths.dataset, DATASET_SCHEMA, FIELDS, start, count)
    result = [sample(f, d) for f, d in zip(frames[:count], data, strict=True)]
    if len(result) != count:
        raise ValueError("tabela incompleta")
    times = [f["capture_ns"] for f in frames]
    try:
        status, events = feedback(paths, revision)
        if any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("capturas ambíguas")
        for event in events:
            t = event["feedback_timestamp_ns"]
            i = bisect_right(times, t) - 1
            if 0 <= i < count and (i+1 < len(times) or t == times[i]):
                result[i]["events"].append(decimal(event))
    except (ValueError, OSError, KeyError, TypeError):
        status = "unavailable"
    if len(times) == count:
        result[-1]["open_interval"] = True
    return {"feedback": status, "rows": result}
