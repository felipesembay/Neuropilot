"""Redução visual em PTS. Os valores do tooltip vêm de replay/samples."""
from collections import Counter
from bisect import bisect_right

from neuropilot.recorder import segments as seg
from .analytics import records
from .replay import AXES, feedback


def reduce_points(source, left, right, width, events=(), boundaries=frozenset()):
    points, markers = [], {}
    pending = {}
    times = sorted(int(e["feedback_timestamp_ns"]) for e in events)
    previous = None
    last_bucket = -1

    def emit():
        for i, point in sorted({p[0]:p for p in pending.values()}.items()):
            points.append([str(i), str(point[1]), *point[2]])
        pending.clear()

    def mark(bucket, kind, frame, amount=1):
        counts, first = markers.setdefault(bucket,(Counter(),{}))
        counts[kind] += amount
        first.setdefault(kind,str(frame))

    def attach(frame, bucket, end):
        start = frame["capture_ns"]
        if end > start:
            n = bisect_right(times,end-1)-bisect_right(times,start-1)
            if n:
                mark(bucket,"ff",frame["frame_id"],n)

    for f,r in source:
        t, i = f["pts_ns"], f["frame_id"]
        cut = i in boundaries
        if previous and last_bucket >= 0:
            attach(previous,last_bucket,previous["capture_ns"]+1 if cut else f["capture_ns"])
        if t < left:
            previous = f
            continue
        if t > right:
            previous = None
            break
        bucket = min(width-1,(t-left)*width//max(1,right-left))
        if bucket != last_bucket:
            emit()
        if cut:
            mark(bucket,"cut",i)
            emit()
            if points and points[-1] is not None:
                points.append(None)
        elif previous:
            dt = t-previous["pts_ns"]
            kind = "lt8" if dt < 8_000_000 else "lt13" if dt < 13_000_000 else (
                "gt25" if dt > 25_000_000 else "gt20" if dt > 20_000_000 else None)
            if kind:
                mark(bucket,kind,i)
        for field,flag in (("invalid",not r["valid"]),("gap",f["gap_detected"]),
                           ("duplicate",f["duplicate_frame"])):
            if flag:
                mark(bucket,field,i)
        if not r["valid"] or f["gap_detected"]:
            emit()
            if points and points[-1] is not None:
                points.append(None)
        if r["valid"]:
            point = (i,t,[r[k] for k in AXES])
            pending.setdefault("first",point)
            pending["last"] = point
            for j,v in enumerate(point[2]):
                if j not in pending or v < pending[j][2][j]:
                    pending[j] = point
                if j+4 not in pending or v > pending[j+4][2][j]:
                    pending[j+4] = point
        previous,last_bucket = f,bucket
        if len(points)>50000:
            raise ValueError("Muitas descontinuidades. Aproxime a janela.")
    emit()
    if previous and last_bucket>=0:
        attach(previous,last_bucket,previous["capture_ns"]+1)
    return {"points":points,"markers":markers}


def timeline(paths,revision,pts,start,end,width):
    if not 0 <= start <= end < len(pts):
        raise ValueError("intervalo inválido")
    try:
        status, events = feedback(paths,revision)
    except (ValueError,OSError,KeyError,TypeError):
        status,events = "unavailable",[]
    first = max(0,start-1)
    result = reduce_points(records(paths,first,end-first+2),pts[start],pts[end],width,events,
                           seg.starts(paths))
    return dict(result,feedback=status,revision=revision)
