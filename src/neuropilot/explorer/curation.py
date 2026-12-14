"""Fronteiras inclusivas na interface, monotônicas semiabertas no disco."""
from array import array
from bisect import bisect_left
from dataclasses import asdict
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from neuropilot.recorder import segments
from neuropilot.recorder.annotations import Exclusion, load_annotations
from neuropilot.recorder.config import CURRENT_SCHEMAS, SCHEMA_VERSION
from neuropilot.recorder.storage import DATASET_SCHEMA, FRAMES_SCHEMA
from .catalog import _read
from .replay import KEY, rows


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Interval(Strict):
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    reason: str = Field(min_length=1, max_length=512)
    status: Literal["confirmed", "candidate", "rejected"] = "confirmed"
    source: int | None = Field(default=None, ge=0)


class Edit(Strict):
    intervals: list[Interval] = Field(max_length=9999)
    merge: bool = False


class Approval(Strict):
    confirm: bool


class Apply(Strict):
    confirm: bool
    edit: Edit


def require(ok, message):
    if not ok:
        raise HTTPException(422, message)


class Document:
    def __init__(self, paths):
        self.paths = paths
        self.name = paths.session_dir.name
        meta, evidence = _read(paths.metadata), _read(paths.capture_evidence)
        self.report = _read(paths.quality_report)
        # Sessão editada: metadata 1.5; a evidência continua a da captura original.
        require(all(d.get("session_id") == self.name and d.get("session_status") == "completed"
                    for d in (meta, evidence))
                and meta.get("schema_version") in CURRENT_SCHEMAS
                and evidence.get("schema_version") == SCHEMA_VERSION
                and not paths.rejection.exists() and not any(
                    d.get("terminal_rejection") for d in (meta, self.report)),
                "Curadoria indisponível para sessão legada, incompleta ou rejeitada.")
        self.capture = array("q")
        self.valid = array("I", [0])
        self.pts = array("q")
        frames = rows(paths.frames, FRAMES_SCHEMA, KEY)
        records = rows(paths.dataset, DATASET_SCHEMA, KEY + ["valid"])
        for i, (frame, row) in enumerate(zip(frames, records, strict=True)):
            t, pts = frame["capture_ns"], frame["pts_ns"]
            require(frame["frame_id"] == i and frame["session_id"] == self.name
                    and all(row[key] == frame[key] for key in KEY)
                    and type(row["valid"]) is bool and type(t) is int and type(pts) is int
                    and t >= 0 and (not i or (t > self.capture[-1] and pts > self.pts[-1])),
                    "Índice temporal ambíguo ou dataset divergente.")
            self.capture.append(t)
            self.pts.append(pts)
            self.valid.append(self.valid[-1] + row["valid"])
        fps = meta.get("target_fps")
        require(self.capture and type(fps) is int and fps == 60, "Limites oficiais indisponíveis.")
        manifest = segments.load(paths)
        self.ends = segments.frame_ends(self.capture, manifest, fps)
        self.gaps = [(self.ends[s["first"]-1], s["start_ns"]) for s in manifest["segments"][1:]] if manifest else []
        self.stop = self.ends[-1]
        require(self.stop < 2**63, "Fim fora de int64.")
        self.notes = self.load(paths.annotations)

    def load(self, path):
        notes = load_annotations(path, self.name, session_start_ns=self.capture[0],
                                 session_end_ns=self.stop)
        require(not notes.errors, "Anotações inválidas. Confira o arquivo antes de editar.")
        return notes

    def convert(self, edit):
        items = []
        for spec in edit.intervals:
            a, b = spec.first, spec.last
            require(a <= b < len(self.capture), "Intervalo fora da sessão ou invertido.")
            reason = spec.reason.strip()
            require(reason and reason.isprintable(), "Informe um motivo legível.")
            start = self.capture[a]
            end = self.ends[b]
            origin = "dataset_explorer"
            if spec.source is not None:
                require(spec.source < len(self.notes.exclusions), "Referência desconhecida.")
                old = self.notes.exclusions[spec.source]
                if (a, b) == self.bounds(old):
                    start, end = old.start_ns, old.end_ns
                    if (spec.status, spec.reason) == (old.status, old.reason):
                        origin, reason = old.origin, old.reason
            items.append(Exclusion(start, end, reason, origin, spec.status))
        result = []
        active = None
        for item in sorted(items, key=lambda e: e.start_ns):
            if item.status != "rejected":
                if active is not None and result[active].end_ns > item.start_ns:
                    prev = result[active]
                    require(edit.merge and (prev.reason, prev.status, prev.origin) ==
                            (item.reason, item.status, item.origin),
                            "Sobreposição. Ajuste os limites ou mescle intervalos compatíveis.")
                    result[active] = Exclusion(prev.start_ns, max(prev.end_ns, item.end_ns),
                                               item.reason, item.origin, item.status)
                    continue
                active = len(result)
            result.append(item)
        return tuple(result)

    def bounds(self, item):
        return bisect_left(self.capture, item.start_ns), bisect_left(self.capture, item.end_ns)-1

    def summary(self, items):
        excluded = duration = 0
        candidates = self.valid[-1]
        intervals = []
        for i, item in enumerate(items):
            a, b = self.bounds(item)
            require(a <= b, "Intervalo preexistente sem frame. Revisão manual necessária.")
            if item.status == "confirmed":
                excluded += b-a+1
                duration += item.end_ns-item.start_ns - sum(
                    max(0, min(item.end_ns, end) - max(item.start_ns, start)) for start,end in self.gaps)
                candidates -= self.valid[b+1]-self.valid[a]
            intervals.append(dict(asdict(item), first=a, last=b, source=i,
                                  start_ns=str(item.start_ns), end_ns=str(item.end_ns),
                                  first_pts=str(self.pts[a]), last_pts=str(self.pts[b])))
        return dict(intervals=intervals, excluded=excluded, kept=len(self.capture)-excluded,
                    candidates=candidates, excluded_ns=str(duration),
                    kept_ns=str(self.stop-self.capture[0]-sum(b-a for a,b in self.gaps)-duration))
