"""Estatísticas de amostras originais. Nenhuma decisão é publicada pelo Explorer."""
from collections import Counter
from bisect import bisect_right
import math

from neuropilot.recorder import segments as seg
from neuropilot.recorder.annotations import load_annotations
from neuropilot.recorder.stats import NsHistogram
from neuropilot.recorder.storage import FRAMES_SCHEMA, DATASET_SCHEMA
from .cadence import Cadence, COLUMNS
from .replay import AXES, FIELDS, feedback, rows, sample


class Distribution:
    """Momentos e histograma ponderados. Quantis exatos até 4096 valores distintos."""
    def __init__(self, axis):
        self.low = 0 if axis == "throttle" else -1
        self.span = 1 - self.low
        self.mid = self.low + self.span / 2
        self.weight = self.total = self.square = 0
        self.bins = [0] * 40
        self.values = Counter()
        self.approx = False
        self.rates = Counter()
        self.change = self.seconds = self.pairs = 0

    def record(self, x, w):
        key = self.low + round((x-self.low)*4096/self.span)*self.span/4096 if self.approx else x
        self.values[key] += w
        if not self.approx and len(self.values) > 4096:
            self.approx = True
            old, self.values = self.values, Counter()
            for k, v in old.items():
                self.record(k, v)

    def add(self, x, w, tolerance, saturation):
        self.weight += w
        self.total += x*w
        self.square += x*x*w
        self.bins[min(39, int(40*(x-self.low)/self.span))] += w
        self.record(x, w)
        side = 'negative' if x < self.mid-tolerance*self.span else 'positive' if x > self.mid+tolerance*self.span else 'center'
        self.rates[side] += w
        if x <= self.low+saturation*self.span or x >= 1-saturation*self.span:
            self.rates["saturated"] += w
        return side != "center"

    def merge(self, other):
        for key in ("weight", "total", "square", "change", "seconds", "pairs"):
            setattr(self, key, getattr(self, key)+getattr(other, key))
        self.bins = [a+b for a,b in zip(self.bins,other.bins)]
        self.rates.update(other.rates)
        for k,v in other.values.items():
            self.record(k,v)
        self.approx |= other.approx

    def summary(self):
        w = self.weight
        if not w:
            return None
        ordered = sorted(self.values.items())
        def at(rank):
            for x, count in ordered:
                if rank < count:
                    return x
                rank -= count
            return ordered[-1][0]
        def quantile(p):
            pos = (w-1)*p/100
            lo = int(pos)
            return at(lo) + (pos-lo)*(at(lo+1)-at(lo))
        mean = self.total/w
        return dict(mean=mean, sd=math.sqrt(max(0,self.square/w-mean**2)),
                    quantiles=[quantile(q) for q in (1,5,25,50,75,95,99)], approximate=self.approx,
                    bins=[n/w for n in self.bins], pairs=self.pairs,
                    variation=self.change/self.pairs if self.pairs else None,
                    speed=self.change/self.seconds if self.seconds else None,
                    **{k:self.rates[k]/w for k in ("center","negative","positive","saturated")})


class Commands:
    def __init__(self):
        self.axes = {k:Distribution(k) for k in AXES}
        self.used = self.weight = self.population = self.missing = 0
        self.combinations = Counter()

    def add(self, row, weight, center, saturation):
        self.used += 1
        self.weight += weight
        active = [k for k,d in self.axes.items() if d.add(row[k],weight,center,saturation)]
        self.combinations[" + ".join(active) or "Centro"] += weight

    def merge(self, other):
        for key in ("used","weight","population","missing"):
            setattr(self,key,getattr(self,key)+getattr(other,key))
        self.combinations.update(other.combinations)
        for key, dist in self.axes.items():
            dist.merge(other.axes[key])

    def summary(self):
        return dict(used=self.used, weight=self.weight, population=self.population, missing=self.missing,
                    axes={k:v.summary() for k,v in self.axes.items()},
                    combinations={k:n/self.weight for k,n in self.combinations.most_common()})


def records(paths, start=0, limit=None):
    frames = rows(paths.frames,FRAMES_SCHEMA,COLUMNS,start,limit)
    dataset = rows(paths.dataset,DATASET_SCHEMA,FIELDS,start,limit)
    for i,(f,d) in enumerate(zip(frames,dataset,strict=True),start):
        if f["session_id"] != paths.session_dir.name or f["frame_id"] != i:
            raise ValueError("Identificação divergente")
        value = sample(f,d)
        yield f, value


def summarize(paths, revision, detail, population, weighting, center, saturation):
    stats = Commands()
    boundaries = seg.starts(paths)
    cadence = Cadence(boundaries)
    delta, age = NsHistogram(), NsHistogram()
    invalid = Counter()
    notes = None
    if paths.annotations.exists():
        first, last = [next(rows(paths.frames,FRAMES_SCHEMA,["capture_ns"],i,1))["capture_ns"]
                       for i in (0,detail.frames-1)]
        notes = load_annotations(paths.annotations,detail.session_id,session_start_ns=first,
                                 session_end_ns=last+10**9//60)
        if notes.errors:
            raise ValueError("Anotações inválidas")
    intervals = sorted((e.start_ns,e.end_ns) for e in notes.exclusions
                       if e.status=="confirmed") if notes else []
    starts = [start for start,_ in intervals]
    eligible = (detail.eligible_for_training and detail.technical_status=="approved"
                and detail.semantic_review=="approved" and not detail.legacy)
    valid = excluded = candidates = 0
    previous = None
    for f,r in records(paths):
        cadence.add(f)
        if f["frame_id"] in boundaries:
            previous = None  # variação e peso temporal não atravessam um corte
        t = f["capture_ns"]
        j = bisect_right(starts,t)-1
        out = j >= 0 and t < intervals[j][1]
        valid += r["valid"]
        excluded += out
        candidate = r["valid"] and not out
        candidates += candidate
        include = population == "all" or (candidate and (population == "candidates" or eligible))
        stats.population += include
        if not r["valid"]:
            invalid[r["invalid_reason"]] += 1
            stats.missing += include
        elif include:
            delta.add(int(r["delta_ns"]))
            if r["control_age_ms"] is not None:
                age.add(round(r["control_age_ms"]*1e6))
            if weighting == "frame":
                stats.add(r,1,center,saturation)
        if previous and r["valid"] and include and not f["gap_detected"] and not f["timestamp_regression"]:
            old, prev, excluded_before = previous
            dt = t-old
            if dt > 0:
                crosses = j >= 0 and old < intervals[j][1]
                if weighting == "time" and (not crosses or (out and intervals[j][0] <= old)):
                    stats.add(prev,dt,center,saturation)
                if not crosses and not excluded_before:
                    for k,d in stats.axes.items():
                        d.pairs += 1
                        d.change += abs(r[k]-prev[k])
                        d.seconds += dt/1e9
        previous = (t,r,out) if r["valid"] and include else None
    if cadence.official.count != detail.frames or (detail.training_candidates is not None
            and detail.training_candidates != candidates):
        raise ValueError("Contagens divergentes")
    try:
        status, events = feedback(paths,revision)
    except (OSError,ValueError,KeyError,TypeError):
        status, events = "unavailable", []
    ff = Counter(f'{e["event_type"]}/{e["event_code"]}/{e["event_value"]}' for e in events)
    return stats, dict(name=detail.session_id, revision=revision, technical=detail.technical_status,
        review=detail.semantic_review, eligible=eligible, duration=detail.duration_s,
        frames=detail.frames, valid=valid, excluded=excluded,candidates=candidates,
        eligible_frames=candidates if eligible else 0,
        cadence=cadence.summary(), invalid=invalid, delta=delta.summary_ms(), age=age.summary_ms(),
        feedback=status, events=ff, stats=stats.summary())
