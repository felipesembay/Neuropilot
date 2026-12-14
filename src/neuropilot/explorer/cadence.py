"""Cadência oficial do recorder e diagnósticos descritivos independentes."""
from collections import Counter, deque
from types import SimpleNamespace

from neuropilot.recorder.stats import FrameTiming, NsHistogram

COLUMNS = ["session_id", "frame_id", "pts_ns", "capture_ns", "valid", "gap_detected",
           "timestamp_regression", "duplicate_frame", "clock_reliable", "conversion_uncertainty_ns",
           "invalid_reason"]


class Intervals:
    def __init__(self):
        self.hist = NsHistogram()
        self.counts = Counter()
        self.run = 0

    def add(self, delta):
        self.hist.add(delta)
        for label, match in (("lt8", 0 < delta < 8_000_000), ("lt13", 0 < delta < 13_000_000),
                             ("gt20", delta > 20_000_000), ("gt25", delta > 25_000_000),
                             ("gt100", delta > 100_000_000), ("nonpositive", delta <= 0)):
            self.counts[label] += int(match)
        self.run = self.run + 1 if 0 < delta < 13_000_000 else 0
        self.counts["bursts"] += int(self.run == 2)
        self.counts["longest_burst"] = max(self.counts["longest_burst"], self.run if self.run >= 2 else 0)

    def summary(self):
        return {**self.hist.summary_ms(), **self.counts}


class Cadence:
    def __init__(self, boundaries=frozenset()):
        self.boundaries = boundaries  # inícios de segmento após um corte
        self.official = FrameTiming(60)
        self.presentation = Intervals()
        self.capture = Intervals()
        self.previous = None
        self.window = deque(maxlen=1000)
        self.maximum = None
        self.degraded = 0
        self.broken = False

    def add(self, frame):
        self.official.add(SimpleNamespace(**frame))
        now = frame["pts_ns"]
        if self.previous is not None and frame["frame_id"] not in self.boundaries:
            dt = now - self.previous["pts_ns"]
            self.presentation.add(dt)
            self.capture.add(frame["capture_ns"] - self.previous["capture_ns"])
            self.broken |= dt <= 0
        self.previous = frame
        if self.broken:
            return
        self.window.append(now)
        while self.window[0] <= now - 10**9:
            self.window.popleft()
        if now - self.official.first_ns >= 10**9:
            self.maximum = max(self.maximum or 0, len(self.window))
            self.degraded += len(self.window) < 54

    def summary(self):
        return dict(official=self.official.summary(), presentation=self.presentation.summary(),
                    capture=self.capture.summary(), maximum=self.maximum, degraded=self.degraded)
