import json
from pathlib import Path
import statistics
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import HTTPException

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from neuropilot.explorer.analytics import Commands, Distribution, summarize
from neuropilot.explorer.analytics_api import Cache, router
from neuropilot.explorer.cadence import Cadence
from neuropilot.explorer.management import Management
from neuropilot.explorer.timeline import reduce_points
from neuropilot.recorder.config import SessionPaths
from neuropilot.recorder.storage import DATASET_SCHEMA, FRAMES_SCHEMA

BASE=2**60+1


def fixture(i,x,valid=True,gap=False):
    frame=dict(session_id="unit",frame_id=i,pts_ns=i*10**7,capture_ns=BASE+i*10**7,
               valid=True,gap_detected=gap,duplicate_frame=i==1,timestamp_regression=False,
               clock_reliable=True,conversion_uncertainty_ns=12,invalid_reason=None)
    row=dict(frame,throttle=x,yaw=0,pitch=0,roll=0,action_id=i,delta_ns=-10,
             action_ns=frame["capture_ns"]-10,control_age_ms=.00001,valid=valid,
             invalid_reason=None if valid else "invalid")
    if not valid:
        row.update(throttle=None,yaw=None,pitch=None,roll=None)
    return frame,row


def write_session(path,values,legacy=False):
    path.mkdir()
    session=SessionPaths(path)
    session.video.write_bytes(b"placeholder")
    session.metadata.write_text(json.dumps(dict(session_id=path.name,schema_version="1.3" if legacy else "1.4",
        session_status="interrupted" if legacy else "completed",eligible_for_training=False)))
    session.quality_report.write_text(json.dumps({"technical_status":"rejected","semantic_review":"pending",
                                                "force_feedback":{"status":"unavailable"}}))
    for filename,schema,items in zip([session.frames,session.dataset],[FRAMES_SCHEMA,DATASET_SCHEMA],zip(*values)):
        defaults={f.name:None if f.nullable else ("unit" if pa.types.is_string(f.type) else
                  False if pa.types.is_boolean(f.type) else 1) for f in schema}
        table=pa.Table.from_pylist([{**defaults,**r,"session_id":path.name} for r in items],schema=schema)
        pq.write_table(table,filename,row_group_size=2)
    return session


class AnalyticsTests(unittest.TestCase):
    def test_statistics_and_merge(self):
        xs=[-1,-.5,-.1,0,.1,.25,1]
        a,b=Distribution("roll"),Distribution("roll")
        for i,x in enumerate(xs):
            (a if i%2 else b).add(x,1,.05,.025)
        a.merge(b)
        result=a.summary()
        self.assertAlmostEqual(result["mean"],statistics.mean(xs))
        self.assertAlmostEqual(result["sd"],statistics.pstdev(xs))
        reference=statistics.quantiles(xs,n=100,method="inclusive")
        for actual,q in zip(result["quantiles"],(1,5,25,50,75,95,99)):
            self.assertAlmostEqual(actual,reference[q-1])
        self.assertEqual(result["center"],3/7)
        self.assertEqual(result["saturated"],2/7)
        self.assertEqual(result["positive"],2/7)
        self.assertAlmostEqual(sum(result["bins"]),1)

    def test_throttle_center_and_simultaneous(self):
        stats=Commands()
        for x in (0,.45,.5,.55,1):
            stats.add(dict(throttle=x,roll=.5,yaw=0,pitch=0),1,.05,.025)
        self.assertEqual(stats.summary()["combinations"],{"roll":.6,"throttle + roll":.4})
        self.assertEqual(stats.summary()["axes"]["throttle"]["center"],.6)
        self.assertIsNone(Commands().summary()["axes"]["yaw"])

    def test_original_extremes_events_and_breaks(self):
        values=[fixture(i,x,valid=i!=6,gap=i==9) for i,x in enumerate((.4,.5,1,.5,0,.6,None,.25,.3,.2))]
        result=reduce_points(values,0,9*10**7,1,[{"feedback_timestamp_ns":BASE+i} for i in (0,1,10**7)])
        ids=[int(p[0]) if p else None for p in result["points"]]
        self.assertEqual(ids,[0,2,4,5,None,7,8,None,9])
        marks=result["markers"][0][0]
        self.assertEqual([marks[k] for k in ("ff","invalid","gap","duplicate","lt13")],[3,1,1,1,9])

    def test_timing_independent_windows(self):
        timing=Cadence()
        times=[0,6,11,43]+list(range(60,1510,17))
        for i,t in enumerate(times):
            f,_=fixture(i,.5)
            timing.add(dict(f,pts_ns=t*10**6))
        d=timing.summary()
        windows=[sum(t-1000<x<=t for x in times) for t in times if t>=1000]
        self.assertEqual(d["official"]["min_local_fps"],min(windows))
        self.assertEqual(d["maximum"],max(windows))
        self.assertEqual(d["degraded"],sum(v<54 for v in windows))
        self.assertEqual(d["presentation"]["lt8"],2)
        self.assertEqual(d["presentation"]["bursts"],1)
        self.assertEqual(d["capture"]["lt8"],0)
        self.assertEqual(d["capture"]["p50_ms"],10)

    def test_weight_by_actual_time(self):
        d=Distribution("throttle")
        d.add(0,10,.05,.025)
        d.add(1,30,.05,.025)
        self.assertEqual(d.summary()["mean"],.75)
        self.assertEqual(d.summary()["quantiles"][3],1)

    def test_bounded_cache(self):
        c=Cache(8)
        c.get("a",lambda:"abc")
        c.get("b",lambda:"def")
        self.assertNotIn("a",c.items)
        self.assertLessEqual(c.size,8)


class SessionTests(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)/"sessions"
        self.root.mkdir()
        self.storage=Management(self.root)
        self.path=write_session(self.root/"unit",[fixture(i,x,i!=2,i==5) for i,x in enumerate((.3,.4,None,.7,.1,.5,.6))])
        self.routes={r.name:r.endpoint for r in router(self.storage).routes}
        self.config=("all","frame",.05,.025)

    def get(self,name="unit",population="all",weighting="frame"):
        return json.loads(self.routes["individual"](name,(population,weighting,.05,.025)).body)

    def test_denominators_gaps_eligibility(self):
        s=self.get()
        self.assertEqual([s[k] for k in ("frames","valid","excluded","candidates","eligible_frames")],[7,6,0,6,0])
        self.assertEqual(s["stats"]["axes"]["throttle"]["pairs"],3)
        self.assertEqual(s["stats"]["missing"],1)
        self.assertEqual(self.get(weighting="time")["stats"]["used"],3)
        self.assertEqual(self.get(population="eligible")["stats"]["used"],0)
        self.assertEqual(self.get(population="candidates")["stats"]["population"],6)

    def test_annotation_read_and_revision(self):
        self.get()
        self.path.annotations.write_text(json.dumps(dict(type="exclusion",session_id="unit",start_ns=BASE,
            end_ns=BASE+10**7,reason="fixture",origin="test",status="confirmed")))
        s=self.get()
        self.assertEqual((s["excluded"],s["candidates"]),(1,5))
        self.assertEqual(s["stats"]["axes"]["roll"]["pairs"],2)

    def test_legacy_interrupt_and_comparison(self):
        write_session(self.root/"older",[fixture(0,.8)],legacy=True)
        self.assertFalse(self.get("older")["eligible"])
        overview=json.loads(self.routes["compare"](["unit","older","unit"],self.config).body)
        self.assertEqual(overview["totals"]["frames"],8)
        self.assertEqual(overview["stats"]["used"],7)
        self.assertAlmostEqual(overview["stats"]["axes"]["throttle"]["mean"],statistics.mean([.3,.4,.7,.1,.5,.6,.8]),6)

    def test_concurrent_move(self):
        def move(*args):
            data=summarize(*args)
            self.path.session_dir.rename(self.root.parent/"trash")
            return data
        with patch("neuropilot.explorer.analytics_api.summarize",side_effect=move):
            with self.assertRaises(HTTPException):
                self.get()
        with self.assertRaises(HTTPException):
            self.get()

    def test_unsafe_session(self):
        with self.assertRaises(HTTPException):
            self.get("../unit")
        (self.path.session_dir/"external").symlink_to(self.root.parent)
        with self.assertRaises(HTTPException):
            self.get()
