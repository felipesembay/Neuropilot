from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from fastapi import HTTPException
from neuropilot.explorer.replay import sample, samples, AXES
from neuropilot.explorer.replay_api import resolve
from neuropilot.explorer.management import Management


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(session_id="s",frame_id=1,pts_ns=123,capture_ns=2**60+1,
                          valid=True,clock_reliable=True,invalid_reason=None)
        self.data = dict(self.frame,action_ns=2**60,action_id=3,delta_ns=-1,control_age_ms=0.000001,
                         throttle=0.5,yaw=0,pitch=-1,roll=1)

    def test_transport(self):
        row = sample(self.frame,self.data)
        self.assertEqual(row["capture_ns"],str(2**60+1))
        self.assertEqual(row["delta_ns"],"-1")
        self.assertEqual(row["yaw"],0)
        self.assertTrue(row["valid"])

    def test_future_invalid_missing(self):
        for changes in (dict(action_ns=2**60+2,delta_ns=1),dict(valid=False),
                        dict(yaw=None),dict(pitch=1.5),dict(delta_ns=0)):
            result=sample(self.frame,dict(self.data,**changes))
            self.assertFalse(result["valid"])
            self.assertTrue(all(result[k] is None for k in AXES))

    def test_mismatched(self):
        for key in ("session_id","frame_id","capture_ns","pts_ns"):
            with self.assertRaises(ValueError):
                sample(self.frame,{**self.data,key:0})

    def test_paths_and_revision(self):
        with TemporaryDirectory() as t:
            root=Path(t)
            store=Management(root)
            d=root/"s"
            d.mkdir()
            (d/"metadata.json").write_text('{"session_id":"s","session_status":"rejected"}')
            video=d/"session.mp4"
            video.write_bytes(b"x")
            _,rev=resolve(store,"s")
            video.write_bytes(b"xx")
            with self.assertRaises(HTTPException):
                resolve(store,"s",rev)
            (d/"link").symlink_to(root)
            for name in ("s","../s","/tmp","."):
                with self.assertRaises(HTTPException):
                    resolve(store,name)

    @patch("neuropilot.explorer.replay.index",return_value=([0,1],None))
    @patch("neuropilot.explorer.replay.feedback")
    @patch("neuropilot.explorer.replay.rows")
    def test_feedback_interval(self,rows,feedback,index):
        from neuropilot.recorder.config import SessionPaths
        t=self.frame["capture_ns"]
        rows.side_effect=[[self.frame,dict(self.frame,capture_ns=t+10)],[self.data]]
        feedback.return_value=("captured_events",[dict(feedback_timestamp_ns=t+i) for i in (-1,0,9,10)])
        events=samples(SessionPaths(Path("s")),"r",0,1)["rows"][0]["events"]
        self.assertEqual([r["feedback_timestamp_ns"] for r in events],[str(t),str(t+9)])


class RealReplayTests(unittest.TestCase):
    def test_published_samples(self):
        import pyarrow.parquet as pq
        from neuropilot.recorder.config import SessionPaths
        from neuropilot.explorer.replay import index
        from neuropilot.explorer.contracts import ReplayPage
        root=Path(__file__).resolve().parents[2]/"data/sessions"
        checked=0
        for name in ("demo_001_warehouse","demo_002_freestyle","i5_e_interrupt"):
            if not (root/name).is_dir():
                continue
            paths,rev=resolve(Management(root),name)
            pts,_=index(paths,rev)
            expected=pq.read_table(paths.dataset,columns=[
                "frame_id","pts_ns","capture_ns","action_id","action_ns","valid",*AXES])
            self.assertEqual(len(pts),len(expected))
            events=[]
            for start in range(0,len(pts),512):
                page=samples(paths,rev,start,512)
                ReplayPage.model_validate(page)
                for i,(row,ref) in enumerate(zip(page["rows"],expected.slice(start,512).to_pylist(),strict=True),start):
                    self.assertEqual(i,ref["frame_id"])
                    self.assertEqual(pts[i],ref["pts_ns"])
                    for field,value in ref.items():
                        self.assertEqual(row[field],str(value) if value is not None and field.endswith(("_id","_ns")) else value)
                    if row["valid"]:
                        self.assertLessEqual(ref["action_ns"],ref["capture_ns"])
                    for event in row["events"]:
                        t=int(event["feedback_timestamp_ns"])
                        self.assertGreaterEqual(t,ref["capture_ns"])
                        if i+1<len(pts):
                            self.assertLess(t,expected["capture_ns"][i+1].as_py())
                        events.append(t)
            if page["feedback"]=="captured_events":
                raw=pq.read_table(paths.feedback,columns=["feedback_timestamp_ns"])
                self.assertEqual(sorted(events),sorted(t for t in raw.column(0).to_pylist()
                    if expected["capture_ns"][0].as_py()<=t<=expected["capture_ns"][-1].as_py()))
            checked+=len(pts)
        if not checked:
            self.skipTest("Acervo de referência indisponível")


class ReplayFailures(unittest.TestCase):
    @patch("neuropilot.explorer.replay.subprocess.run")
    def test_ambiguous_origin_and_repeated_pts(self, run):
        from neuropilot.explorer.replay import index
        from neuropilot.recorder.config import SessionPaths
        with TemporaryDirectory() as temp:
            paths = SessionPaths(Path(temp))
            paths.video.write_bytes(b"fixture")
            run.return_value.stdout = '{"frames":[{"pts":0}],"streams":[{"width":10,"height":10,"time_base":"1/1000000","start_pts":1}],"format":{"start_time":"0"}}'
            with self.assertRaisesRegex(ValueError,"origem"):
                index(paths, "offset")
            run.return_value.stdout = run.return_value.stdout.replace('pts":1','pts":0')
            row = dict(session_id=paths.session_dir.name,frame_id=0,pts_ns=0,pts_raw=0,
                       pts_time_base_num=1,pts_time_base_den=1_000_000)
            with patch("neuropilot.explorer.replay.rows",return_value=[row,dict(row,frame_id=1)]):
                with self.assertRaisesRegex(ValueError,"ambíguo"):
                    index(paths, "duplicate")

    def test_unavailable_feedback(self):
        from neuropilot.explorer.replay import feedback
        from neuropilot.recorder.config import SessionPaths
        with TemporaryDirectory() as temp:
            paths = SessionPaths(Path(temp))
            paths.quality_report.write_text('{"force_feedback":{"status":"unavailable"}}')
            self.assertEqual(feedback(paths,"a"),("unavailable",[]))
            paths.quality_report.write_text('{"force_feedback":{"status":"available_no_events","events_observed":0}}')
            with patch("neuropilot.explorer.replay.rows",return_value=[]):
                self.assertEqual(feedback(paths,"b"),("available_no_events",[]))
