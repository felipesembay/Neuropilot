"""Edição física destrutiva (schema 1.5). Somente sessões sintéticas, com o validador real."""
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import test_i4d
from test_i4d import MS, Recorded, setUpModule, tearDownModule
from test_i4c import Source, axis_batch, event
from evdev import ecodes
from fastapi.testclient import TestClient
import pyarrow.parquet as pq

from neuropilot.explorer.app import create_app
from neuropilot.recorder import editing, segments as seg, session_guard as guard, validator
from neuropilot.recorder.config import SessionPaths
from neuropilot.recorder.lock import recorder_lock
from neuropilot.recorder.validator import (
    ValidationError, iter_eligible_frames, iter_eligible_segments, validate_session,
)


class MicrosecondSource(Source):
    """PTS do arquivo derivado dos mesmos microssegundos do relógio de origem."""

    def iter_raw_frames(self, paths):
        base = None
        for frame in super().iter_raw_frames(paths):
            base = frame.source_pts_raw if base is None else base
            yield replace(frame, pts_raw=frame.source_pts_raw - base)


def real_session(case, *, duration=6.0, hooks=None):
    """Sessão cujo MP4 e showinfo são verdadeiros: o validador roda sem fonte simulada."""
    # PTS do arquivo = instantes reais da captura, como numa gravação real.
    with patch.object(test_i4d, "DistortedSource", lambda ref, sid, _intervals: MicrosecondSource(ref, sid)):
        case.record(duration=duration, hooks=hooks)
    paths = SessionPaths(case.dir)
    frames = pq.read_table(paths.frames).to_pylist()
    lines = (json.dumps(dict(n=f["frame_id"], pts=f["source_pts_raw"],
                             time_base_num=f["source_time_base_num"],
                             time_base_den=f["source_time_base_den"],
                             checksum=f["raw_checksum"])) + "\n" for f in frames)
    paths.showinfo_raw.write_text("".join(lines))
    paths.recorder_log.write_text("cabeçalho\n" + "".join(
        f"[Parsed_showinfo_0 @ 0x1] color_range:{i}\n" for i in range(len(frames))) + "fim\n")
    deltas = [b["source_pts_raw"] - a["source_pts_raw"] for a, b in zip(frames, frames[1:])]
    times = "N*16000" + "".join(rf"+gte(N\,{i})*{d-16000}"
                                for i, d in enumerate(deltas, 1) if d != 16000)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=160x90:rate=125/2", "-frames:v", str(len(frames)),
                    "-vf", f"settb=1/1000000,setpts={times}", "-fps_mode", "passthrough",
                    "-enc_time_base", "1/1000000", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                    "-bf", "0", "-g", "60", "-video_track_timescale", "1000000",
                    str(paths.video)], check=True)
    meta = json.loads(paths.metadata.read_text())
    meta["video_config"].update(encoder="libx264", preset="veryfast", cq=18, fragmented_mp4=True)
    paths.metadata.write_text(json.dumps(meta))
    case.reseal()
    report = validate_session(case.dir)
    validator.publish_verdict(case.dir, report)
    return report


def table(directory, name):
    return pq.read_table(directory / f"{name}.parquet").to_pylist()


class Sessions(Recorded):
    def setUp(self):
        super().setUp()
        self.root = self.root / "sessions"
        self.root.mkdir()
        self.home = self.root.parent / "work"
        self.home.mkdir()

    def make(self, **kwargs):
        hooks = {**kwargs.pop("hooks", {}), 5: lambda: self.device.push(axis_batch(2000)),
                 20: lambda: self.device.push([event(ecodes.EV_KEY, ecodes.BTN_WEST, 1),
                                               event(ecodes.EV_SYN, ecodes.SYN_REPORT, 0)]),
                 150: lambda: self.device.push(axis_batch(-9000)),
                 260: lambda: self.device.push(axis_batch(12000))}
        report = real_session(self, hooks=hooks, **kwargs)
        self.before = {n: table(self.dir, n) for n in ("frames", "dataset", "actions")}
        return report

    def edit(self, *cuts):
        with guard.session_lock(self.dir), editing.staging(self.home, os.urandom(6).hex(), "t1") as staged:
            return editing.apply(self.dir, list(cuts), staged)

    def check_result(self, kept, segments):
        """kept: ids originais que devem sobrar, na ordem."""
        frames, dataset = table(self.dir, "frames"), table(self.dir, "dataset")
        self.assertEqual([f["frame_id"] for f in frames], list(range(len(kept))))
        self.assertEqual([f["capture_ns"] for f in frames],
                         [self.before["frames"][i]["capture_ns"] for i in kept])
        for row, i in zip(dataset, kept, strict=True):
            old = self.before["dataset"][i]
            for key in editing._SAME_SAMPLE:
                self.assertEqual(row[key], old[key], (i, key))
        video = subprocess.run(["ffprobe", "-v", "error", "-ignore_editlist", "1", "-count_frames",
                                "-count_packets", "-show_entries",
                                "stream=nb_read_frames,nb_read_packets", "-of", "csv=p=0",
                                str(self.dir / "session.mp4")], capture_output=True, text=True).stdout
        self.assertEqual(video.strip().split(","), [str(len(kept))] * 2)
        manifest = seg.load(SessionPaths(self.dir))
        self.assertEqual(len(manifest["segments"]), segments)
        self.assertEqual(len((self.dir / "_showinfo_frames.jsonl").read_text().splitlines()), len(kept))
        self.assertEqual((self.dir / "recorder.log").read_text().count("Parsed_showinfo"), len(kept))
        # Nenhum comando fora dos segmentos além do contexto declarado.
        context = {i for s in manifest["segments"] for i in s["context_action_ids"]}
        for row in table(self.dir, "actions"):
            if row["action_id"] not in context:
                self.assertTrue(any(s["start_ns"] <= row["timestamp_ns"] < s["end_ns"]
                                    for s in manifest["segments"]), row["action_id"])
        journal = [json.loads(x)["action_id"] for x in (self.dir / "actions.jsonl").read_text().splitlines()]
        self.assertEqual(journal, [a["action_id"] for a in table(self.dir, "actions")])
        self.assertEqual(list(iter_eligible_frames(self.dir)), list(range(len(kept))))
        runs = list(iter_eligible_segments(self.dir))
        self.assertEqual([r[0] for r in runs], [s["first"] for s in manifest["segments"]])
        self.assertEqual(list((self.home / "staging").iterdir()), [])
        return manifest


class Edit(Sessions):
    def test_tail_is_lossless_and_reedit_composes(self):
        self.make()
        n = len(self.before["frames"])
        operation, report = self.edit((n - 100, n - 1))
        self.assertEqual(operation["method"], "stream_copy")
        self.assertEqual(report["schema_version"], "1.5")
        manifest = self.check_result(list(range(n - 100)), 1)
        # Contexto de um corte de cauda: só registros anteriores ao primeiro frame.
        actions = {a["action_id"]: a for a in table(self.dir, "actions")}
        for i in manifest["segments"][0]["context_action_ids"]:
            self.assertLess(actions[i]["timestamp_ns"], self.before["frames"][0]["capture_ns"])
        operation, _ = self.edit((0, 49))
        self.assertEqual(operation["method"], "reencode")
        manifest = self.check_result(list(range(50, n - 100)), 1)
        self.assertEqual(manifest["segments"][0]["source_first"], 50)
        self.assertEqual(manifest["original"]["frames"], n)
        self.assertEqual(len(manifest["operations"]), 2)

    def test_middle_and_multiple_cuts(self):
        self.make()
        n = len(self.before["frames"])
        self.edit((130, 189))
        kept = [i for i in range(n) if not 130 <= i <= 189]
        manifest = self.check_result(kept, 2)
        self.assertTrue(manifest["segments"][1]["context_action_ids"])
        second = manifest["segments"][1]
        frames = table(self.dir, "frames")
        # A lacuna do corte não é falha de captura, e o relógio original continua lá.
        self.assertIsNone(frames[second["first"]]["frame_interval_ns"])
        self.assertFalse(frames[second["first"]]["gap_detected"])
        self.assertGreater(frames[second["first"]]["capture_ns"] - frames[second["first"] - 1]["capture_ns"], 550 * MS)
        self.assertLess(frames[second["first"]]["pts_ns"] - frames[second["first"] - 1]["pts_ns"], 20 * MS)
        self.edit((0, 9), (300, 319))
        current = [i for k, i in enumerate(kept) if not (k < 10 or 300 <= k <= 319)]
        self.check_result(current, 3)

    def test_boundary_state_survives_without_events_nearby(self):
        self.make()
        self.edit((0, 199))
        first = table(self.dir, "dataset")[0]
        self.assertTrue(first["valid"])
        self.assertEqual(first["throttle"], self.before["dataset"][200]["throttle"])
        manifest = seg.load(SessionPaths(self.dir))
        context = manifest["segments"][0]["context_action_ids"]
        self.assertTrue(context)
        self.assertEqual(manifest["counts"]["context_actions"], len(context))

    def test_short_segment_is_refused_and_original_kept(self):
        self.make()
        original = validator.build_checksums(self.dir)
        with self.assertRaisesRegex(editing.EditError, "local_cadence_unavailable"):
            self.edit((30, 199))
        self.assertEqual(validator.build_checksums(self.dir), original)
        self.assertFalse((self.dir / "edit_manifest.json").exists())
        self.assertEqual(list((self.home / "staging").iterdir()), [])

    def test_localized_rejection_can_be_trimmed_but_only_by_validation(self):
        report = self.make(duration=7.0, hooks={100: lambda: time.sleep(0.2)})
        self.assertEqual(report["technical_status"], "rejected")
        self.assertEqual(report["structural_reasons"], [])
        self.assertIn("frame_gap_exceeded", report["quality_reasons"])
        with self.assertRaisesRegex(editing.EditError, "validação oficial"):
            self.edit((300, 319))  # não remove a lacuna: nada muda
        operation, recovered = self.edit((0, 100))
        self.assertEqual((recovered["technical_status"], recovered["eligible_for_training"]), ("approved", True))
        manifest = seg.load(SessionPaths(self.dir))
        # Parecer técnico original reprovado permanece preservado integralmente.
        self.assertEqual(manifest["original"]["technical_verdict"]["technical_status"], "rejected")
        self.assertIn("frame_gap_exceeded", manifest["original"]["technical_verdict"]["quality_reasons"])
        self.assertIn("frame_gap_exceeded", manifest["original"]["technical_verdict"]["rejection_reasons"])
        self.assertEqual(manifest["original"]["technical_verdict"]["frames" if "frames" in manifest["original"]["technical_verdict"] else "metrics"]["frames"]["total"], len(self.before["frames"]))
        self.assertTrue(manifest["operations"][0]["recovery"]["from_rejected"])
        self.assertEqual(manifest["result"]["technical_status"], "approved")
        self.assertTrue(manifest["result"]["eligible_for_training"])
        self.assertEqual(manifest["semantic_approval"]["status"], "approved")
        # Reedição não sobrescreve a proveniência nem o parecer técnico original.
        original_snapshot = json.loads(json.dumps(manifest["original"]))
        self.edit((0, 9))
        re_manifest = seg.load(SessionPaths(self.dir))
        self.assertEqual(re_manifest["original"], original_snapshot)
        self.assertEqual(len(re_manifest["operations"]), 2)
        self.assertEqual(re_manifest["reencodes"]["count"], 2)
        self.assertIsNone(re_manifest["operations"][1]["recovery"])

    def test_provenance_preserved_across_reedits_without_parquet_schema_change(self):
        original_report = self.make()
        n = len(self.before["frames"])
        orig_checksums = validator.build_checksums(self.dir)
        op1, rep1 = self.edit((n - 100, n - 1))
        m1 = seg.load(SessionPaths(self.dir))
        self.assertEqual(m1["original"]["session_id"], "t1")
        self.assertEqual(m1["original"]["checksums"], orig_checksums)
        self.assertEqual(m1["original"]["technical_verdict"]["technical_status"], "approved")
        self.assertEqual(m1["original"]["technical_verdict"]["metrics"]["frames"]["total"], n)
        self.assertEqual(m1["operations"][0]["removed_intervals"][0]["source_first"], n - 100)
        self.assertEqual(m1["operations"][0]["removed_intervals"][0]["source_last"], n - 1)
        self.assertEqual(m1["operations"][0]["kept_intervals"][0]["source_first"], 0)
        self.assertEqual(m1["operations"][0]["kept_intervals"][0]["source_last"], n - 101)
        self.assertEqual(m1["reencodes"]["count"], 0)
        self.assertEqual(m1["result"]["metrics"]["frames"]["total"], n - 100)
        self.assertEqual(m1["semantic_approval"]["status"], "approved")
        self.assertEqual(rep1["edit"]["original_technical_status"], "approved")
        # Reedição com recodificação preserva proveniência inicial e acumula histórico.
        op2, _ = self.edit((130, 159))
        m2 = seg.load(SessionPaths(self.dir))
        self.assertEqual(m2["original"], m1["original"])
        self.assertEqual(len(m2["operations"]), 2)
        self.assertEqual(m2["operations"][1]["previous_checksums"], m1["checksums"])
        self.assertEqual(m2["operations"][1]["removed_intervals"][0]["source_first"], 130)
        self.assertEqual(m2["operations"][1]["removed_intervals"][0]["source_last"], 159)
        self.assertEqual(m2["reencodes"]["count"], 1)
        # Schemas Parquet permanecem intactos (sem colunas extras).
        from neuropilot.recorder.storage import ACTIONS_SCHEMA, DATASET_SCHEMA, FRAMES_SCHEMA
        self.assertTrue(pq.read_schema(self.dir / "frames.parquet").equals(FRAMES_SCHEMA))
        self.assertTrue(pq.read_schema(self.dir / "actions.parquet").equals(ACTIONS_SCHEMA))
        self.assertTrue(pq.read_schema(self.dir / "dataset.parquet").equals(DATASET_SCHEMA))
        self.assertEqual(original_report["technical_status"], "approved")

    def test_conditional_recovery_prohibits_non_localized_and_integrity_failures(self):
        base = self.make()
        blocked_cases = [
            ("structural", lambda r: r["structural_reasons"].append("video_frames_mismatch")),
            ("terminal", lambda r: r.update(terminal_rejection={"reasons": ["checksum_mismatch"]})),
            ("causality", lambda r: r["synchronization"].update(future_action_violations=1)),
            ("image_cmd_inconsistency", lambda r: r["quality_reasons"].append("invalid_frame_ratio_exceeded")),
            ("integrity_loss", lambda r: r["synchronization"].update(unrecoverable_integrity_loss=True)),
            ("control_event_loss", lambda r: r["controller"]["recorder_evidence"].update(syn_dropped_count=1)),
            ("snapshot_frequency", lambda r: r["quality_reasons"].append("snapshot_frequency_below_minimum")),
            ("snapshot_jitter", lambda r: r["quality_reasons"].append("snapshot_jitter_p95_exceeded")),
            ("missed_deadlines", lambda r: r["quality_reasons"].append("missed_deadlines_exceeded")),
            ("clock_unreliable", lambda r: r["quality_reasons"].append("clock_unreliable: jump")),
            ("clock_summary_bad", lambda r: r["synchronization"]["clock_conversion"].update(reliable=False)),
            ("timestamp_regression", lambda r: r["quality_reasons"].append("frame_timestamp_regression")),
            ("zero_interval", lambda r: r["quality_reasons"].append("zero_frame_interval")),
            ("latency_p95", lambda r: r["quality_reasons"].append("event_latency_p95_exceeded")),
            ("latency_unavailable", lambda r: r["quality_reasons"].append("event_latency_unavailable")),
            ("unlocalizable_unknown", lambda r: r["quality_reasons"].append("limits_not_evaluated")),
            ("rejected_with_invalid_samples", lambda r: (r.update(technical_status="rejected"),
                                                         r["quality_reasons"].append("frame_gap_exceeded"),
                                                         r["synchronization"].update(invalid_samples=2))),
        ]
        for label, mutate in blocked_cases:
            with self.subTest(case=label):
                fake = json.loads(json.dumps(base))
                mutate(fake)
                with self.assertRaises(editing.EditError):
                    editing.check_editable(fake)
        # Reprovação de FPS sem nenhuma falha localizável nos frames é recusada.
        fake_unlocalized = json.loads(json.dumps(base))
        fake_unlocalized["technical_status"] = "rejected"
        fake_unlocalized["quality_reasons"] = ["effective_fps_below_minimum"]
        with self.assertRaisesRegex(editing.EditError, "localização"):
            editing._prove_localized_recovery(
                self.before["frames"], None, fake_unlocalized, list(range(100, len(self.before["frames"]))))

    def test_corrupted_session_is_not_editable(self):
        self.make()
        with (self.dir / "actions.jsonl").open("a") as handle:
            handle.write("{}\n")
        with self.assertRaisesRegex(editing.EditError, "reconstrução"):
            self.edit((0, 99))

    def test_tampered_manifest_or_artifact_blocks_training(self):
        self.make()
        self.edit((130, 189))
        for name in ("edit_manifest.json", "session.mp4", "actions.parquet", "dataset.parquet"):
            path = self.dir / name
            old = path.read_bytes()
            path.write_bytes(old + b" ")
            with self.subTest(name=name), self.assertRaises(ValidationError):
                list(iter_eligible_frames(self.dir))
            path.write_bytes(old)
        self.assertTrue(list(iter_eligible_frames(self.dir)))

    def test_failures_leave_old_or_new_never_partial(self):
        self.make()
        n = len(self.before["frames"])
        original = validator.build_checksums(self.dir)
        for point in ("cut_video", "_write", "publish_verdict", "exchange"):
            with self.subTest(point=point), patch.object(editing, point, side_effect=OSError("ENOSPC")):
                with self.assertRaises(OSError):
                    self.edit((130, 189))
                self.assertEqual(validator.build_checksums(self.dir), original)
                self.assertEqual(list((self.home / "staging").iterdir()), [])
        for point, edited in (("build", False), ("exchange", False), ("after_exchange", True)):
            with self.subTest(kill=point):
                pid = os.fork()
                if not pid:
                    try:
                        kill = lambda *a, **k: os.kill(os.getpid(), signal.SIGKILL)
                        if point == "after_exchange":
                            swap = editing.exchange
                            editing.exchange = lambda *a: (swap(*a), kill())
                        else:
                            setattr(editing, point, kill)
                        self.edit((n - 100, n - 1))
                    finally:
                        os._exit(1)
                self.assertTrue(os.WIFSIGNALED(os.waitpid(pid, 0)[1]))
                self.assertEqual((self.dir / "edit_manifest.json").exists(), edited)
                self.assertTrue(list((self.home / "staging").iterdir()))
                self.assertEqual(editing.recover(self.home), 1)
                self.assertEqual(list((self.home / "staging").iterdir()), [])
                report = validate_session(self.dir)
                self.assertEqual(report["technical_status"], "approved")
                self.assertEqual(report["frames"]["total"], n - 100 if edited else n)


class Api(Sessions):
    """Contrato HTTP da confirmação definitiva, sobre o validador real."""

    def setUp(self):
        super().setUp()
        lock = patch.dict(os.environ, {"NEUROPILOT_RECORDER_LOCK": str(self.home / "recorder.lock")})
        lock.start()
        self.addCleanup(lock.stop)
        self.home = self.root.parent / f".{self.root.name}-explorer"
        self.make()
        validator.publish_verdict(self.dir, validate_session(self.dir))
        self.client = TestClient(create_app(self.root), base_url="http://127.0.0.1:8765")
        token = self.client.get("/api/v1/csrf").json()["token"]
        self.headers = {"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": token}
        self.base = "/api/v1/sessions/t1/curation"

    def etag(self):
        response = self.client.get(self.base)
        self.assertEqual(response.status_code, 200, response.text)
        return {**self.headers, "If-Match": response.headers["ETag"]}

    def post(self, path, body, headers=None):
        return self.client.post(self.base + path, json=body, headers=headers or self.etag())

    def wait(self, response):
        self.assertEqual(response.status_code, 202, response.text)
        job = response.json()["id"]
        for _ in range(600):
            state = self.client.get(f"{self.base}/jobs/{job}").json()
            if state["done"]:
                return state
            time.sleep(0.1)
        self.fail("operação não terminou")

    def test_preview_apply_and_reopen(self):
        total = len(self.before["frames"])
        edit = {"intervals": [dict(first=total - 100, last=total - 1, reason="fim")]}
        stale = self.etag()
        effect = self.post("/effect", edit).json()
        self.assertEqual((effect["frames"], effect["kept"], effect["reencode"]), (100, total - 100, False))
        self.assertGreater(effect["estimated_bytes"], 0)
        self.assertGreater(effect["actions"], 0)
        self.assertEqual(self.post("/apply", {"confirm": False, "edit": edit}).status_code, 422)
        self.assertEqual(len(table(self.dir, "frames")), total)
        state = self.wait(self.post("/apply", {"confirm": True, "edit": edit}))
        self.assertEqual((state["ok"], state["removed"], state["eligible"]), (True, 100, True), state)
        document = self.client.get(self.base)
        self.assertEqual(document.status_code, 200, document.text)
        data = document.json()
        self.assertEqual((data["kept"], data["intervals"], data["approved"], data["eligible"], data["recovery"]),
                         (total - 100, [], True, True, False))
        replay = self.client.get("/api/v1/sessions/t1/replay/manifest")
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertEqual(self.client.get("/api/v1/sessions/t1").json()["eligible_for_training"], True)
        self.assertEqual(self.post("/apply", {"confirm": True, "edit": edit}, stale).status_code, 412)
        log = (self.home / "audit.jsonl").read_text()
        self.assertIn('"removed_frames": 100', log)
        self.assertNotIn('"capture_ns"', log)
        self.assertEqual(list((self.home / "staging").iterdir()), [])
        # Cancelada/sem cortes: a confirmação é só a aprovação oficial.
        self.assertTrue(self.wait(self.post("/apply", {"confirm": True, "edit": {"intervals": []}}))["ok"])

    def test_temporal_consumers_do_not_cross_cuts(self):
        total = len(self.before["frames"])
        edit = {"intervals": [dict(first=200, last=259, reason="meio")]}
        self.assertTrue(self.wait(self.post("/apply", {"confirm": True, "edit": edit}))["ok"])
        revision = self.client.get("/api/v1/sessions/t1/replay/manifest").json()["revision"]
        chart = self.client.get("/api/v1/sessions/t1/timeline", params=dict(
            revision=revision, start=0, end=total - 61, width=800)).json()
        cuts = [m for m in chart["markers"].values() if "cut" in m[0]]
        self.assertEqual([m[1]["cut"] for m in cuts], ["200"])
        self.assertIn(None, chart["points"])
        cadence = self.client.get("/api/v1/sessions/t1/cadence")
        self.assertEqual(cadence.status_code, 200, cadence.text)
        # O salto de ~0,6 s entre os segmentos não é intervalo de captura.
        self.assertEqual(cadence.json()["capture"]["gt100"], 0)
        analytics = self.client.get("/api/v1/sessions/t1/analytics", params=dict(weighting="time"))
        self.assertEqual(analytics.status_code, 200, analytics.text)
        self.assertEqual(analytics.json()["frames"], total - 60)

    def test_readers_and_trash_during_exchange(self):
        from threading import Event
        entered, release = Event(), Event()
        exchange = editing.exchange

        def hold(staged, official):
            exchange(staged, official)
            entered.set()
            if not release.wait(20):
                raise RuntimeError("timeout")

        base = "/api/v1/sessions/t1"
        rev = self.client.get(base + "/replay/manifest").json()["revision"]
        old_total = len(self.before["frames"])
        edit = {"intervals": [dict(first=old_total-100, last=old_total-1, reason="fim")]}
        with patch.object(editing, "exchange", hold):
            response = self.post("/apply", {"confirm": True, "edit": edit})
            try:
                self.assertTrue(entered.wait(45))
                blocked = subprocess.run([sys.executable, "-B", str(ROOT/"scripts/record_session.py"),
                                          "validate", str(self.dir)], capture_output=True, timeout=10)
                self.assertEqual(blocked.returncode, 1)
                self.assertIn("em uso", blocked.stderr.decode())
                with self.assertRaises(ValidationError):
                    next(iter_eligible_frames(self.dir))
                preview = self.client.post("/api/v1/management/preview", headers=self.headers,
                                           json=dict(name="t1", action="discard")).json()
                confirm = {key: preview[key] for key in ("name", "action", "token")}
                self.assertEqual(self.client.post("/api/v1/management/confirm", headers=self.headers,
                                                  json=confirm).status_code, 409)
                stale = self.client.get(base + "/replay/video", params=dict(revision=rev))
                self.assertEqual(stale.status_code, 409)
                self.assertEqual(self.client.get(base + "/analytics").status_code, 409)
            finally:
                release.set()
            self.assertTrue(self.wait(response)["ok"])
        analytics = self.client.get(base + "/analytics")
        self.assertEqual(analytics.status_code, 200)
        self.assertEqual(analytics.json()["frames"], old_total - 100)

    def test_refusals_change_nothing(self):
        original = validator.build_checksums(self.dir)
        short = {"intervals": [dict(first=30, last=199, reason="curto")]}
        state = self.wait(self.post("/apply", {"confirm": True, "edit": short}))
        self.assertFalse(state["ok"])
        self.assertIn("Nada foi alterado", state["phase"])
        self.assertEqual(validator.build_checksums(self.dir), original)
        self.assertEqual(self.client.get(self.base).json()["eligible"], False)
        pending = {"intervals": [dict(first=0, last=9, reason="dúvida", status="candidate")]}
        self.assertEqual(self.post("/apply", {"confirm": True, "edit": pending}).status_code, 422)
        cut = {"intervals": [dict(first=0, last=99, reason="início")]}
        headers = self.etag()
        with recorder_lock("outra"):
            response = self.post("/apply", {"confirm": True, "edit": cut}, headers)
            self.assertEqual(response.status_code, 409, response.text)
        with guard.session_lock(self.dir):
            self.assertEqual(self.post("/apply", {"confirm": True, "edit": cut}, headers).status_code, 409)
        self.assertEqual(validator.build_checksums(self.dir), original)
