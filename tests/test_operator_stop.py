"""Parada normal pelo operador (SIGUSR1): sinais reais sobre a sessão com dispositivos falsos."""

import os
import signal
import threading
import unittest
from unittest import mock

try:
    from tests import test_i4c as base
except ImportError:
    import test_i4c as base

from neuropilot.recorder import cli
from neuropilot.recorder.lock import LOCK_ENV
from neuropilot.recorder.session import SessionState


class OperatorStopTest(base.SessionTestCase):
    def record(self, *signals, after=1.5, **kwargs):
        """Executa `record` sem duração e envia os sinais ao próprio processo."""
        session = self.session(config=self.config(duration=None), **kwargs)
        outcomes, run = [], session.run

        def spy():
            timers = [threading.Timer(after + 0.01 * i, os.kill, (os.getpid(), signum))
                      for i, signum in enumerate(signals)]
            for timer in timers:
                timer.start()
                self.addCleanup(timer.cancel)
            outcomes.append(run())
            return outcomes[0]

        session.run = spy
        previous = signal.getsignal(signal.SIGUSR1)
        self.addCleanup(signal.signal, signal.SIGUSR1, previous)
        with mock.patch.object(cli, "RecordingSession", lambda *_: session), \
                mock.patch.dict(os.environ, {LOCK_ENV: str(self.root / "lock")}):
            code = cli.main(["record", "--name", "t1", "--countdown", "0",
                             "--region", "0,0,64,64", "--output-dir", str(self.root)])
        return code, outcomes[0]

    def test_repeated_operator_stop_completes_and_validates(self):
        code, outcome = self.record(
            signal.SIGUSR1, signal.SIGUSR1, signal.SIGUSR1,
            capture={"hooks": {5: lambda: self.device.push(base.axis_batch(2000))}})
        self.assertEqual((code, outcome.stop_reason), (0, "operator_stop"))
        self.assert_outcome(outcome, SessionState.COMPLETED, "semantic_review_pending")
        self.assertEqual(outcome.rejection_reasons, ("semantic_review_pending",))
        self.assertEqual(self.json("capture_evidence.json")["interruptions"], [])
        self.assertEqual(self.json("quality_report.json")["technical_status"], "approved")
        # Repetição depois do fim é ignorada, não mata o processo.
        os.kill(os.getpid(), signal.SIGUSR1)

    def test_sigint_still_interrupts_even_with_operator_stop(self):
        for signals in ((signal.SIGINT,), (signal.SIGINT, signal.SIGUSR1)):
            with self.subTest(signals):
                self.setUp()
                code, outcome = self.record(*signals)
                self.assertEqual((code, outcome.stop_reason), (5, "signal"))
                self.assert_outcome(outcome, SessionState.INTERRUPTED, "interrupted_by_sigint")

    def test_operator_stop_does_not_hide_capture_failure(self):
        class Dead(base.Capture):
            running = False

        def factory(paths):
            self.captures.append(Dead(paths))
            return self.captures[-1]

        session = self.session(config=self.config(duration=None), capture_factory=factory)
        session.request_operator_stop()
        outcome = session.run()
        self.assertEqual(outcome.stop_reason, "video_failure")
        self.assert_outcome(outcome, SessionState.FAILED, "video_capture_exited")

    def test_operator_stop_without_enough_evidence_is_not_approved(self):
        session = self.session(config=self.config(duration=None))
        session.request_operator_stop()  # encerra no primeiro frame
        outcome = session.run()
        self.assertEqual(outcome.stop_reason, "operator_stop")
        self.assertNotEqual(outcome.rejection_reasons, ("semantic_review_pending",))
        self.assertFalse(self.json("metadata.json")["eligible_for_training"])


if __name__ == "__main__":
    unittest.main()
