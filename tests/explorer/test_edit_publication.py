"""Falhas de persistência e concorrência no renameat2 real, em diretórios temporários."""
import errno
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

try:
    from .test_edit import editing
except ImportError:
    from test_edit import editing


class Publication(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name) / "work"
        self.official = Path(tmp.name) / "sessions" / "flight"
        self.official.mkdir(parents=True)
        (self.official / "version").write_bytes(b"original")
        self.token = "a" * 32

    def test_fsync_after_exchange_preserves_both(self):
        sync = editing._sync
        def full(path):
            if path == self.official.parent:
                raise OSError(errno.EIO, "fsync")
            sync(path)
        with self.assertRaises(editing.PublicationUncertain):
            with editing.staging(self.home, self.token, "flight") as staged:
                (staged / "version").write_bytes(b"edited")
                with patch.object(editing, "_sync", full):
                    editing.exchange(staged, self.official)
        self.assertEqual((staged / "version").read_bytes(), b"original")
        self.assertEqual((self.official / "version").read_bytes(), b"edited")
        # Um caminho oficial reaparecido sem metadados não autoriza remover a reserva.
        self.assertEqual(editing.recover(self.home), 0)
        self.assertTrue((staged / "version").exists())

    def test_partial_deletion_reports_failure_without_touching_publication(self):
        def failed(holder):
            (holder / "flight" / "version").unlink()
            raise OSError(errno.EIO, "unlink")
        with self.assertRaises(editing.CleanupPending):
            with patch.object(editing.shutil, "rmtree", failed):
                with editing.staging(self.home, self.token, "flight") as staged:
                    (staged / "version").write_bytes(b"edited")
                    editing.exchange(staged, self.official)
        self.assertEqual((self.official / "version").read_bytes(), b"edited")

    def test_sigkill_racing_exchange(self):
        staged = self.home / "flight"
        staged.mkdir(parents=True)
        (staged / "version").write_bytes(b"edited")
        for _ in range(12):
            read, write = os.pipe()
            pid = os.fork()
            if not pid:
                try:
                    os.close(read)
                    # O filho alterna diretórios até receber o sinal do outro processo.
                    editing.exchange(staged, self.official)
                    os.write(write, b"1")
                    while True:
                        editing.exchange(staged, self.official)
                finally:
                    os._exit(1)
            os.close(write)
            try:
                self.assertEqual(os.read(read, 1), b"1")
                os.kill(pid, signal.SIGKILL)
            finally:
                os.close(read)
                _, status = os.waitpid(pid, 0)
            self.assertEqual(os.waitstatus_to_exitcode(status), -signal.SIGKILL)
            self.assertEqual({(p / "version").read_bytes() for p in (staged, self.official)},
                             {b"edited", b"original"})
