from collections import OrderedDict
from contextlib import ExitStack
import logging
import os
import secrets
from threading import Thread, Lock

from fastapi import HTTPException

from neuropilot.recorder import editing, session_guard as guard
from neuropilot.recorder.lock import RecorderBusy, recorder_lock
from .curation_store import transact
from .management import audit, directory


class Jobs:
    def __init__(self, storage):
        self.storage = storage
        self.history = OrderedDict()
        self.lock = Lock()

    def find(self, name, job_id=None):
        with self.lock:
            for job in reversed(self.history.values()):
                if job["name"] == name and (job["id"] == job_id if job_id else not job["done"]):
                    return job.copy()
        return None

    def start(self, stack: ExitStack, doc, items, action, fd, revision):
        stack.enter_context(guard.validation_slot(doc.paths.session_dir))
        path = doc.paths.session_dir
        recovery = guard.incomplete(path)
        if recovery and action != "revalidate":
            raise HTTPException(409, "Recupere a operação interrompida antes de editar.")
        home = self.storage.home
        directory(home)
        log = os.open(home / "audit.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND |
                      os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        stack.callback(os.close, log)
        guard.stamp(home / "audit.jsonl")
        if action == "apply":
            # Impede gravação concorrente: a recodificação disputa a GPU com a captura.
            stack.enter_context(recorder_lock(f"edição de {doc.name}"))
        token = secrets.token_hex(16)
        operation = dict(operation_id=token, name=doc.name, action=action, revision=revision)
        audit(log, operation, "started")
        if action != "apply":
            # A edição física não marca a sessão: ela monta outra e troca os diretórios.
            guard.begin(path, fd, guard.CURATION)
        job = dict(id=token, name=doc.name, phase="Iniciando", done=False)
        with self.lock:
            self.history[token] = job
            while len(self.history) > 128:
                self.history.popitem(last=False)

        def phase(message):
            with self.lock:
                job["phase"] = message

        resources = stack.pop_all()

        def cut():
            confirmed = [(doc.bounds(i), i.reason) for i in items if i.status == "confirmed"]
            cuts = [bounds for bounds, _ in confirmed]
            cut_reasons = {bounds: reason for bounds, reason in confirmed}
            with editing.staging(home, token, doc.name) as staged:
                done, report = editing.apply(path, cuts, staged, phase, reasons=cut_reasons)
            sizes = dict(removed_frames=done["removed_frames"], removed_actions=done["removed_actions"],
                         video_bytes_before=done["video_bytes_before"],
                         video_bytes_after=done["video_bytes_after"], method=done["method"],
                         previous_video_sha256=done["previous_video_sha256"])
            audit(log, dict(operation, **sizes), "completed")
            return dict(phase="Edição publicada; trechos removidos definitivamente", ok=True,
                        removed=done["removed_frames"], reasons=report["rejection_reasons"],
                        eligible=report["eligible_for_training"])

        def run():
            result = dict(phase="Falha na operação. Confira a sessão e revalide.", ok=False)
            try:
                with resources:
                    if action == "apply":
                        try:
                            result = cut()
                        except (editing.PublicationUncertain, editing.CleanupPending) as exc:
                            result["phase"] = str(exc)
                            audit(log, operation, "recovery_pending")
                        except editing.EditError as exc:
                            audit(log, operation, "refused")
                            result["phase"] = f"Nada foi alterado. {exc}"
                        except Exception:
                            audit(log, operation, "failed")
                            raise
                        return
                    try:
                        report = transact(doc, items, action, recovery, fd, phase)
                    except Exception:
                        audit(log, operation, "failed")
                        raise
                    audit(log, operation, "completed")
                    if guard.stamp(path / guard.VALIDATION) is not None:
                        guard.finish(fd, guard.VALIDATION)
                    guard.finish(fd, guard.CURATION)
                    result = dict(phase="Parecer publicado", ok=True,
                                  reasons=report["rejection_reasons"],
                                  eligible=report["eligible_for_training"])
            except Exception:
                logging.exception("Curadoria %s", token)
            finally:
                with self.lock:
                    job.update(result, done=True)

        try:
            Thread(target=run, name="curation").start()
        except Exception:
            resources.close()
            with self.lock:
                job.update(done=True, ok=False, phase="Falha ao iniciar")
            raise
        return {"id": token}
