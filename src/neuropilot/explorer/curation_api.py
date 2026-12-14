from contextlib import ExitStack, contextmanager

from fastapi import APIRouter, Header, HTTPException, Response

from neuropilot.recorder import editing, session_guard as guard
from neuropilot.recorder.lock import RecorderBusy, busy
from .catalog import SESSION_ID, lookup
from .curation import Apply, Approval, Document, Edit, Strict, require
from .curation_jobs import Jobs
from .replay_api import ERRORS, resolve


def register(api, writes, storage):
    jobs = Jobs(storage)
    read = APIRouter(prefix="/api/v1")
    base = "/sessions/{name}/curation"

    @contextmanager
    def opened(name, expected=None, write=False):
        if not SESSION_ID.fullmatch(name):
            raise HTTPException(404)
        storage.check_roots()
        with ExitStack() as stack:
            try:
                fd = stack.enter_context(guard.session_lock(storage.root / name, read=not write))
                paths, rev = resolve(storage, name)
                if expected is not None and expected != f'"{rev}"':
                    raise HTTPException(412, "Revisão desatualizada. Recarregue a sessão.")
                doc = Document(paths)
                resolve(storage, name, rev)
                yield stack, fd, doc, rev
            except guard.Busy as exc:
                raise HTTPException(409, str(exc)) from exc
            except RecorderBusy as exc:
                raise HTTPException(409, str(exc)) from exc
            except FileNotFoundError:
                raise HTTPException(404)
            except ERRORS as exc:
                raise HTTPException(409, "Sessão indisponível ou inconsistente.") from exc

    @read.get(base)
    def document(name: str, response: Response):
        if job := jobs.find(name):
            return {"job": job}
        with opened(name) as (_, _, doc, rev):
            detail = lookup(storage.root, name)
            if not detail:
                raise HTTPException(409, "Sessão indisponível")
            summary = doc.summary(doc.notes.exclusions)
            recovery = guard.incomplete(doc.paths.session_dir)
            semantic = doc.report.get("semantic") or {}
            approved = (detail.eligible_for_training and doc.notes.review_status == "approved"
                        and doc.notes.approved_digest == semantic.get("content_digest"))
            resolve(storage, name, rev)
            response.headers["ETag"] = f'"{rev}"'
            return dict(summary, detail=detail, revision=rev, recovery=recovery, approved=approved,
                        technical=detail.technical_status, eligible=detail.eligible_for_training,
                        reasons=detail.rejection_reasons)

    @read.get(base + "/jobs/{job_id}")
    def status(name: str, job_id: str):
        job = jobs.find(name, job_id)
        if not job:
            raise HTTPException(404, "Operação indisponível. Confira a revisão atual.")
        return job

    @writes.post(base + "/preview")
    def preview(name: str, edit: Edit, if_match: str = Header()):
        with opened(name, if_match) as (_, _, doc, rev):
            result = doc.summary(doc.convert(edit))
            resolve(storage, name, rev)
            return result

    def cuts_of(doc, items):
        require(not any(i.status == "candidate" for i in items),
                "Resolva os intervalos pendentes antes de confirmar.")
        cuts = [doc.bounds(i) for i in items if i.status == "confirmed"]
        require(all(a <= b for a, b in cuts), "Intervalo preexistente sem frame.")
        return cuts

    @writes.post(base + "/effect")
    def effect(name: str, edit: Edit, if_match: str = Header()):
        """Prévia do que a confirmação definitiva apagaria."""
        with opened(name, if_match) as (_, _, doc, rev):
            cuts = cuts_of(doc, doc.convert(edit))
            require(cuts, "Nenhum trecho marcado para exclusão.")
            try:
                result = editing.effect(doc.paths.session_dir, cuts)
            except editing.EditError as exc:
                raise HTTPException(422, str(exc)) from exc
            resolve(storage, name, rev)
            return result

    def submit(name, action, expected, edit=None):
        with opened(name, expected, True) as (stack, fd, doc, rev):
            items = doc.convert(edit) if edit else doc.notes.exclusions
            if action == "apply":
                if cuts_of(doc, items):
                    if message := busy():
                        raise HTTPException(409, message)
                else:
                    action = "approve"  # nada a apagar: só a aprovação oficial
            if action == "approve":
                require(doc.report.get("technical_status") == "approved"
                        and doc.report.get("session_status") == "completed"
                        and doc.report.get("provisional") is False
                        and not any(i.status == "candidate" for i in items)
                        and doc.summary(items)["candidates"] > 0,
                        "Exige aprovação técnica, candidatos e resolução de pendências.")
            resolve(storage, name, rev)
            return jobs.start(stack, doc, items, action, fd, rev)

    @writes.put(base + "/annotations", status_code=202)
    def save(name: str, edit: Edit, if_match: str = Header()):
        return submit(name, "edit", if_match, edit)

    @writes.post(base + "/apply", status_code=202)
    def apply(name: str, request: Apply, if_match: str = Header()):
        """Confirmação definitiva: apaga fisicamente o que foi excluído, ou só aprova."""
        require(request.confirm, "Confirmação humana obrigatória.")
        return submit(name, "apply", if_match, request.edit)

    @writes.post(base + "/approve", status_code=202)
    def approve(name: str, approval: Approval, if_match: str = Header()):
        require(approval.confirm, "Confirmação humana obrigatória.")
        return submit(name, "approve", if_match)

    @writes.post(base + "/revalidate", status_code=202)
    def revalidate(name: str, request: Strict, if_match: str = Header()):
        return submit(name, "revalidate", if_match)

    api.include_router(read)
