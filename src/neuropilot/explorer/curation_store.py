"""Transação durável. O marcador acompanha a sessão mesmo se o servidor cair."""
from dataclasses import asdict
import json
import os
import tempfile
from pathlib import Path

from neuropilot.recorder import session_guard as guard
from neuropilot.recorder.validator import (ValidationError, publish_verdict, published_conflict,
                                           revoke_eligibility, validate_session)
from .catalog import _read


def persist(doc, items, fd, digest=None):
    review = dict(type="review", session_id=doc.name, origin="dataset_explorer", status="pending")
    if digest:
        review.update(status="approved", content_digest=digest)
    target = doc.paths.annotations
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                     prefix=".annotations-", delete=False) as handle:
        try:
            for item in items:
                handle.write(json.dumps(dict(type="exclusion", session_id=doc.name,
                                             **asdict(item)), ensure_ascii=False) + "\n")
            handle.write(json.dumps(review) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            checked = doc.load(Path(handle.name))
            if checked.exclusions != items or checked.approved_digest != digest:
                raise ValidationError("Anotações divergentes.")
            os.replace(handle.name, target)
            os.fsync(fd)
        finally:
            if os.path.exists(handle.name):
                os.unlink(handle.name)


def validate(doc):
    path = doc.paths.session_dir
    original = guard.snapshot(path)
    report = validate_session(path)
    if original != guard.snapshot(path):
        raise ValidationError("Revisão alterada durante a validação.")
    return report


def publish(doc, report, fd):
    path = doc.paths.session_dir
    publish_verdict(path, report)
    os.fsync(fd)
    meta = _read(doc.paths.metadata)
    if (report["execution_errors"] or not report["session_writable"]
            or published_conflict(path, report) or report != _read(doc.paths.quality_report)
            or meta.get("eligible_for_training") is not report["eligible_for_training"]
            or meta.get("rejection_reasons") != report["rejection_reasons"]):
        raise ValidationError("Validação ou publicação incompleta.")


def transact(doc, items, action, recovery, fd, phase):
    """Chamador mantém a trava e o marcador desde a aceitação da requisição."""
    path = doc.paths.session_dir
    phase("Revogando elegibilidade")
    revoke_eligibility(path)
    os.fsync(fd)
    if doc.load(doc.paths.annotations) != doc.notes:
        raise ValidationError("As anotações mudaram.")
    digest = None
    if action == "approve":
        phase("Verificando identidade e aprovação técnica")
        before = validate(doc)
        digest = before["semantic"]["content_digest"]
        if (before["technical_status"] != "approved" or not digest
                or not before["frames"]["training_candidates"]
                or before["semantic"]["errors"]
                or before["session_status"] != "completed"):
            publish(doc, before, fd)
            guard.finish(fd, guard.CURATION)
            raise ValidationError("A validação oficial impediu a aprovação.")
    if action != "revalidate" or recovery:
        phase("Persistindo revisão")
        persist(doc, items, fd, digest)
    phase("Validando artefatos e anotações")
    report = validate(doc)
    phase("Publicando parecer oficial")
    if doc.load(doc.paths.annotations).exclusions != items:
        raise ValidationError("As anotações mudaram.")
    publish(doc, report, fd)
    if digest and (report["semantic"]["content_digest"] != digest or not report["eligible_for_training"]):
        if report["terminal_rejection"]:
            guard.finish(fd, guard.CURATION)
        raise ValidationError("Aprovação não confirmada.")
    return report
