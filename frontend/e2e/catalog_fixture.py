"""Cópias temporárias com as mesmas tabelas e vídeos, sem publicar no acervo."""
from pathlib import Path
import json
import shutil
import sys
import tempfile

import uvicorn

project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project/"src"))
from neuropilot.explorer.app import create_app
from neuropilot.explorer.catalog import SESSION_ID
from neuropilot.explorer.curation import Document
from neuropilot.explorer.curation_store import transact
from neuropilot.recorder.config import SessionPaths
from neuropilot.recorder import session_guard as guard

REFERENCE = "20261213-162128"


def copy_session(work, name):
    src = project/"data"/"sessions"/name
    dest = Path(work)/"sessions"/name
    if not SESSION_ID.fullmatch(name) or src.is_symlink() or dest.exists():
        raise ValueError("Origem ou destino de teste inválido")
    with guard.session_lock(src, read=True):
        if any(f.is_symlink() or not f.is_file() for f in src.iterdir()):
            raise ValueError("Sessão não plana")
        shutil.copytree(src, dest, symlinks=True)
    if any(f.is_symlink() or not f.is_file() or f.stat().st_nlink != 1 for f in dest.iterdir()):
        raise ValueError("Cópia não isolada")
    if name == REFERENCE:
        # A fronteira é testada a partir da gravação integral, mesmo que o responsável
        # tenha salvo outra edição desde a última execução. Só a cópia é revalidada.
        doc = Document(SessionPaths(dest))
        if doc.notes.exclusions or doc.notes.review_status != "pending":
            with guard.session_lock(dest) as fd, guard.validation_slot(dest):
                guard.begin(dest, fd, guard.CURATION)
                transact(doc, (), "edit", False, fd, lambda _: None)
                guard.finish(fd, guard.CURATION)
    return dest


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for folder in (project/"data"/"sessions").iterdir():
            if (not SESSION_ID.fullmatch(folder.name) or folder.is_symlink()
                    or not (folder/"quality_report.json").is_file()):
                continue
            meta = json.loads((folder/"metadata.json").read_text())
            if meta.get("session_status") in ("completed","failed","rejected","interrupted"):
                copy_session(work, folder.name)
        uvicorn.run(create_app(Path(work)/"sessions"), host="127.0.0.1", port=18765)
