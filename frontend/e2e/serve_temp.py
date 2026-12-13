"""Explorer real sobre uma raiz temporária. Sem miniaturas: nenhum frame da tela é lido."""

import json
import os
from pathlib import Path
import sys
import tempfile

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from neuropilot.explorer import app as explorer, recording

recording.thumbnail = lambda video, region: None

with tempfile.TemporaryDirectory() as temp:
    session = Path(temp) / "sessions" / "temporaria"
    session.mkdir(parents=True)
    os.environ["NEUROPILOT_RECORDER_LOCK"] = str(Path(temp) / "lock")
    (session / "metadata.json").write_text(
        json.dumps(dict(session_id="temporaria", session_status="rejected")))
    (session / "session.mp4").write_bytes(b"abc")
    uvicorn.run(explorer.create_app(session.parent), host="127.0.0.1", port=int(sys.argv[1]))
