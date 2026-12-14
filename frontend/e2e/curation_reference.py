"""Teste opcional. A aplicação apaga trechos somente de uma cópia independente."""
from pathlib import Path
import asyncio
from catalog_fixture import copy_session
import os
import subprocess
import sys
import tempfile

import uvicorn

project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project/"src"))
from neuropilot.explorer.app import create_app
from neuropilot.recorder.validator import (build_checksums, iter_eligible_frames, publish_verdict,
                                           validate_session)


async def serve():
    name = "20261213-162128"
    official = project/"data"/"sessions"/name
    untouched = build_checksums(official)
    with tempfile.TemporaryDirectory() as work:
        os.environ["NEUROPILOT_RECORDER_LOCK"] = str(Path(work)/"recorder.lock")
        folder = copy_session(work, name)
        assert all(f.is_file() and not f.is_symlink() for f in folder.iterdir())
        # A cópia recomeça sem a curadoria já salva pelo responsável.
        (folder/"annotations.jsonl").unlink(missing_ok=True)
        publish_verdict(folder, validate_session(folder))
        server = uvicorn.Server(uvicorn.Config(create_app(folder.parent), host="127.0.0.1", port=0,
                                               log_level="warning"))
        task = asyncio.create_task(server.serve())
        while not server.started:
            if task.done():
                await task
                return
            await asyncio.sleep(.01)
        print(server.servers[0].sockets[0].getsockname()[1], flush=True)
        line = await asyncio.to_thread(sys.stdin.readline)
        server.should_exit = True
        await task
        if line.strip() == "verify":
            decoded = subprocess.run(
                ["ffprobe", "-v", "error", "-ignore_editlist", "1", "-count_frames", "-select_streams", "v:0",
                 "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(folder/"session.mp4")],
                capture_output=True, text=True, check=True).stdout.strip().strip(",")
            assert decoded == "2515", decoded
            assert list(iter_eligible_frames(folder)) == list(range(2515))
            assert untouched == build_checksums(official)
            print("Cópia com 2515 frames decodificáveis e elegíveis; sessão real intacta", flush=True)


asyncio.run(serve())
