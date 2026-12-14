"""Servidor efêmero exclusivo do teste de escrita, sem acesso ao acervo."""
import asyncio
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from unittest.mock import patch

import uvicorn

project = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(project / "src"), str(project / "tests")]
from test_i4d import Recorded
from explorer.test_edit import real_session
from neuropilot.explorer.app import create_app


async def serve():
    case = Recorded()
    with ExitStack() as stack:
        case.setUp()
        case.root = case.root / "sessions"
        case.root.mkdir()
        stack.callback(case.doCleanups)
        # A edição toma a trava de gravação: nunca a real durante o teste.
        stack.enter_context(patch.dict(os.environ, {
            "NEUROPILOT_RECORDER_LOCK": str(case.root.parent / "recorder.lock")}))
        real_session(case)  # vídeo e showinfo verdadeiros: o validador roda sem substitutos
        server = uvicorn.Server(uvicorn.Config(create_app(case.root), host="127.0.0.1",
                                               port=0, log_level="warning"))
        task = asyncio.create_task(server.serve())
        while not server.started:
            if task.done():
                await task
                return
            await asyncio.sleep(.01)
        print(server.servers[0].sockets[0].getsockname()[1], flush=True)
        await task


try:
    asyncio.run(serve())
except KeyboardInterrupt:
    pass  # SIGINT de encerramento enviado pelo teste.
