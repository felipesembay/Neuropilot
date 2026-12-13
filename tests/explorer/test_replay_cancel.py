"""Desconexão real: servidor uvicorn e middleware do app, FFmpeg substituído."""
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import uvicorn
from neuropilot.explorer.app import create_app


class Hanging:
    def __init__(self):
        self.returncode = None
        self.done = asyncio.Event()

    async def communicate(self):
        await self.done.wait()
        return b"", b""

    def kill(self):
        self.returncode = -9
        self.done.set()


class CancelTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_kills_and_queued_request_does_not_spawn(self):
        spawned = []

        async def spawn(*args, **kwargs):
            spawned.append(Hanging())
            return spawned[-1]

        async def until(condition):
            async with asyncio.timeout(3):
                while not condition():
                    await asyncio.sleep(.01)

        with TemporaryDirectory() as temp:
            session = Path(temp).resolve() / "sessions" / "s"
            session.mkdir(parents=True)
            (session / "metadata.json").write_text(
                json.dumps(dict(session_id="s", session_status="rejected")))
            (session / "session.mp4").write_bytes(b"x")
            server = uvicorn.Server(uvicorn.Config(
                create_app(session.parent), host="127.0.0.1", port=0, log_level="critical"))
            serving = asyncio.create_task(server.serve())
            try:
                await until(lambda: server.started)
                port = server.servers[0].sockets[0].getsockname()[1]
                with patch("neuropilot.explorer.replay_api.index", return_value=([0, 1, 2], (1, 10**6))), \
                        patch("asyncio.create_subprocess_exec", spawn):
                    from neuropilot.explorer.replay_api import resolve
                    from neuropilot.explorer.management import Management
                    revision = resolve(Management(session.parent), "s")[1]

                    async def ask(frame):
                        _, writer = await asyncio.open_connection("127.0.0.1", port)
                        writer.write((f"GET /api/v1/sessions/s/replay/frames/{frame}/image?revision={revision} "
                                      "HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").encode())
                        await writer.drain()
                        return writer

                    first, second = await ask(0), await ask(1)
                    await until(lambda: len(spawned) == 2)  # ocupa as duas vagas
                    queued = await ask(2)
                    await asyncio.sleep(.2)
                    queued.close()
                    await asyncio.sleep(.2)
                    first.close()
                    second.close()
                    await until(lambda: all(p.returncode == -9 for p in spawned))
                    await asyncio.sleep(.2)
                    self.assertEqual(len(spawned), 2)
            finally:
                server.should_exit = True
                await serving


if __name__ == "__main__":
    unittest.main()
