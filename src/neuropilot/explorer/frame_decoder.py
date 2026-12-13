"""Seek do demuxer até o keyframe anterior e validação do PTS decodificado."""
import asyncio
from collections import OrderedDict
import re
from fractions import Fraction
from contextlib import suppress

from fastapi import HTTPException
from neuropilot.recorder.sync import ticks_to_ns
from .replay import artifact

_cache = OrderedDict()
_slots = asyncio.Semaphore(2)


async def _disconnected(request):
    # request.is_disconnected() nunca fica verdadeiro sob o middleware HTTP do app.
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def image(path, revision, frame, pts, tb, request):
    gone = asyncio.create_task(_disconnected(request))
    try:
        return await _decode(path, revision, frame, pts, tb, gone)
    finally:
        gone.cancel()


async def _decode(path, revision, frame, pts, tb, gone):
    key = revision, frame
    async with _slots:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
        for us in dict.fromkeys((pts // 1000, 0)):
            if gone.done():
                raise HTTPException(499)
            tick = round(Fraction(pts * tb[1], tb[0] * 10**9))
            with artifact(path) as video:
                fd = video.fileno()
                proc = await asyncio.create_subprocess_exec(
                    "ffmpeg", "-nostdin", "-hide_banner", "-threads", "4", "-copyts",
                    "-ss", f"{us//1000000}.{us%1000000:06}", "-f", "mov", "-i", f"/proc/self/fd/{fd}",
                    "-map", "0:v:0", "-vf", f"select=gte(pts\\,{tick}),showinfo",
                    "-frames:v", "1", "-fps_mode", "passthrough", "-threads", "2",
                    "-compression_level", "1", "-c:v", "png", "-f", "image2pipe", "pipe:1",
                    pass_fds=(fd,), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            task = asyncio.create_task(proc.communicate())
            try:
                async with asyncio.timeout(12):
                    await asyncio.wait([task, gone], return_when=asyncio.FIRST_COMPLETED)
                if not task.done():
                    raise HTTPException(499)
                png, log = task.result()
            finally:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                await task
            base = re.search(rb"config in time_base: (\d+)/(\d+)", log)
            first = re.search(rb"n:\s*0 pts:\s*(-?\d+)", log)
            if (not proc.returncode and png and first and base
                    and tuple(map(int, base.groups())) == tb
                    and ticks_to_ns(int(first[1]), *tb) == pts):
                _cache[key] = png
                while sum(map(len, _cache.values())) > 24*1024**2:
                    _cache.popitem(last=False)
                return png
        raise HTTPException(409, "PTS decodificado divergente")
