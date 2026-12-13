"""Oráculo fora do servidor. Decodificação sequencial desde o início, sem seek."""
import json
from pathlib import Path
import random
import subprocess
import sys

import pyarrow.parquet as pq


def reference(directory):
    data = pq.read_table(directory / "dataset.parquet", columns=[
        "frame_id", "pts_ns", "action_id", "throttle", "yaw", "pitch", "roll"]).to_pylist()
    n = len(data)
    ids = set(range(5)) | set(range(n-5, n)) | set(range(n//2-15, n//2+15))
    intervals = sorted(range(1, n), key=lambda i: data[i]["pts_ns"]-data[i-1]["pts_ns"])
    ids.update(intervals[:10]+intervals[-10:])
    ids.update(random.Random(42).sample(sorted(set(range(n))-ids), 100-len(ids)))
    select = "+".join(f"eq(n\\,{i})" for i in sorted(ids))
    args = ["ffmpeg", "-v", "error", "-i", str(directory/"session.mp4"), "-vf", "select="+select,
            "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "framehash", "-"]
    output = subprocess.check_output(args, text=True)
    hashes = [line.split()[-1] for line in output.splitlines() if line and not line.startswith("#")]
    for i, digest in zip(sorted(ids), hashes, strict=True):
        data[i]["digest"] = digest
    order = sorted(ids)
    order[20:35] = reversed(order[20:35])
    order[35:95] = random.Random(43).sample(order[35:95],60)
    return [data[i] for i in order]


if __name__ == "__main__":
    print(json.dumps(reference(Path(sys.argv[1]))))
