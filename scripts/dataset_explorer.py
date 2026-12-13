"""Serve o catálogo e a interface compilada exclusivamente em loopback."""

from pathlib import Path
import sys

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neuropilot.explorer.app import PROJECT, app

if __name__ == "__main__":
    if not (PROJECT / "frontend/dist/index.html").is_file():
        sys.exit("Compile a interface com npm --prefix frontend run build")
    uvicorn.run(app, host="127.0.0.1", port=8765)
