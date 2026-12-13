#!/usr/bin/env python3
"""Ponto de entrada do Data Recorder: python scripts/record_session.py <comando>."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neuropilot.recorder.cli import main

sys.exit(main())
