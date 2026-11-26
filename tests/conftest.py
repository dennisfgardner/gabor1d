"""Shared pytest setup: make the flat-layout modules at the repo root importable."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
