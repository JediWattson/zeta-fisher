#!/usr/bin/env python
"""Compatibility wrapper for the dashboard CLI."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zgng.visualization import main

if __name__ == "__main__":
    main()
