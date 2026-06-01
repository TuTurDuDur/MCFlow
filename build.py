#!/usr/bin/env python3
"""
Drop this file at the root of any datapack that uses mcflow source files.

Run:
    python build.py
    python build.py --dry-run
    python build.py --verbose
    python build.py --root /path/to/other/datapack
"""
import sys
from pathlib import Path

# Allow running from any working directory by anchoring to this file's location
sys.path.insert(0, str(Path(__file__).parent))

from mcflow_compiler.cli import main

if __name__ == "__main__":
    main(datapack_root=Path(__file__).parent)
