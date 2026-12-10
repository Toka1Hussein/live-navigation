"""Make the repository's vendored ``src`` package importable at runtime.

Pytest adds ``src/`` through its own configuration, but normal application
entry points such as ``uvicorn api.app:app`` do not.  Keep the adjustment
here, resolved from this file rather than the working directory, so the
existing lazy ``person_b`` imports work from every supported entry point.
"""

from __future__ import annotations

import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "src"


def ensure_src_on_path() -> bool:
    """Add the vendored source directory once and report whether it exists."""
    source = str(SRC)
    if source not in sys.path:
        sys.path.insert(0, source)
    return SRC.is_dir()

