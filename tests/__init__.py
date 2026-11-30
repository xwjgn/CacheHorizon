"""Test package.

Standard flow: ``pip install -e .`` first (the project has no third-party
dependencies), then ``python -m unittest discover -s tests -t . -v``.

As an explicit fallback for a checkout that has not been installed, ``src/``
is put on ``sys.path`` here. Every test subdirectory needs an ``__init__.py``:
since Python 3.11, unittest discovery only recurses into regular packages.
"""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
