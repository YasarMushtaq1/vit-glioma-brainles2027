"""Project source package with access to the pinned official baseline modules."""

from __future__ import annotations

import os
from pathlib import Path

_DEFAULT_OFFICIAL = Path("<path-to>/Documents/Computer Vision v2 /from-segmentation-to-explanation/src")
_official_src = Path(os.environ.get("LETR_OFFICIAL_SRC", _DEFAULT_OFFICIAL))
if _official_src.is_dir() and str(_official_src) not in __path__:
    __path__.append(str(_official_src))
