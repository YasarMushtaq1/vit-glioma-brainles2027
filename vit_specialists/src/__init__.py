"""ViT-specialist project package (B21 ViT experts, B22 ViT+CNN fusion).

Extends ``src`` with the frozen b16_champion sources (read-only) and the
official baseline modules, so ``src.data``, ``src.modules``, ``src.models`` and
``src.proposed.b16_*`` resolve to the champion's code without copying it.
"""

from __future__ import annotations

import os
from pathlib import Path

B16_ROOT = Path(os.environ.get("B16_ROOT", Path.home() / "b16_champion"))
_OFFICIAL = Path(os.environ.get("LETR_OFFICIAL_SRC", B16_ROOT / "official_src"))
for _extra in (B16_ROOT / "src", _OFFICIAL):
    if _extra.is_dir() and str(_extra) not in __path__:
        __path__.append(str(_extra))
