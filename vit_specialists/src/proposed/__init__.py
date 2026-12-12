"""B21-B22 components; falls through to b16_champion's src/proposed (read-only)."""

from __future__ import annotations

from src import B16_ROOT

_champion = B16_ROOT / "src" / "proposed"
if _champion.is_dir() and str(_champion) not in __path__:
    __path__.append(str(_champion))
