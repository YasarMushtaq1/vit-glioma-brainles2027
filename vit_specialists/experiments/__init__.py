"""B21-B22 scripts; falls through to b16_champion's experiments (read-only)."""

from __future__ import annotations

from src import B16_ROOT

_champion = B16_ROOT / "experiments"
if _champion.is_dir() and str(_champion) not in __path__:
    __path__.append(str(_champion))
