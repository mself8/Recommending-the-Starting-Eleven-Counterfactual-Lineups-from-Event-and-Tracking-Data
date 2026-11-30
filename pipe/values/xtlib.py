"""Read the season xT grids (value step). Same lookup as load_v5.xt_at of the earlier pipeline.

    from xtlib import xt_at
    v = xt_at(ax, ay, season=2025, L=105.0, W=68.0)

ax, ay: position in the acting team's attacking frame (team attacks +x), metres on an L x W pitch.
For SPADL events use L=105, W=68 after flipping away-team actions (as in xt_fit.py).
Grid for season s was fit on 2021..s-1 (season rule).
"""
from __future__ import annotations

import repo_paths as RP
from functools import lru_cache

import numpy as np

XT_DIR = f"{RP.DATA}/pipe/values/xt"


@lru_cache(maxsize=None)
def grid(season: int) -> np.ndarray:
    return np.load(f"{XT_DIR}/xt_{int(season)}.npy").reshape(-1)   # [i(12) * 8 + j]


def xt_at(ax, ay, season: int, L: float = 105.0, W: float = 68.0):
    i = np.clip((np.asarray(ax, dtype=float) / L * 12).astype(int), 0, 11)
    j = np.clip((np.asarray(ay, dtype=float) / W * 8).astype(int), 0, 7)
    return grid(season)[i * 8 + j]
