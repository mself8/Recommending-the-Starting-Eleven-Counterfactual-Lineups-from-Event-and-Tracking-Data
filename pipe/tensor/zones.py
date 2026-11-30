"""The 12-zone grid (copy of zones.py of the older code under LEGACY_ROOT) with adjusted 5-lane boundaries.

Coordinates are in the attacking direction of the team the action is read for (x = 0 own goal line -> L opponent goal line), y from 0 to W.
  x ∈ [0, L/4)      : y in 3 parts -> 0, 1, 2
  x ∈ [L/4, L/2)    : 1 zone       -> 3
  x ∈ [L/2, 3L/4)   : y in 3 parts -> 4, 5, 6
  x ∈ [3L/4, L]     : y in 5 lanes -> 7 … 11. Boundaries = W/2 ∓ 20.16 m, W/2 ∓ 9.16 m (the original splits the width into 5 equal parts)
Smaller y gets the smaller number (same direction as the original).
"""
from __future__ import annotations
import repo_paths as RP
import numpy as np
from config import ZONE_LANE5


def zone12(x, y, L=105.0, W=68.0):
    x = np.clip(np.asarray(x, float), 0.0, None); y = np.asarray(y, float)
    L = np.broadcast_to(np.asarray(L, float), x.shape); W = np.broadcast_to(np.asarray(W, float), x.shape)
    x = np.minimum(x, L); y = np.clip(y, 0.0, W)
    q = np.clip(np.floor(4.0 * x / L).astype(int), 0, 3)
    t3 = np.clip(np.floor(3.0 * y / W).astype(int), 0, 2)
    a, b = ZONE_LANE5
    c = W / 2.0
    l5 = np.select([y < c - b, y < c - a, y < c + a, y < c + b], [0, 1, 2, 3], default=4)
    z = np.select([q == 0, q == 1, q == 2], [t3, np.full_like(t3, 3), 4 + t3], default=7 + l5)
    bad = ~(np.isfinite(x) & np.isfinite(y))
    return np.where(bad, -1, z).astype(np.int8)


if __name__ == "__main__":   # check: same zones as the original zones.py (only the 5-lane boundaries differ)
    import sys
    sys.path.insert(0, f"{RP.LEGACY_ROOT}/gnn")
    import zones as Z0
    rng = np.random.default_rng(0); xs = rng.uniform(0, 105, 20000); ys = rng.uniform(0, 68, 20000)
    a = zone12(xs, ys); b = np.array([Z0.map_to_zone(x, y) for x, y in zip(xs, ys)])
    lane5 = xs >= 78.75
    print("5레인 밖 일치", float((a[~lane5] == b[~lane5]).mean()), "· 5레인 안 일치", round(float((a[lane5] == b[lane5]).mean()), 3))
    for yy in (13.0, 14.0, 24.0, 25.0, 43.0, 44.0, 54.0, 55.0):
        print(yy, int(zone12(100.0, yy)))
