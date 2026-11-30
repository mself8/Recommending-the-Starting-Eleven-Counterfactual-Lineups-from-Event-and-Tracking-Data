"""Foreign-player limit for the starting eleven (league rule): 5 in K League 1 in 2026 only, 4 otherwise (K League 1 and K League 2 in 2025, K League 2 in 2026, 2024).
Players of North Korean nationality (the nat column of the nationality table) count as domestic. FRN_OFF=1 restores the old rule (4, North Korean nationality counted as foreign); it is used only to check that the copy matches the old code."""
import repo_paths as RP
import os
from functools import lru_cache

import pandas as pd

OFF = os.environ.get("FRN_OFF") == "1"
BIO = f"{RP.DATA}/pipe/recommend/nationality/player_bio_aug_20261119_v2.parquet"


@lru_cache(None)
def _nk():
    b = pd.read_parquet(BIO); return frozenset(int(p) for p in b[b.nat == "북한"].pid)


@lru_cache(None)
def _league():
    g = pd.read_parquet(f"{RP.DATA}/pipe/labels26/games.parquet"); return dict(zip(g.match_id.astype(int), g.league))


NK = frozenset() if OFF else _nk()


def cap(match_id, season):
    if OFF: return 4
    return 5 if int(season) == 2026 and _league().get(int(match_id)) == "K-LEAGUE1" else 4
