"""Shared paths and constants of the recommendation step.

All player IDs are canonical IDs (the ID space of the earlier pipeline = labels26 lineups.player_id = a26_merged vaep_all/players.csv = player_id of the input tensor).
"""
import repo_paths as RP
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPE = Path(f"{RP.DATA}/pipe")
MODEL_CODE = Path(f"{RP.REPO}/pipe/model")                     # code of the model step (read-only, only imported)
PV3 = PIPE / "model" / "points_v3"                                      # outputs of the main model version (read-only)
ROOT_LAB = PV3 / "root"                                                 # labels → labels26
LABELS = PIPE / "labels26"
TENSOR = PIPE / "tensor_v3_prov1119"                                    # input tensor of the main model version (not tensor_v3)
EXCL = PV3 / "root" / "exclude_v3.csv"
A26 = PIPE / "ingest26" / "a26_merged"
RAW = A26 / "raw-data-2026"                                             # raw data in the format of the earlier pipeline (lineup.json: position x = left-right, y = depth)
OUT = PIPE / "recommend"
SEASONS = (2024, 2025, 2026)
TESTS = {"A": dict(train=(2024,), test=2025, cut="2025-01-01"), "B": dict(train=(2024, 2025), test=2026, cut="2026-01-01")}
MODELS = {"prop": "{t}_full", "prop_notrk": "{t}_notrk", "prop_home": "{t}_home"}   # main model, version without the 21 tracking rows, version without team record and Elo (home + players, for diagnosis)

# Recommender constants of the earlier pipeline. Unit = the gain unit of the earlier pipeline (npxG difference).
ORIG_CONST = dict(beta=0.05, beta_f=0.05, lam_dev=0.005, beta_s=0.1, theta=0.3, theta0=0.1, Lam=1e3, kappa=1.0, fcap=4, topk=6, qfloor=1e-3, max_iter=30)

sys.path.insert(0, str(MODEL_CODE))


def log(msg, fh=None):
    print(msg, flush=True)
    if fh is not None:
        fh.write(msg + "\n"); fh.flush()


def games():
    """a26_merged games.csv for 2024–26 (canonical match IDs). Sorted by date (ties by game_id); gpos = the position in that order."""
    g = pd.read_csv(A26 / "vaep_all/games.csv")
    g = g[g.season.isin(SEASONS)].copy()
    g["game_date"] = pd.to_datetime(g.game_date)
    g = g.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    g["gpos"] = np.arange(len(g))
    g["day"] = ((g.game_date.dt.normalize() - pd.Timestamp("2020-01-01")).dt.days).astype(int)
    return g


def splits(test, model="prop"):
    return json.load(open(PV3 / MODELS[model].format(t=test) / "splits.json"))


def cid_fn():
    """SPADL, VAEP and raw-data player ID → canonical ID (same rule as table2_points.cid_fn)."""
    M = {int(k): int(v) for k, v in json.load(open(A26 / "pid_merge.json")).items()}
    M26 = {int(k): int(v) for k, v in json.load(open(A26 / "pid_merge_2026.json")).items()}
    B26 = {int(k): int(v) for k, v in json.load(open(A26 / "pid_bridge_2026.json")).items()}

    def cid(p, season):
        p = int(p)
        if season >= 2026:
            q = B26.get(p, p); return M26.get(q, q)
        return M.get(p, p)
    return cid
