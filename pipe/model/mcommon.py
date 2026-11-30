"""Shared constants and paths of the model step.

The phase order is the same as phase_code of the label step (0 build-up · 1 create · 2 finish · 3 transition · 4 set play, p5lib.KO5).
Defending phase k mirrors attacking phase k (high block · medium block · low block · defending transition · defending set play).
"""
import repo_paths as RP
import os
from pathlib import Path
import numpy as np
import pandas as pd

PIPE = Path(os.environ.get("SSAC_PIPE", f"{RP.DATA}/pipe"))   # root of the outputs of the other steps
OUT = Path(os.environ.get("SSAC_MODEL_OUT", str(PIPE / "model")))              # outputs of the model step
PH5 = ["빌드업", "창출", "마무리", "전환", "세트피스"]
DEF5 = ["하이 블록", "미드 블록", "로우 블록", "전환 수비", "세트피스 수비"]
PH_ALIAS = {**{k: i for i, k in enumerate(PH5)}, "build_up": 0, "create": 1, "finish": 2, "transition": 3, "set_piece": 4, "set_play": 4}
KEEP = {"success": 1, "failure": 0}            # outcome classes used for training and scoring; the rest (interrupted, settled, recycled, unknown) are dropped
SPLITS = {"A": ((2024,), 2025), "B": ((2024, 2025), 2026)}   # test = (training seasons, test season)
CLIP = 1e-6                                    # probability clipping when scoring
HIST_K = 96                                    # maximum number of matches in a player history (K=96 as in the earlier pipeline)


def to_day(s):
    """Date column → days since 2020-01-01 (int32). Matches on the same day get the same value (the time of day is dropped)."""
    return ((pd.to_datetime(s).dt.normalize() - pd.Timestamp("2020-01-01")).dt.days).astype(np.int32).to_numpy()


def log(msg, fh=None):
    print(msg, flush=True)
    if fh is not None: fh.write(msg + "\n"); fh.flush()
