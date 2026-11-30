"""Thin wrapper that switches fc to the player auxiliary model (A_aux, B_aux). Import it first; `import fc` in other scripts then gets the same object.
What changes: model path and data folder (aux_env), s_D (units/sD_aux.json), recommendation dumps (the proposed model's dump in rec_grid_aux; while that does not exist yet, the partial dump of rec_aux), output folder fc.FIGD = figures/data_aux.
"""
import aux_env                                                                 # noqa: F401
import aux_tag
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

import fc
from rcommon import OUT

FIGD_OLD = fc.FIGD
fc.FIGD = aux_tag.FIGD; fc.FIGD.mkdir(exist_ok=True)
_SD = json.load(open(aux_tag.SDJ))


@lru_cache(None)
def _sD(te): return _SD[f"{te}_prop"]["sD"]


@lru_cache(None)
def _dump(season):
    full = aux_tag.RECGRID / f"prop_{season}.pkl"; p = full if full.exists() else aux_tag.RECPART / f"prop_{season}.pkl"
    return {(int(x["match_id"]), int(x["team_id"])): x for x in pd.read_pickle(p)}


fc.sD, fc.dump = _sD, _dump
