"""Shared code for the figure candidates (no drawing; only candidates and numbers).
Main model (points_v3 {A,B}_full) · chosen constants m2_b0.5_t0.3 · nationality table v2 · s_D option (a) (training period) · pre-match mode (starters w = 1).
Recommendation dumps = rec_grid_best_nat2/prop_<season>.pkl (opponent = confirmed eleven). Names follow the rule of figures/names.py (full romanized names); the name table file is not modified.
"""
import repo_paths as RP
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, f"{RP.REPO}/pipe/recommend"); sys.path.insert(0, f"{RP.REPO}/figures")
from rcommon import OUT, A26                                               # noqa: E402
from scorer import PointsModel                                             # noqa: E402
from recsys import recommend                                               # noqa: E402

LAB = Path(f"{RP.DATA}/pipe/labels26"); XG = A26 / "ssac27_xg"; FIGD = Path(f"{RP.REPO}/figures/data")
TE = {2025: "A", 2026: "B"}; SEASON = {"A": 2025, "B": 2026}
PH = ["빌드업", "창출", "마무리", "전환", "세트피스"]; DPH = ["하이 블록", "미드 블록", "로우 블록", "전환 수비", "세트피스 수비"]
PC = ["bu", "cr", "fin", "tr", "sp"]; DC = ["hb", "mb", "lb", "dt", "ds"]
GROUP = {"GK": "GK", "CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB", "CDM": "CM", "CM": "CM", "CAM": "AM",
         "LW": "W", "RW": "W", "LM": "W", "RM": "W", "LF": "W", "RF": "W", "CF": "ST"}      # position groups of Figure 5 (same as the existing figure data)
torch.set_num_threads(4)


def lab(G): return "-".join(str(int(x)) for x in np.asarray(G).sum(1) if x > 0)


def back(G): return int(np.asarray(G)[0].sum())


@lru_cache(None)
def const(): return json.load(open(OUT / "grid" / "best_const.json"))


@lru_cache(None)
def sD(te): return json.load(open(OUT / "units" / "sD.json"))[f"{te}_prop"]["sD"]


@lru_cache(None)
def PM(te): return PointsModel(te, "prop")


@lru_cache(None)
def cases(te):
    C = pd.read_pickle(OUT / "cases" / f"cases_{te}.pkl"); C = C[C.split == "test"].reset_index(drop=True)
    C["date"] = C.date.astype(str).str[:10]; return C


@lru_cache(None)
def crow(te):
    C = cases(te); return {(int(r.match_id), int(r.team_id)): r for r in C.itertuples(index=False)}


@lru_cache(None)
def ctx(te):
    c = pd.read_pickle(OUT / "cases" / f"ctx_{te}.pkl"); bio = pd.read_parquet(OUT / "nationality" / "player_bio_aug_20261119_v2.parquet")
    c["FRN"] = set(bio[bio.foreign == 1].pid.astype(int)); return c


@lru_cache(None)
def dump(season):
    return {(int(d["match_id"]), int(d["team_id"])): d for d in pd.read_pickle(OUT / "rec_grid_best_nat2" / f"prop_{season}.pkl")}


@lru_cache(None)
def teams():
    return pd.read_csv(A26 / "vaep_all/teams.csv").set_index("team_id")


def tname(t, en=False):
    T = teams(); return str(T.team_name.get(int(t), t) if en else T.team_name_ko.get(int(t), t))


@lru_cache(None)
def lineups():
    return pd.read_parquet(LAB / "lineups.parquet")


@lru_cache(None)
def games():
    return pd.read_parquet(LAB / "games.parquet").set_index("match_id")


@lru_cache(None)
def squads():
    pl = pd.read_csv(A26 / "vaep_all/players.csv", usecols=["game_id", "team_id", "player_id", "nickname", "is_starter", "starting_position_name", "minutes_played"])
    return pl


@lru_cache(None)
def pos_season(season):
    """Most frequent position in the season (starting records of the labels)."""
    L = lineups(); g = games(); L = L[L.match_id.map(g.season) == season]
    return L.dropna(subset=["position"]).groupby("player_id").position.agg(lambda s: Counter(s).most_common(1)[0][0]).to_dict()


@lru_cache(None)
def _sqpos():
    q = squads().dropna(subset=["starting_position_name"]); return dict(zip(zip(q.game_id.astype(int), q.player_id.astype(int)), q.starting_position_name))


def pos_of(m, p, season):
    """Position listed in that match's squad (bench included) → starting position in the labels → most frequent position in the season."""
    v = _sqpos().get((int(m), int(p)))
    if isinstance(v, str) and v: return v
    L = lineups(); r = L[(L.match_id == m) & (L.player_id == p)]
    if len(r) and isinstance(r.position.iloc[0], str): return r.position.iloc[0]
    return pos_season(season).get(int(p), "")


# ---------------------------------------------------------------- names (one format: full romanized name)
_NM = {}


def roman(cid, gid=None, season=None):
    import names as NMOD
    from style import display_name
    cid = int(cid)
    if cid in _NM: return _NM[cid]
    cache = NMOD.load()
    if cid in cache: _NM[cid] = cache[cid]["display"]; return _NM[cid]
    L = lineups(); own = [int(x) for x in L[L.player_id == cid].match_id.unique()]
    gids = list(dict.fromkeys(([int(gid)] if gid else []) + own))
    for g in gids:
        nm = official_v2(g, cid)
        if nm: _NM[cid] = display_name(nm, NMOD.korean_name(cid)); return _NM[cid]
    _NM[cid] = f"?{cid}"; return _NM[cid]


def official_v2(gid, cid):
    """Same source as names.official (player_full_name in the provider's v2 lineup.json), extended to the 2026 matches: canonical ID → api_pid from the label lineups."""
    L = lineups(); r = L[(L.match_id == gid) & (L.player_id == cid)]
    if not len(r) or pd.isna(r.api_pid.iloc[0]): return None
    g = games()
    if gid not in g.index: return None
    f = Path(f"{RP.RAW}/new_raw") / str(g.loc[gid, "league"]) / str(int(g.loc[gid, "season"])) / "match" / str(gid) / "lineup.json"
    if not f.exists(): return None
    for p in json.load(open(f))["data"][0]["lineup"]:
        if int(p["player_id"]) == int(r.api_pid.iloc[0]): return p.get("player_full_name")
    return None


# ---------------------------------------------------------------- cards
def scorer(te, m, t, o, pool, opp_xi):
    return PM(te).case(m, t, o, list(pool), list(opp_xi), sD(te))


def card(te, m, t, xi_from, xi_to, opp_xi=None, pool=None):
    """Eleven xi_from → xi_to: our attack Δμ_A (5), defence bars −Δμ_B (5), ΔD̂ (raw units). Opponent = confirmed eleven (default)."""
    r = crow(te)[(int(m), int(t))]; ox = list(r.opp_xi) if opp_xi is None else list(opp_xi)
    pl = list(dict.fromkeys(list(r.pool) + list(xi_from) + list(xi_to) + list(pool or [])))
    cs = scorer(te, m, t, r.opp_id, pl, ox)
    dA, dB, dD = cs.card([cs.idx[p] for p in xi_from], [cs.idx[p] for p in xi_to])
    return np.asarray(dA, float), -np.asarray(dB, float), float(dD)


def swap(te, m, t, out_p, in_p, base_xi=None, opp_xi=None):
    r = crow(te)[(int(m), int(t))]; xi = list(r.coach) if base_xi is None else list(base_xi)
    assert out_p in xi and in_p not in xi, (out_p, in_p)
    return card(te, m, t, xi, [in_p if p == out_p else p for p in xi], opp_xi)


def mu(te, m, t, xi, opp_xi=None):
    """μ_A [5] (ours), μ_B [5] (opponent) and D̂ of that eleven (seed mean)."""
    r = crow(te)[(int(m), int(t))]; ox = list(r.opp_xi) if opp_xi is None else list(opp_xi)
    cs = scorer(te, m, t, r.opp_id, list(dict.fromkeys(list(r.pool) + list(xi))), ox)
    a, b = cs.mu(np.asarray([[cs.idx[p] for p in xi]]))
    A = a.mean(0)[0].numpy(); B = b.mean(0)[0].numpy(); return A, B, float(A.sum() - B.sum())


def card_row(prefix, att, dfn, dD):
    d = {f"{prefix}{c}": round(float(v), 4) for c, v in zip(PC, att)}; d.update({f"{prefix}{c}": round(float(v), 4) for c, v in zip(DC, dfn)}); d[f"{prefix}total"] = round(dD, 4)
    return d


def card_txt(att, dfn, dD):
    return (" · ".join(f"{k} {v:+.2f}" for k, v in zip(PH, att)) + " | " + " · ".join(f"{k} {v:+.2f}" for k, v in zip(DPH, dfn)) + f" | 합계 {dD:+.2f}")


def rerec(te, m, t, opp_xi):
    """Recommends again with a different opponent eleven (same case row, constants and nationalities)."""
    r = crow(te)[(int(m), int(t))]; cs = scorer(te, m, t, r.opp_id, r.pool, opp_xi)
    res = recommend(r, cs, ctx(te), const(), ctx(te)["LIB"]); return res, cs
