"""Reads the outputs of the label step.

attempts.parquet  : attempt_id, match_id, season, league, team_id, opp_id, phase, period, t_start, t_end, outcome, on_pitch_team, on_pitch_opp
team_terms.parquet: match_id, team_id, past success rate per phase (5), opponent's past stop rate per phase (5), elo_diff, home
lineups.parquet   : match_id, team_id, player_id, started, on_t, off_t, minutes
Column names follow the actual files of the label step: past success rate sr_<phase>, opponent's past stop rate opp_stop_<phase>, elo_diff, home (bool).
Variants: variant="" = default attempts (attempts.parquet, team_terms.parquet), "_smooth" = smoothed attempts.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from mcommon import PIPE, PH_ALIAS, KEEP

PHS = ("bu", "cr", "fin", "tr", "sp")          # phase_code 0–4 = build-up · create · finish · transition · set play
TT_SUCC = [f"sr_{s}" for s in PHS]             # past success rate of the own team in the attacking phase (45-day half-life + 20 pseudo-observations at the league mean)
TT_STOP = [f"opp_stop_{s}" for s in PHS]       # share the opponent stopped in the paired defending phase (same method)
TT_ELO, TT_HOME = "elo_diff", "home"          # own − opponent Elo (before the match), home 1 · away 0
ES = [f"es_{s}" for s in PHS]                  # expected phase share of the attacking team (exp_share<variant>.parquet of the label step; only in the --exp-share variant)
NTF = 4                                        # team-term inputs per phase in the base formula [past success rate, opponent's past stop rate, Elo difference, home]; 5 with the expected share


def load_labels(root=PIPE, recycled=None, variant=""):
    """→ (attempt table, team-term table, starters dict). The attempt table keeps only success and failure and gets the columns ph (0–4) and y (0/1).
    recycled: None = dropped (default), 0 = counted as failure, 1 = counted as success."""
    lab = Path(root) / "labels"
    A = pd.read_parquet(lab / f"attempts{variant}.parquet")
    keep = dict(KEEP) if recycled is None else {**KEEP, "recycled": int(recycled)}
    n0 = len(A); A = A[A.outcome.isin(list(keep))].copy()
    A["ph"] = A.phase_code.astype(int) if "phase_code" in A.columns else A.phase.map(PH_ALIAS)
    assert A.ph.notna().all() and A.ph.between(0, 4).all(), "알 수 없는 페이즈 이름"
    A["ph"] = A.ph.astype(np.int64); A["y"] = A.outcome.map(keep).astype(np.int8)
    for c in ("match_id", "team_id", "opp_id"): A[c] = A[c].astype(np.int64)
    T = pd.read_parquet(lab / f"team_terms{variant}.parquet")
    miss = [c for c in TT_SUCC + TT_STOP + [TT_ELO, TT_HOME] if c not in T.columns]
    assert not miss, f"team_terms 열 이름이 가정과 다르다: {miss} (labels.py TT_* 를 맞출 것)"
    L = pd.read_parquet(lab / "lineups.parquet")
    st = L[L.started.astype(bool)].groupby(["match_id", "team_id"]).player_id.apply(lambda s: [int(x) for x in s]).to_dict()
    A = A.reset_index(drop=True); A.attrs["n_all"] = n0
    return A, T, st


def read_match_list(spec):
    """List of excluded matches: comma-separated IDs, or a file (.json list or {"match_ids": […]}, match_id column of a .parquet or .csv, .txt with one ID per line)."""
    if not spec: return set()
    p = Path(spec)
    if not p.exists(): return {int(x) for x in spec.split(",") if x.strip()}
    if p.suffix == ".json":
        d = json.load(open(p)); d = d.get("match_ids", d) if isinstance(d, dict) else d; return {int(x) for x in d}
    if p.suffix in (".parquet", ".csv"):
        D = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        if "match_id" not in D.columns: D = pd.read_csv(p, header=None, names=["match_id"], usecols=[0])
        if "exclude" in D.columns: D = D[D.exclude.astype(str).str.lower().isin(["true", "1"])]   # only matches whose exclude column is true in the label step's list
        return set(D.match_id.astype(int))
    return {int(l.split()[0].split(",")[0]) for l in open(p) if l.strip()[:1].isdigit()}


def load_minutes(root=PIPE):
    """Minutes played per player-match (the playing-time basis of the points diagnostics)."""
    L = pd.read_parquet(Path(root) / "labels" / "lineups.parquet", columns=["match_id", "player_id", "minutes"])
    return L.astype({"match_id": np.int64, "player_id": np.int64})


def load_exp_share(root=PIPE, variant=""):
    """Expected-share table: match_id, team_id (attacking team), es_bu…es_sp."""
    E = pd.read_parquet(Path(root) / "labels" / f"exp_share{variant}.parquet")
    miss = [c for c in ["match_id", "team_id"] + ES if c not in E.columns]; assert not miss, f"exp_share 열이 다르다: {miss}"
    assert not E.duplicated(["match_id", "team_id"]).any(), "exp_share 에 같은 (경기, 팀) 행이 둘 이상"
    return E[["match_id", "team_id"] + ES]


def attempt_features(A, T, E=None):
    """Raw team terms of the attempt's phase, per attempt [n, 4] = [past success rate_φ, opponent's past stop rate_φ, Elo difference, home]. NaN if the team-term row is missing.
    If E (expected-share table) is given, a fifth column = the attacking team's expected share of that phase."""
    key = ["match_id", "team_id"]
    assert not T.duplicated(key).any(), "team_terms 에 같은 (경기, 팀) 행이 둘 이상"
    M = A[key].merge(T[key + TT_SUCC + TT_STOP + [TT_ELO, TT_HOME]], on=key, how="left")
    r = np.arange(len(A)); ph = A.ph.to_numpy()
    cols = [M[TT_SUCC].to_numpy(np.float64)[r, ph], M[TT_STOP].to_numpy(np.float64)[r, ph], M[TT_ELO].to_numpy(np.float64), M[TT_HOME].to_numpy(np.float64)]
    if E is not None:
        cols.append(A[key].merge(E, on=key, how="left")[ES].to_numpy(np.float64)[r, ph])
    return np.stack(cols, 1)


class FeatScaler:
    """Standardizes the team terms. The statistics come from the training attempts (weight = 1 per attempt), separately for each phase. Missing values are filled with the training mean (= 0).
    The baselines and the model use the same rule."""
    def __init__(self, F, ph):
        self.mu = np.zeros((5, F.shape[1])); self.sd = np.ones((5, F.shape[1]))
        for k in range(5):
            Fk = F[ph == k]
            self.mu[k] = np.nanmean(Fk, 0); sd = np.nanstd(Fk, 0); self.sd[k] = np.where(sd > 1e-9, sd, 1.0)
        self.mu = np.nan_to_num(self.mu)

    def __call__(self, F, ph):
        Z = (F - self.mu[ph]) / self.sd[ph]
        return np.nan_to_num(Z, nan=0.0).astype(np.float32)
