"""Shared code of the label step. Applies the 5-class phase classifier to every match that has tracking.

The classifier and features are those of model/phase5 (p5lib), unchanged. The code of the earlier pipeline is only read, through the path setup in ssac_env (it is not modified).
Procedure for one match: load.load → frames_v3.frame_tables (frame table F, player possession table P) → cache_org.org_features → feat_v4.frame_features (77)
  → sp_lib.frame_features (10) → LightGBM probabilities → add the bias → average over player possession spans (lp_game) → argmax.
  On the 329 aligned matches this procedure reproduces the existing cache (frame table, possession table, 87 features, team) exactly (check_repro.py).
Season rule: 2024 SkillCorner-aligned matches = y24/cv (5-fold cross-predictions, the fold number is kept), other 2024 and 2025 matches = y24 full model, 2026 = y2425 full model.
Time: period = 1 (first half), 2 (second half); t = seconds since the start of that period. The raw match_time counts the second half from 2,700,000 ms, so 2700 s are subtracted in the second half.
"""
import repo_paths as RP
import os, sys, json
os.environ.setdefault("SSAC_SPLIT", "new"); os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1"); sys.dont_write_bytecode = True
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(k, "1")
for p in (f"{RP.REPO}/model/phase5", f"{RP.REPO}/model/phase_sp", f"{RP.REPO}/model/cls2425"):
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, pandas as pd
import p5lib as L                      # ssac_env is loaded first to set the paths of the earlier pipeline
import ssac_env  # noqa: F401
import load, frames_v3 as fv, cache_org as co, feat_v4 as fv4, sp_lib as sl

RAW = f"{RP.RAW}/new_raw"
OUT = f"{RP.DATA}/pipe/labels26/control_add_new"
PH_KO = np.array(L.KO5, dtype=object)          # 0 build-up · 1 create · 2 finish · 3 transition · 4 set play
PH_EN = ["bu", "cr", "fin", "tr", "sp"]
LGS = ("K-LEAGUE1", "K-LEAGUE2"); SEASONS = (2024, 2025, 2026)
P2_START = 2700.0                                # start of the second half in match_time (s)
EXCLUDED = set(json.load(open(f"{RAW}/excluded_tracking_matches.json"))["match_ids"])
G24 = set(L.G24)
FOLD24 = {g: k for k, f in enumerate(L.folds(L.G24, 5)) for g in f}     # same fold split as train5.py


def model_of(season, gid):
    """(model tag, fold number). 2024 aligned matches use the stored 5-fold cross-predictions (folds 0-4), all others the full model (−1)."""
    if season == 2024 and gid in G24: return "y24", FOLD24[gid]
    return ("y24", -1) if season in (2024, 2025) else ("y2425", -1)


_M = {}
def booster(tag):
    if tag not in _M:
        import lightgbm as lgb
        _M[tag] = lgb.Booster(model_file=f"{L.ROOT}/{tag}/model.txt")
    return _M[tag]


_B = {}
def bias_of(tag):
    if tag not in _B: _B[tag] = json.load(open(f"{L.ROOT}/{tag}/bias.json"))["bias"]
    return _B[tag]


def game_tables(lg, season, gid):
    """One match → (G, F, P, X (87 features), team). F and P have the same definition as in the phase_v3 cache."""
    G = load.load(lg, season, gid)
    F, P = fv.frame_tables(G, lg, season, gid)
    O = co.org_features(G)
    X, team, aux = fv4.frame_features(F, P, O, L.PRM)
    Z = sl.frame_features(F, P, team)
    X[sl.FEATS] = Z[sl.FEATS].to_numpy(); X["sp_type"] = X.sp_type.astype(int)
    return G, F, P, X, team


def probs(season, gid, X, team, threads=1):
    """Classifier probabilities before the bias, [n, 5] float16 (same precision as the stored copies), and (model tag, fold number)."""
    tag, fold = model_of(season, gid)
    if fold >= 0:
        pr = np.load(f"{L.ROOT}/{tag}/cv/{gid}.npy")
        assert len(pr) == len(X), (gid, len(pr), len(X))
    else:
        pr = np.zeros((len(X), 5), np.float32); m = team > 0
        if m.any(): pr[m] = booster(tag).predict(X.loc[m, L.FEATS], num_threads=threads)
    return pr.astype(np.float16), tag, fold


def labels_from_probs(pr, tag, P, team):
    """Default labels: argmax of the log probabilities after adding the bias and averaging over player possession spans (same as option (a), direct 5-class training, in eval5). −1 when no team has the ball."""
    lp = L.lp_game(pr, bias_of(tag), P, team)
    lab = np.argmax(lp, 1).astype(np.int8); lab[team <= 0] = -1
    return lab, lp


def smooth(lp, tpid, lam):
    """Option (not the default): within each team possession (consecutive frames with the same tpid), the labels that maximise Σ log probability − λ × number of label changes (Viterbi).
    λ = 0 gives the argmax. Frames with tpid < 0 get −1."""
    n = len(lp); out = np.full(n, -1, np.int8)
    ch = np.r_[True, tpid[1:] != tpid[:-1]]; st = np.flatnonzero(ch); en = np.r_[st[1:], n]; K = lp.shape[1]; ar = np.arange(K)
    for a, b in zip(st, en):
        if tpid[a] < 0: continue
        x = lp[a:b]; m = len(x)
        if lam <= 0 or m == 1: out[a:b] = np.argmax(x, 1); continue
        V = x[0].astype(np.float64).copy(); bp = np.empty((m, K), np.int8)
        for i in range(1, m):
            kb = int(V.argmax()); sw = V[kb] - lam; take = sw > V
            bp[i] = np.where(take, kb, ar); V = np.where(take, sw, V) + x[i]
        k = int(V.argmax())
        for i in range(m - 1, -1, -1): out[a + i] = k; k = bp[i, k]
    return out


def rel_time(per0, match_time_ms):
    """per0 = Bepro period_order (0, 1) → seconds elapsed within the period."""
    return np.asarray(match_time_ms, np.float64) / 1000.0 - np.where(np.asarray(per0) >= 1, P2_START, 0.0)


def segments(gid, period, t, team, lab, tpid=None):
    """Consecutive frames with the same (period, team in possession, phase) → one segment row. If tpid is given, a change of team possession also breaks the segment.
    t_end = last frame + 0.1 s (10 Hz, so the segments follow each other without gaps). period is 1 or 2, t is the seconds elapsed within the period."""
    n = len(lab); rows = []
    brk = np.r_[True, (lab[1:] != lab[:-1]) | (team[1:] != team[:-1]) | (period[1:] != period[:-1])]
    if tpid is not None: brk |= np.r_[True, tpid[1:] != tpid[:-1]]
    st = np.flatnonzero(brk); en = np.r_[st[1:], n]
    keep = (lab[st] >= 0) & (team[st] > 0); st, en = st[keep], en[keep]
    return pd.DataFrame(dict(match_id=gid, period=period[st].astype(np.int8), t_start=np.round(t[st], 3), t_end=np.round(t[en - 1] + 0.1, 3),
                             team_id=team[st].astype(np.int64), phase=PH_KO[lab[st]], phase_code=lab[st].astype(np.int8),
                             f0=st.astype(np.int32), f1=(en - 1).astype(np.int32), n_frames=(en - st).astype(np.int32)))


def game_list():
    """All match folders of new_raw → DataFrame(league, season, match_id, has_event, has_trk_file, trk_bytes, excluded)."""
    rows = []
    for lg in LGS:
        for s in SEASONS:
            d = f"{RAW}/{lg}/{s}/match"
            for g in sorted(os.listdir(d)):
                if not g.isdigit(): continue
                p = f"{d}/{g}"; ev = f"{p}/event_data.json"; tr = f"{p}/tracking.parquet"
                rows.append(dict(league=lg, season=s, match_id=int(g), has_event_file=os.path.exists(ev), event_bytes=os.path.getsize(ev) if os.path.exists(ev) else 0,
                                 has_trk_file=os.path.exists(tr), trk_bytes=os.path.getsize(tr) if os.path.exists(tr) else 0, excluded=int(g) in EXCLUDED))
    return pd.DataFrame(rows)
