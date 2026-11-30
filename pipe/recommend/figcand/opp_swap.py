"""Opponent-effect exploration: for every test team-match, keep our squad, player ratings, habits and nationalities as in that match, and run the recommender with the opponent replaced by every team of the same league and season (the actual opponent included).
Eleven of opponent o' = o''s starters in its last match before that date (label lineups); ratings as of our match date (PM.vecs(m, ·)).
The team terms (match conditions and team records) are also changed to fit the opponent: our side [our scoring record, o''s conceding record, Elo difference, home], opponent side [o''s scoring record, our conceding record, −Elo difference, away].
  Records and Elo of o' = o''s last team-match row before that date (team_terms_points_clear, pre-match values; one match old). Standardization uses the same training-period Scaler as the model.
  The same rule is used for every opponent (the actual one included). Chosen constants, nationality table v2, s_D option (a). 2025 = A_full (no set block), 2026 = B_full (with set block).
Output: <DATA_ROOT>/pipe/recommend/oppswap/oppswap_<season>.pkl (per case, the recommendation for each opponent), log logs/oppswap.log
python opp_swap.py [--tests A,B] [--limit N]
"""
import repo_paths as RP
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, f"{RP.REPO}/pipe/recommend")
from rcommon import OUT, ROOT_LAB, EXCL, log                               # noqa: E402
import train_points as TP                                                  # noqa: E402
import labels as mlabels                                                   # noqa: E402
from scorer import PointsModel                                             # noqa: E402
from recsys import recommend                                               # noqa: E402

LAB = ROOT_LAB / "labels"; G_ = {}


def build(te):
    PM = PointsModel(te, "prop")
    T = TP.load_team_terms(str(ROOT_LAB), "team_terms_points_clear", "pp_", "pc_", True)
    class _PI: pass
    PIs = _PI(); PIs.match_day = PM.match_day
    Pts = TP.load_points(str(ROOT_LAB), "points_clear"); excl = mlabels.read_match_list(str(EXCL))
    Gm, _, fit_m, val_m, te_m, _ = TP.team_matches(str(ROOT_LAB), te, excl, PIs, Pts)
    sc = TP.Scaler(TP.team_feats(T, [(m, int(Gm.loc[m, s])) for m in fit_m for s in ("home_team_id", "away_team_id")]))
    raw = pd.read_parquet(LAB / "team_terms_points_clear.parquet", columns=["match_id", "team_id", "opp_id", "date", "elo_team", "league", "season"])
    Ti = T.set_index(["match_id", "team_id"]); R = raw.copy(); R["date"] = R.date.astype(str).str[:10]
    # check: standardized values recomputed for the actual keys = the model's Fz
    k = next(iter(PM.Fz)); chk = float(np.abs(sc(TP.team_feats(T, [k]))[0] - PM.Fz[k]).max())
    lu = pd.read_parquet(LAB / "lineups.parquet", columns=["match_id", "team_id", "player_id", "started"]); g = pd.read_parquet(LAB / "games.parquet")
    lu = lu[lu.started]; lu["date"] = lu.match_id.map(dict(zip(g.match_id, g.date.astype(str).str[:10])))
    XI = {(int(m), int(t)): [int(p) for p in d.player_id] for (m, t), d in lu.groupby(["match_id", "team_id"])}
    return dict(PM=PM, Ti=Ti, R=R, sc=sc, XI=XI, lu_last=lu.groupby("team_id"), chk=chk, games=g)


def last_row(R, team, date):
    d = R[(R.team_id == team) & (R.date < date)]
    return None if not len(d) else d.sort_values(["date", "match_id"]).iloc[-1]


def zlin_from(PM, sc, F):
    Fz = torch.as_tensor(sc(F[None])[0][:, PM.tc], dtype=torch.float32)
    with torch.no_grad(): return torch.stack([tl.base + (Fz * tl.tw).sum(-1) for tl in PM.tails]).double()


def team_rows(B, m, t, o_act, o2, date):
    """Two raw feature arrays [5, 4], for our side and the opponent side (opponent o2)."""
    Ti, R = B["Ti"], B["R"]
    us = Ti.loc[(m, t)]; them_act = Ti.loc[(m, o_act)]; elo_t = float(R[(R.match_id == m) & (R.team_id == t)].elo_team.iloc[0])
    lr = last_row(R, o2, date)
    if lr is None: return None
    o_row = Ti.loc[(int(lr.match_id), o2)]; opp_of = int(lr.opp_id); pc_o2 = Ti.loc[(int(lr.match_id), opp_of)]
    PH = list(mlabels.PHS); own = lambda r: r[[f"own_{p}" for p in PH]].to_numpy(float); opp = lambda r: r[[f"opp_{p}" for p in PH]].to_numpy(float)
    elo_o = float(lr.elo_team); home = float(us.home)
    FA = np.stack([own(us), opp(pc_o2), np.full(5, elo_t - elo_o), np.full(5, home)], 1)
    FB = np.stack([own(o_row), opp(them_act), np.full(5, elo_o - elo_t), np.full(5, 1.0 - home)], 1)
    return FA, FB, int(lr.match_id)


def last_xi(B, team, date):
    gm = B["games"]; d = gm[((gm.home_team_id == team) | (gm.away_team_id == team)) & (gm.date.astype(str).str[:10] < date)].sort_values(["date", "match_id"])
    for m in d.match_id[::-1]:
        x = B["XI"].get((int(m), int(team)))
        if x and len(x) == 11: return x, int(m)
    return None, None


def one_case(i):
    r = G_["C"].iloc[i]; B = G_["B"]; PM = B["PM"]; m, t, o = int(r.match_id), int(r.team_id), int(r.opp_id); date = str(r.date)[:10]
    lg, ss = G_["LG"][m], G_["SS"][m]; teams = sorted(G_["TEAMS"][(lg, ss)] - {t})
    out = []
    for o2 in teams:
        tr = team_rows(B, m, t, o, o2, date); xi, mx = last_xi(B, o2, date)
        if tr is None or xi is None: continue
        FA, FB, mr = tr
        cs = PM.case(m, t, o, list(r.pool), xi, G_["sD"])
        cs.zA = zlin_from(PM, B["sc"], FA); cs.zB = zlin_from(PM, B["sc"], FB); cs.mu0A, cs.mu0B = torch.exp(cs.zA), torch.exp(cs.zB)
        res = recommend(r, cs, G_["ctx"], G_["const"], G_["ctx"]["LIB"]); rec = tuple(sorted(int(p) for p in res["rec"]))
        out.append(dict(opp=o2, actual=o2 == o, opp_xi_match=mx, team_row_match=mr, rec=rec, G=np.asarray(res["G"]), J=float(res["J"]), parts={k: float(v) for k, v in (res.get("parts") or {}).items()},
                        D=float(cs.dhat(np.array([[cs.idx[p] for p in rec]]))[0])))
    return dict(match_id=m, team_id=t, opp_id=o, date=date, league=lg, season=ss, coach=list(r.coach), pool=list(r.pool), res=out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tests", default="A,B"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    torch.set_num_threads(1); od = OUT / "oppswap"; od.mkdir(exist_ok=True); fh = open(OUT / "logs" / "oppswap.log", "a"); T0 = time.time()
    const = json.load(open(OUT / "grid" / "best_const.json")); sDj = json.load(open(OUT / "units" / "sD.json"))
    bio = pd.read_parquet(OUT / "nationality" / "player_bio_aug_20261119_v2.parquet"); FRN = set(bio[bio.foreign == 1].pid.astype(int))
    for te in a.tests.split(","):
        C = pd.read_pickle(OUT / "cases" / f"cases_{te}.pkl"); C = C[C.split == "test"].reset_index(drop=True)
        if a.limit: C = C.iloc[:a.limit].reset_index(drop=True)
        ctx = pd.read_pickle(OUT / "cases" / f"ctx_{te}.pkl"); ctx["FRN"] = FRN; B = build(te); g = B["games"]
        LG = dict(zip(g.match_id.astype(int), g.league)); SS = dict(zip(g.match_id.astype(int), g.season.astype(int)))
        TEAMS = {}
        for x in g.itertuples(): TEAMS.setdefault((x.league, int(x.season)), set()).update({int(x.home_team_id), int(x.away_team_id)})
        G_.update(C=C, B=B, ctx=ctx, const={**const, **{k: int(const[k]) for k in ("topk", "fcap", "max_iter")}}, sD=sDj[f"{te}_prop"]["sD"], LG=LG, SS=SS, TEAMS=TEAMS)
        log(f"=== {time.strftime('%F %T')} 상대 바꾸기 · 시험 {te} · 사례 {len(C)} · 팀 항 표준화 점검(실제 키 최대 차) {B['chk']:.1e} · 작업자 {os.environ.get('NW', 12)}", fh)
        with Pool(int(os.environ.get("NW", 12))) as pool: res = pool.map(one_case, range(len(C)), chunksize=2)
        season = int(C.season.iloc[0]); pd.to_pickle(res, od / f"oppswap_{season}{'_check' if a.limit else ''}.pkl")
        n_var = sum(len({x["rec"] for x in r["res"]}) > 1 for r in res)
        log(f"[{te} {season}] 사례 {len(res)} · 상대에 따라 추천이 바뀌는 팀-경기 {n_var} ({100 * n_var / max(len(res), 1):.1f}%) · {(time.time() - T0) / 60:.1f}분", fh)


if __name__ == "__main__":
    main()
