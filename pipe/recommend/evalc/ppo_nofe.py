#!/usr/bin/env python
"""Points per overlapping starter of Table 5 (first column), as defined in Section 4.2: the OLS slope of a team's league points
in a match on o_i, the number of starters the coach's eleven shares with the recommendation, without team-season fixed effects.

Same data, o_i, league points and bootstrap as evalc.py (its Boot, as_set, test_universe and fe_slope are reused):
  nofe  points = a + b * o_i                       (Table 5, Section 4.2)
  fe    points = a_team-season + b * o_i           (evalc.py column ppo; printed here as a check against its saved table)
Intervals: 95% team-season cluster bootstrap with the resampling matrix of evalc.py (default_rng([0, season]), 2,000 resamples);
the interval of the two-season average comes from the averaged per-season resamples.
Input: the recommendation dumps <rec-dir>/<family>_<season>.pkl (rec and coach elevens) and LAB/games.parquet (scores).
Output: <out>/ppo_nofe.json, keys <family>/<nofe|fe>/<2025|2026|avg>/{est,lo,hi,n}.

Run: python pipe/recommend/evalc/ppo_nofe.py --rec-dir <DATA_ROOT>/pipe/recommend_auxdfrn/rec_grid_auxdfrn --out <DATA_ROOT>/pipe/recommend_auxdfrn/evalc
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evalc as E  # noqa: E402

FAMS = ["vaepsum", "mins", "teambuilder", "rapm", "linear", "higformer", "prop"]
SEASONS = [2025, 2026]


def points():
    """League points (3, 1, 0) of every team-match, as in evalc.py."""
    g = pd.read_parquet(E.LAB / "games.parquet"); P = {}
    for r in g.itertuples(index=False):
        m, h, a, hs, as_ = int(r.match_id), int(r.home_team_id), int(r.away_team_id), int(r.home_score), int(r.away_score)
        P[(m, h)] = 3.0 if hs > as_ else 1.0 if hs == as_ else 0.0
        P[(m, a)] = 3.0 if as_ > hs else 1.0 if hs == as_ else 0.0
    return P


def slope_cells(x, y, cell, team, bt):
    """OLS slope of y = a_cell + b * x. Cells may cross team-seasons (no fixed effects = one cell). The team-season cluster
    bootstrap is exact: sums per (team-season, cell) are weighted by how often each team-season is drawn."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, cell, team = x[ok], y[ok], np.asarray(cell)[ok], np.asarray(team)[ok]
    x, y = x - x.mean(), y - y.mean()                                        # centring leaves the slope unchanged (numerical stability)
    ci_, _ = pd.factorize(cell); C = ci_.max() + 1; G = len(bt.teams)
    ti = np.array([bt.ix[t] for t in team])
    agg = lambda v: np.bincount(ti * C + ci_, weights=v, minlength=G * C).reshape(G, C)   # noqa: E731
    n, sx, sy, sxy, sxx = agg(np.ones_like(x)), agg(x), agg(y), agg(x * y), agg(x * x)

    def est(W):
        N, Sx, Sy, Sxy, Sxx = W @ n, W @ sx, W @ sy, W @ sxy, W @ sxx
        with np.errstate(divide="ignore", invalid="ignore"):
            cxy = Sxy - np.where(N > 0, Sx * Sy / np.where(N > 0, N, 1), 0)
            cxx = Sxx - np.where(N > 0, Sx * Sx / np.where(N > 0, N, 1), 0)
            return cxy.sum(1) / cxx.sum(1)
    return float(est(np.ones((1, G)))[0]), est(bt.CNT), int(len(x))


def ci(bs):
    lo, hi = np.nanpercentile(np.asarray(bs, float), [2.5, 97.5]); return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec-dir", default=str(E.PIPE / "recommend_auxdfrn" / "rec_grid_auxdfrn"))
    ap.add_argument("--out", default=str(E.PIPE / "recommend_auxdfrn" / "evalc"))
    ap.add_argument("--nboot", type=int, default=2000)
    a = ap.parse_args(); rec, out_dir = Path(a.rec_dir), Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    PTS = points(); R = {}
    for s in SEASONS:
        keys = E.test_universe(s, None)
        bt = E.Boot({k[1] for k in keys}, a.nboot, [0, s])
        for f in FAMS:
            rows = pd.read_pickle(rec / f"{f}_{s}.pkl")
            rows = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
            M = np.array([int(r["match_id"]) for r in rows]); TM = np.array([int(r["team_id"]) for r in rows])
            ks = list(zip(M.tolist(), TM.tolist()))
            assert set(ks) == set(keys) and len(ks) == len(keys), f"{f} {s}: test team-matches differ"
            o = np.array([len(E.as_set(r["rec"]) & E.as_set(r["coach"])) for r in rows], float)
            pts = np.array([PTS[k] for k in ks])
            R.setdefault(f, {})[s] = dict(nofe=slope_cells(o, pts, np.zeros(len(o), int), TM, bt), fe=E.fe_slope(o, pts, TM, TM, bt))
    out = {}
    for f in FAMS:
        out[f] = {}
        for spec in ("nofe", "fe"):
            (e25, b25, n25), (e26, b26, n26) = R[f][2025][spec], R[f][2026][spec]
            ba = (b25 + b26) / 2
            out[f][spec] = {"2025": dict(est=e25, lo=ci(b25)[0], hi=ci(b25)[1], n=n25), "2026": dict(est=e26, lo=ci(b26)[0], hi=ci(b26)[1], n=n26),
                            "avg": dict(est=(e25 + e26) / 2, lo=ci(ba)[0], hi=ci(ba)[1], n=n25 + n26)}
    json.dump(out, open(out_dir / "ppo_nofe.json", "w"), indent=1, default=float)
    sg = lambda v: f"+{v:.3f}" if v >= 0 else f"−{-v:.3f}"                     # noqa: E731
    for f in FAMS:
        d = out[f]["nofe"]["avg"]; c = out[f]["fe"]["avg"]["est"]
        print(f"{f:12s} points per overlapping starter {sg(d['est'])} [{sg(d['lo'])}, {sg(d['hi'])}]   (with team-season fixed effects {sg(c)})")
    print("->", out_dir / "ppo_nofe.json")


if __name__ == "__main__":
    main()
