#!/usr/bin/env python
"""Check of the bundling step (ingest26): do the values of the existing matches in the outputs at the new location equal the existing outputs?

Labels (labels26 ↔ labels)
  match-level tables (games, lineups, attempts_clear, points_clear, _seg, _poss): are the existing matches, except the 4 with shifted
    coordinates, the same? For attempts, the n_pen column added later at the label step exists only in the new version, so it is left out.
  team terms (team_terms_clear, elo, exp_share_clear, team_terms_points_clear)
    control version (control_add_new = existing outputs + new matches): all rows of the existing matches must be the same (adding new matches
    leaves the team terms of earlier matches unchanged).
    main version (the shifted-coordinate matches dropped at the tracking step): the existing rows that changed are counted by league and date
    (the effect of that exclusion).
Tensor (tensor26/units, tensor_v2_26 ↔ tensor/units, tensor_v2): are the unit tables and the cells, scalars and index of the existing matches
  (except the 4 shifted-coordinate matches) bit-identical?
Run: python compare_bundle26.py labels | tensor   (output appended to ingest26/bundle_check.json)
"""
import repo_paths as RP
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

I = Path(f"{RP.DATA}/pipe/ingest26")
LAB = Path(f"{RP.DATA}/pipe/labels"); L26 = Path(f"{RP.DATA}/pipe/labels26"); CTRL = L26 / "control_add_new"
TEN = Path(f"{RP.DATA}/pipe/tensor"); TV2 = Path(f"{RP.DATA}/pipe/tensor_v2")
T26 = Path(f"{RP.DATA}/pipe/tensor26"); TV26 = Path(f"{RP.DATA}/pipe/tensor_v2_26")
NEW = {int(x) for x in open(I / "new_ids.txt").read().split()}
SHIFT = {219267, 219268, 219376, 219380, 219454}


def same(a, b, key=None, drop=()):
    a = a.drop(columns=[c for c in drop if c in a.columns]); b = b.drop(columns=[c for c in drop if c in b.columns])
    if set(a.columns) != set(b.columns): return f"열 다름 {sorted(set(a.columns) ^ set(b.columns))}"
    a = a[list(b.columns)]
    if key: a = a.sort_values(key, kind="stable"); b = b.sort_values(key, kind="stable")
    a = a.reset_index(drop=True); b = b.reset_index(drop=True)
    if len(a) != len(b): return f"행 수 {len(a)} vs {len(b)}"
    if a.equals(b): return "같음"
    bad = [c for c in a.columns if not a[c].equals(b[c])]
    return f"값 다름 {bad[:8]}"


def diff_rows(A, B, key, cols):
    """Rows whose values differ after matching on the key (NaN counts as equal to NaN)."""
    M = B.merge(A, on=key, how="left", suffixes=("", "_n"), indicator=True)
    d = np.zeros(len(M), bool)
    for c in cols:
        x, y = M[c], M[c + "_n"]
        eq = (x == y) | (x.isna() & y.isna())
        d |= ~eq.to_numpy()
    d |= (M._merge != "both").to_numpy()
    return M[d]


def labels():
    r = {}
    for f, key in (("games.parquet", ["match_id"]), ("lineups.parquet", ["match_id", "team_id", "on_period", "on_t", "api_pid"]),
                   ("attempts_clear.parquet", ["attempt_id"]), ("points_clear.parquet", ["match_id", "team_id"]),
                   ("points_clear_seg.parquet", ["attempt_id", "k"]), ("points_clear_poss.parquet", ["match_id", "team_id", "poss_id"])):
        A = pd.read_parquet(L26 / f); B = pd.read_parquet(LAB / f)
        a = A[~A.match_id.isin(NEW | SHIFT)]; b = B[~B.match_id.isin(NEW | SHIFT)]
        r[f"{f} 기존 경기(좌표 밀림 제외)"] = same(a, b, key, drop=("n_pen",))
        r[f"{f} 신규 경기 행"] = int(A.match_id.isin(NEW).sum())
        if f in ("games.parquet", "lineups.parquet"):
            so = SHIFT - NEW; a4 = A[A.match_id.isin(so)]; b4 = B[B.match_id.isin(so)]
            r[f"{f} 좌표 밀림 기존 4경기"] = dict(rows=(len(a4), len(b4)), result=same(a4, b4, key),
                                              has_tracking=(a4.has_tracking.tolist(), b4.has_tracking.tolist()) if "has_tracking" in a4 else None)
    key = ["match_id", "team_id"]
    for f in ("team_terms_clear.parquet", "exp_share_clear.parquet", "team_terms_points_clear.parquet", "elo.parquet"):
        B = pd.read_parquet(LAB / f); k = ["match_id"] if f == "elo.parquet" else key
        C = pd.read_parquet(CTRL / f); r[f"대조판 {f} 기존 행"] = same(C[C.match_id.isin(set(B.match_id))], B, k)
        A = pd.read_parquet(L26 / f)
        cols = [c for c in B.columns if c not in k]
        D = diff_rows(A, B, k, cols)
        g = pd.read_parquet(L26 / "games.parquet")[["match_id", "league", "date"]]
        D = D[k].merge(g, on="match_id", how="left")
        r[f"본판 {f} 기존 행 중 다른 행"] = dict(rows=int(len(D)), of=int(len(B)), by_league=D.league.value_counts().to_dict(),
                                              first_date=str(D.date.min()) if len(D) else None, k1_rows=int((D.league == "K-LEAGUE1").sum()))
    return r


def tensor():
    r = {}
    for s in (2024, 2025, 2026):
        od = TEN / "units" / str(s); nd = T26 / "units" / str(s)
        old = sorted(int(f[:-8]) for f in os.listdir(od) if f.endswith(".parquet"))
        chk = [g for g in old if g not in SHIFT]; bad = []; miss = []
        for g in chk:
            if not (nd / f"{g}.parquet").exists(): miss.append(g); continue
            if not pd.read_parquet(nd / f"{g}.parquet").equals(pd.read_parquet(od / f"{g}.parquet")): bad.append(g)
        newn = len([f for f in os.listdir(nd) if f.endswith(".parquet") and int(f[:-8]) in NEW]) if nd.exists() else 0
        r[f"units {s}"] = dict(old=len(chk), same=len(chk) - len(bad) - len(miss), diff=bad[:10], missing=miss[:10], new=newn)
        for f in ("cells.parquet", "scalars.parquet", "index.parquet"):
            A = pd.read_parquet(TV26 / str(s) / f); B = pd.read_parquet(TV2 / str(s) / f)
            a = A[~A.match_id.isin(NEW)].reset_index(drop=True); b = B[~B.match_id.isin(SHIFT)].reset_index(drop=True)
            r[f"tensor {s} {f} 기존 경기"] = same(a, b)
            r[f"tensor {s} {f} 신규 경기 행"] = int(A.match_id.isin(NEW).sum())
        r[f"tensor {s} 좌표 밀림 기존 경기(tensor_v2 에만 있음)"] = sorted(int(g) for g in set(pd.read_parquet(TV2 / str(s) / "index.parquet").match_id) & SHIFT)
        r[f"rows.json {s} 같음"] = json.load(open(TV26 / str(s) / "rows.json")) == json.load(open(TV2 / str(s) / "rows.json"))
    return r


if __name__ == "__main__":
    f = I / "bundle_check.json"; d = json.load(open(f)) if f.exists() else {}
    for step in sys.argv[1:]:
        d[step] = {"labels": labels, "tensor": tensor}[step]()
        for k, v in d[step].items(): print(f"{k}: {v}", flush=True)
    json.dump(d, open(f, "w"), ensure_ascii=False, indent=1, default=str)
