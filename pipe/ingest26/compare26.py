#!/usr/bin/env python
"""Check that the values of the existing matches in the downstream26 results (new location) equal the existing outputs, and summarize the new
matches (ingest26, K League 1 and 2). Existing matches found only in the existing outputs (matches dropped at the tracking step because of
shifted coordinates) are listed separately as old_not_rerun.

  labels  existing matches used for the check: phase, frames, prob, pp, phase_smooth, phase_merge, phase_clear  ↔ model_data/pipe/labels
  det     events_v5 of the 271 existing 2026 matches ↔ model_data/det26_m2425
  po      all of po_2024 and po_2025, the existing-match rows of po_2026, the pc fit ↔ model_data/pipe/values/options
  runs    the existing-match rows of runs_2026 ↔ values/runs
  gk      all of gk_2024 and gk_2025, the existing-match rows of gk_2026 and of xgot_shots, the xGOT fit ↔ values/gk
events_dir (path of the detection folder) is a provenance record and is left out of the comparison (it should point to the new location).
Run: python compare26.py [step ...]   output OUT/downstream_check.json (appended step by step)
"""
import repo_paths as RP
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path(os.environ.get("INGEST26_OUT", f"{RP.DATA}/pipe/ingest26"))
LAB = Path(f"{RP.DATA}/pipe/labels"); DET = Path(f"{RP.DATA}/det26_m2425"); VAL = Path(f"{RP.DATA}/pipe/values")
NEW = [int(x) for x in open(OUT / "new_ids.txt").read().split()]


def same(a, b, drop=("events_dir",)):
    a = a.drop(columns=[c for c in drop if c in a.columns]).reset_index(drop=True)
    b = b.drop(columns=[c for c in drop if c in b.columns]).reset_index(drop=True)
    if list(a.columns) != list(b.columns): return f"열 다름 {sorted(set(a.columns) ^ set(b.columns))}"
    if len(a) != len(b): return f"행 수 {len(a)} vs {len(b)}"
    if a.equals(b): return "같음"
    try:                                                   # check whether only the order within equal keys differs (ties in the sort key)
        cols = [c for c in a.columns if a[c].dtype != object]
        a2 = a.sort_values(cols, kind="stable").reset_index(drop=True); b2 = b.sort_values(cols, kind="stable").reset_index(drop=True)
        if a2.equals(b2): return "같음(행 순서만 다름)"
    except Exception:
        pass
    bad = [c for c in a.columns if not a[c].equals(b[c])]
    return f"값 다름 {bad[:6]}"


def old_part(df, key="game_id"):
    return df[~df[key].isin(NEW)]


def canon_subset(A, B):
    """Reduce the existing output B to the existing matches present in the new result A. Matches found only in B (dropped at the tracking step) are returned separately."""
    g = set(old_part(A).game_id.unique()); return B[B.game_id.isin(g)], sorted(int(x) for x in set(B.game_id.unique()) - g)


def labels():
    st = pd.read_csv(OUT / "labels" / "phase_status.csv"); chk = [int(g) for g in st.match_id if int(g) not in set(NEW)]
    res = {}
    for g in chk:
        r = {}
        for d in ("phase", "frames", "pp", "phase_smooth", "phase_merge", "phase_clear"):
            r[d] = same(pd.read_parquet(OUT / "labels" / d / "2026" / f"{g}.parquet"), pd.read_parquet(LAB / d / "2026" / f"{g}.parquet"))
        r["prob"] = "같음" if np.array_equal(np.load(OUT / "labels" / "prob" / "2026" / f"{g}.npy"), np.load(LAB / "prob" / "2026" / f"{g}.npy")) else "다름"
        res[g] = r
    n = st[st.match_id.isin(NEW)]
    ph = pd.concat([pd.read_parquet(OUT / "labels" / "phase_clear" / "2026" / f"{g}.parquet") for g in n.match_id if (OUT / "labels" / "phase_clear" / "2026" / f"{g}.parquet").exists()])
    return dict(check_games=res, all_same=all(v == "같음" for r in res.values() for v in r.values()),
                new_status=n.status.str.split(" ").str[0].value_counts().to_dict(), new_models=n.label_model.value_counts().to_dict(),
                new_clear_phase_minutes_share=(ph.assign(d=ph.t_end - ph.t_start).groupby("phase").d.sum() / (ph.t_end - ph.t_start).sum()).round(3).to_dict())


def det():
    nd = OUT / "det26_m2425" / "sc_rep" / "events_v5"; od = DET / "sc_rep" / "events_v5"
    old_all = sorted(int(f[:-8]) for f in os.listdir(od) if f.endswith(".parquet"))
    old = [g for g in old_all if (nd / f"{g}.parquet").exists()]; missing = [g for g in old_all if g not in set(old)]
    diff = {}
    for g in old:
        r = same(pd.read_parquet(nd / f"{g}.parquet"), pd.read_parquet(od / f"{g}.parquet"))
        if r != "같음": diff[g] = r
    S = pd.read_csv(OUT / "det26_m2425" / "match_status_v5.csv"); So = pd.read_csv(DET / "match_status_v5.csv")
    cols = [c for c in So.columns if c not in ("sec", "status")]
    M = So.merge(S, on="game_id", suffixes=("", "_new"))
    st_same = bool(all((M[c] == M[c + "_new"]).all() for c in cols if c != "game_id"))
    n = S[S.game_id.isin(NEW)]; o = S[~S.game_id.isin(NEW)]
    per = {k: (round(float(n[k].mean()), 1), round(float(So[k].mean()), 1)) for k in ("n_obe", "n_po", "n_obr")}
    return dict(old_games=len(old), old_identical=len(old) - len(diff), old_diff=dict(list(diff.items())[:20]), old_not_rerun=missing, status_counts_same=st_same,
                new_games=int(len(n)), new_status=n.status.str.split(" ").str[0].value_counts().to_dict(), per_game_new_vs_old=per,
                recomputed_old=int(len(o)))


def po():
    o = OUT / "values" / "options"; c = VAL / "options"; r = {}
    for s in (2024, 2025):
        r[f"po_{s}"] = same(pd.read_parquet(o / f"po_{s}.parquet"), pd.read_parquet(c / f"po_{s}.parquet"))
    A = pd.read_parquet(o / "po_2026.parquet"); B = pd.read_parquet(c / "po_2026.parquet")
    Bs, miss = canon_subset(A, B); r["po_2026_old_rows"] = same(old_part(A), Bs); r["po_2026_old_not_rerun"] = miss
    Ar = pd.read_parquet(o / "po_raw_2026.parquet"); Brs, _ = canon_subset(Ar, pd.read_parquet(c / "po_raw_2026.parquet"))
    r["po_raw_2026_old_rows"] = same(old_part(Ar), Brs)
    fa = json.load(open(o / "pc_fit.json"))["fits"]; fb = json.load(open(c / "pc_fit.json"))["fits"]
    r["pc_fit"] = "같음" if fa == fb else f"다름 {fa} vs {fb}"
    n = A[A.game_id.isin(NEW)]; k = n[~n.excl_received & ~n.excl_run]; ko = B[~B.excl_received & ~B.excl_run]
    r["new"] = dict(games=int(n.game_id.nunique()), rows=int(len(n)), kept_per_game=round(len(k) / max(n.game_id.nunique(), 1)),
                    kept_per_game_old=round(len(ko) / B.game_id.nunique()), mean_value=round(float(k.value.mean()), 4), mean_value_old=round(float(ko.value.mean()), 4),
                    player_id_bridged=round(float(n.player_id.notna().mean()), 4))
    return r


def runs():
    o = OUT / "values" / "runs"; c = VAL / "runs"
    A = pd.read_parquet(o / "runs_2026.parquet"); B = pd.read_parquet(c / "runs_2026.parquet")
    n = A[A.game_id.isin(NEW)]
    st = pd.read_csv(o / "status_2026.csv")
    Bs, miss = canon_subset(A, B)
    return dict(runs_2026_old_rows=same(old_part(A), Bs), runs_2026_old_not_rerun=miss, new=dict(games=int(n.game_id.nunique()), runs=int(len(n)), per_game=round(len(n) / max(n.game_id.nunique(), 1)),
                per_game_old=round(len(B) / B.game_id.nunique()), mean_value=round(float(n.value.mean()), 5), mean_value_old=round(float(B.value.mean()), 5),
                player_id_bridged=round(float(n.player_id.notna().mean()), 4)), status=st.status.str.split(" ").str[0].value_counts().to_dict())


def gk():
    o = OUT / "values" / "gk"; c = VAL / "gk"; r = {}
    for s in (2024, 2025):
        r[f"gk_{s}"] = same(pd.read_parquet(o / f"gk_{s}.parquet"), pd.read_parquet(c / f"gk_{s}.parquet"))
    A = pd.read_parquet(o / "gk_2026.parquet"); B = pd.read_parquet(c / "gk_2026.parquet")
    r["gk_2026_old_rows"] = same(old_part(A), B)
    r["xgot_shots_old_rows"] = same(old_part(pd.read_parquet(o / "xgot_shots.parquet")), pd.read_parquet(c / "xgot_shots.parquet"))
    fa = json.load(open(o / "xgot_fit.json"))["seasons"]; fb = json.load(open(c / "xgot_fit.json"))["seasons"]
    r["xgot_fit_2021_2025"] = "같음" if all(fa[s] == fb[s] for s in ("2021", "2022", "2023", "2024", "2025")) else "다름"
    r["xgot_fit_2026_coef"] = "같음" if (fa["2026"].get("coef"), fa["2026"].get("intercept")) == (fb["2026"].get("coef"), fb["2026"].get("intercept")) else "다름"
    n = A[A.game_id.isin(NEW)]
    r["new"] = dict(games=int(n.game_id.nunique()), rows=int(len(n)), by_row=n.row_id.value_counts().sort_index().to_dict(),
                    g01_mean=round(float(n[n.row_id == "G01"].value.mean()), 4), g01_mean_old=round(float(B[B.row_id == "G01"].value.mean()), 4))
    return r


if __name__ == "__main__":
    steps = sys.argv[1:] or ["labels", "det", "po", "runs", "gk"]
    f = OUT / "downstream_check.json"; d = json.load(open(f)) if f.exists() else {}
    for s in steps:
        d[s] = {"labels": labels, "det": det, "po": po, "runs": runs, "gk": gk}[s]()
        print(s, json.dumps(d[s], ensure_ascii=False, default=str)[:1500], flush=True)
    json.dump(d, open(f, "w"), ensure_ascii=False, indent=1, default=str)
