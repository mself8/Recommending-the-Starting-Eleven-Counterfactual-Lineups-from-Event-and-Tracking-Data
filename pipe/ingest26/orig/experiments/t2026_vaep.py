"""2026 SPADL and standard VAEP (forward-only, plain difference), from the v1-format tree built by t2026_raw.

Steps
  1) Build the 2026 matches, SPADL, players and teams with the loader (vaep/core.py, the same functions as steps 1-3 of run_vaep).
  2) All-season view vaep_all/ = existing 2021-25 (<UPSTREAM_VAEP>/output, rows unchanged) + 2026 rows.
       games.csv · players.csv · teams.csv · spadl_all.parquet  (same columns and dtypes as before)
  3) Standard VAEP, the same rule as the forward-only folds of core.run_oof_vaep: for 2026, two XGBoost models trained on all 2021-25 matches (2,283)
     (same hyperparameters, 10-second labels, 16 feature functions) -> p_scores, p_concedes -> the plain-difference formula of t2425_vaep_plain.
     vaep_all/vaep_oof.parquet = t2425 vaep_full_fwd/vaep_oof.parquet (2021-25 rows unchanged) + 2026 rows.
     Reproduction check (CHECK25=1): the same code reruns the 2025 fold (trained on 2021-24) and compares it with the existing vaep_full_fwd 2025 probabilities.
  4) Real-season view vaep_view_real/ = games/players/teams of 2024 and 2025 (rows of the existing t2425 view unchanged) and 2026 + a spadl link (vaep_all).
     (Like the t2425 view it has no vaep_oof; standard VAEP reads vaep_all/vaep_oof.parquet explicitly.)
Outputs: OUT/vaep_all/ · OUT/vaep_view_real/ · OUT/vaep_2026_metrics.json · OUT/spadl_2026_errors.txt
Run: python -m experiments.t2026_vaep [--skip-spadl] [--nproc 16]
"""
from __future__ import annotations

import repo_paths as RP
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vaep")); sys.path.insert(0, str(ROOT / "vaep" / "lib"))
OUT = Path(os.environ.get("T26_OUT", f"{RP.UPSTREAM}/t2425_2026"))
MAINV = Path(f"{RP.UPSTREAM_VAEP}/output")
FWD = Path(f"{RP.UPSTREAM}/t2425/vaep_full_fwd/vaep_oof.parquet")
VIEW = Path(f"{RP.UPSTREAM}/t2425/vaep_view_real")
NJOBS = int(os.environ.get("XGB_NJOBS", 32))


def spadl_2026():
    import core as C
    tree = OUT / "raw-data-2026"
    loader = C.build_loader(tree)
    G = C.load_all_games(loader, ["KLEAGUE1", "KLEAGUE2"])
    G = G[G.season == "2026"].reset_index(drop=True)
    print(f"2026 경기 {len(G)} · 리그 {G.competition_name.value_counts().to_dict()}", flush=True)
    G2, A = C.convert_games_to_spadl(loader, G, verbose=True)
    bad = sorted(set(G.game_id) - set(G2.game_id))
    (OUT / "spadl_2026_errors.txt").write_text("\n".join(map(str, bad)) + ("\n" if bad else ""))
    T, P = C.load_players_and_teams(loader, G2)
    return G2, A, T, P


def write_all(G2, A, T, P):
    d = OUT / "vaep_all"; d.mkdir(parents=True, exist_ok=True)
    og = pd.read_csv(MAINV / "games.csv"); op = pd.read_csv(MAINV / "players.csv"); ot = pd.read_csv(MAINV / "teams.csv")
    g = G2.copy(); g["season"] = g.season.astype(int)
    g = g[og.columns.tolist()]
    g["game_date"] = pd.to_datetime(g.game_date).dt.strftime("%Y-%m-%d %H:%M:%S")
    games = pd.concat([og, g], ignore_index=True)
    assert games.game_id.is_unique
    p = P[op.columns.tolist()].copy()
    players = pd.concat([op, p], ignore_index=True)
    t_new = T[~T.team_id.isin(ot.team_id)][ot.columns.tolist()].drop_duplicates("team_id")
    teams = pd.concat([ot, t_new], ignore_index=True)
    games.to_csv(d / "games.csv", index=False); players.to_csv(d / "players.csv", index=False); teams.to_csv(d / "teams.csv", index=False)
    S = pd.read_parquet(MAINV / "spadl_all.parquet")
    new = pd.concat([a.assign(game_id=gid) for gid, a in A.items()], ignore_index=True)
    new = new[S.columns.tolist()]
    for c in S.columns: new[c] = new[c].astype(S[c].dtype)
    pd.concat([S, new], ignore_index=True).to_parquet(d / "spadl_all.parquet", index=False)
    print(f"vaep_all: 경기 {len(games):,} (2026 {len(g)}) · 선수행 {len(players):,} (2026 {len(p):,}) · 팀 {len(teams)} (+{len(t_new)}) · SPADL {len(S) + len(new):,} (2026 {len(new):,})", flush=True)


def _feat(task):
    import core as C
    gid, home, acts = task
    from threadpoolctl import threadpool_limits; threadpool_limits(1)
    X = C.compute_features(acts, home); Y = C.compute_labels(acts)
    meta = acts[["game_id", "action_id", "period_id", "time_seconds", "team_id", "player_id", "type_id", "result_id"]].copy()
    return gid, X, Y, meta


def features(games, S, nproc):
    by = {int(g): d.reset_index(drop=True) for g, d in S.groupby("game_id", sort=False)}
    tasks = [(int(r.game_id), int(r.home_team_id), by[int(r.game_id)]) for r in games.itertuples() if int(r.game_id) in by]
    t0 = time.time()
    with Pool(nproc) as pool: res = pool.map(_feat, tasks, chunksize=4)
    print(f"특징·레이블 {len(res):,}경기 {time.time() - t0:.0f}s", flush=True)
    return {r[0]: r[1] for r in res}, {r[0]: r[2] for r in res}, {r[0]: r[3] for r in res}


def train_xgb(X, y):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, eval_metric="logloss", enable_categorical=True, random_state=42, n_jobs=NJOBS)
    m.fit(X, y); return m


def fold(feats, labels, meta, tr, te, tag):
    from sklearn.metrics import roc_auc_score
    Xtr = pd.concat([feats[g] for g in tr]); Xte = pd.concat([feats[g] for g in te])
    out = pd.concat([meta[g] for g in te]).reset_index(drop=True); res = {"season": tag, "n_train_games": len(tr), "n_test_games": len(te)}
    t0 = time.time()
    for lab, col in (("scores", "scores_by_seconds"), ("concedes", "concedes_by_seconds")):
        ytr = pd.concat([labels[g][col] for g in tr]); yte = pd.concat([labels[g][col] for g in te])
        m = train_xgb(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
        out[f"p_{lab}"] = p; res[f"auc_{lab}"] = float(roc_auc_score(yte, p)); res[f"pos_rate_{lab}"] = float(yte.mean())
    print(f"[fold {tag}] 학습 {len(tr):,}경기 · 시험 {len(te):,}경기 · AUC 득점 {res['auc_scores']:.4f} 실점 {res['auc_concedes']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return out, res


def plain(A):
    """Plain difference as in t2425_vaep_plain: after a stable sort by (period, time) within each match, the difference from the previous probability."""
    A = A.sort_values(["game_id", "period_id", "time_seconds"], kind="stable").reset_index(drop=True)
    gp = A.groupby("game_id")
    A["offensive_value"] = A.p_scores - gp.p_scores.shift(1).fillna(0)
    A["defensive_value"] = gp.p_concedes.shift(1).fillna(0) - A.p_concedes
    A["vaep_value"] = A.offensive_value + A.defensive_value
    return A


def vaep(nproc, check25):
    d = OUT / "vaep_all"
    games = pd.read_csv(d / "games.csv"); S = pd.read_parquet(d / "spadl_all.parquet")
    feats, labels, meta = features(games, S, nproc)
    sea = games.set_index("game_id").season
    ids = {s: sorted(g for g in feats if sea[g] == s) for s in sorted(sea.unique())}
    # The train and test match sets are built **the same way as in core.run_oof_vaep (set intersection and its iteration order)**. The quantile sketch of XGBoost hist
    # is sensitive to row order, so sorted lists change the probabilities even on the same data (2025 fold: correlation 0.9995, max difference 0.51). This way the values match the existing ones bit for bit.
    sets = lambda cond: set(games[cond]["game_id"]) & set(feats.keys())
    metrics = {}
    if check25:
        o25, r25 = fold(feats, labels, meta, sets(games["season"] < 2025), sets(games["season"] == 2025), 2025)
        ref = pd.read_parquet(Path(str(FWD).replace("vaep_oof.parquet", "vaep_oof_coreformula.parquet")), columns=["game_id", "action_id", "p_scores", "p_concedes"])
        M = o25.merge(ref, on=["game_id", "action_id"], suffixes=("", "_ref"))
        r25["check_rows"] = len(M); r25["check_max_abs_diff"] = float(max((M.p_scores - M.p_scores_ref).abs().max(), (M.p_concedes - M.p_concedes_ref).abs().max()))
        r25["check_corr"] = float(np.corrcoef(M.p_scores, M.p_scores_ref)[0, 1])
        print(f"재현 점검 2025: 행 {len(M):,}/{len(o25):,} · 최대 |차| {r25['check_max_abs_diff']:.2e} · 상관 {r25['check_corr']:.6f}", flush=True)
        metrics["check_fold2025"] = r25
    o26, r26 = fold(feats, labels, meta, sets(games["season"] < 2026), sets(games["season"] == 2026), 2026)
    metrics["fold2026"] = r26
    o26 = plain(o26)
    F = pd.read_parquet(FWD)
    o26 = o26[F.columns.tolist()]
    for c in F.columns: o26[c] = o26[c].astype(F[c].dtype)
    pd.concat([F, o26], ignore_index=True).to_parquet(d / "vaep_oof.parquet", index=False)
    json.dump(metrics, open(OUT / "vaep_2026_metrics.json", "w"), indent=2)
    print(f"vaep_oof: 2021~25 {len(F):,} + 2026 {len(o26):,} → {d / 'vaep_oof.parquet'} · 2026 |vaep| 평균 {o26.vaep_value.abs().mean():.5f} (2025 {F[F.game_id.isin(ids[2025])].vaep_value.abs().mean():.5f})", flush=True)


def view_real():
    d = OUT / "vaep_view_real"; d.mkdir(parents=True, exist_ok=True); a = OUT / "vaep_all"
    g0 = pd.read_csv(VIEW / "games.csv"); p0 = pd.read_csv(VIEW / "players.csv")
    ga = pd.read_csv(a / "games.csv"); pa = pd.read_csv(a / "players.csv")
    g26 = ga[ga.season == 2026].copy(); g26["season_real"] = 2026
    g = pd.concat([g0, g26[g0.columns.tolist()]], ignore_index=True)
    p = pd.concat([p0, pa[pa.game_id.isin(set(g26.game_id))][p0.columns.tolist()]], ignore_index=True)
    g.to_csv(d / "games.csv", index=False); p.to_csv(d / "players.csv", index=False)
    pd.read_csv(a / "teams.csv").to_csv(d / "teams.csv", index=False)
    lk = d / "spadl_all.parquet"
    if not lk.exists(): lk.symlink_to(a / "spadl_all.parquet")
    print(f"vaep_view_real: 경기 {len(g):,} {g.season.value_counts().sort_index().to_dict()} · 선수행 {len(p):,}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-spadl", action="store_true"); ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--no-check25", action="store_true"); a = ap.parse_args()
    if not a.skip_spadl: write_all(*spadl_2026())
    vaep(a.nproc, not a.no_check25)
    view_real()
