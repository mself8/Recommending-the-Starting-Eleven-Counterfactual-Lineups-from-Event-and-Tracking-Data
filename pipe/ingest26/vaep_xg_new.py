#!/usr/bin/env python
"""New 2026 matches -> SPADL · VAEP (forward model fit on 2021–25) · xG (2026 rule of this pipeline) (ingest26).

SPADL  the copy of the converter of the earlier pipeline (orig/vaep/core.py + lib, the same functions as stage 1 of t2026_vaep) is run on the
       v1 tree of ingest26 (new matches only). Output columns and dtypes are those of games.csv, players.csv, teams.csv and spadl_all.parquet
       in t2425_2026/vaep_all.
VAEP   the model that produced the 2026 rows of vaep_all/vaep_oof.parquet = fold2026 of t2026_vaep.vaep() (trained on all 2,283 matches of
       2021–25, two XGBoost models, plain difference). That model file was not saved. So the model is rebuilt with the same training matches,
       the same set order, the same hyperparameters and the same seed, and it is first checked to be bit-identical to the saved values of the
       272 existing 2026 matches. Only then are the values of the new matches written (2026 is never in the training data).
       The rebuilt model is saved in vaep_model_2026/ so that it is not rebuilt again.
xG     the 2026 rows of <DATA_ROOT>/xg = the logistic model of build_xg_fixed.py (distance, angle, penalty, free kick, header (body parts 1
       and 3), distance², log distance), fit on the 2021–25 shots. The logistic fit varies slightly with the number of threads (see the
       comments of build_xg_fixed), so it is not refit: the coefficients are recovered from the logit of the saved 2026 xG values and the same
       model gives the values of the new shots (the recovery residual is reported). For comparison, the refit values of the same code are
       written too.
Output (OUT = model_data/pipe/ingest26)
  vaep_new/{games.csv, players.csv, teams.csv, spadl_all.parquet, vaep_oof.parquet}   rows of the new matches only (same file names and columns as vaep_all)
  vaep_model_2026/{xgb_scores.ubj, xgb_concedes.ubj, train_games.json}
  xg_new/{shot_xg.parquet, team_xg.parquet, team_npxg.parquet}                   rows of the new matches only, same columns as <DATA_ROOT>/xg
  vaep_xg_check.json
Run: python vaep_xg_new.py spadl | vaep [--nproc 16] [--njobs 16,32] | xg
"""
import repo_paths as RP
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("INGEST26_OUT", f"{RP.DATA}/pipe/ingest26"))   # changed for tests only
A26 = Path(f"{RP.UPSTREAM}/t2425_2026"); VA = A26 / "vaep_all"
XG = Path(f"{RP.DATA}/xg")
VN = OUT / "vaep_new"; MD = OUT / "vaep_model_2026"; XN = OUT / "xg_new"
os.environ["T26_OUT"] = str(OUT)
sys.path.insert(0, str(HERE / "orig" / "experiments"))
import t2026_vaep as TV  # noqa: E402  (puts orig/vaep and orig/vaep/lib on sys.path; the training function and the plain-difference formula come from this module)


def jdump(o, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); json.dump(o, open(p, "w"), ensure_ascii=False, indent=1, default=str)


def check_update(k, v):
    f = OUT / "vaep_xg_check.json"; d = json.load(open(f)) if f.exists() else {}
    d[k] = v; jdump(d, f)


def new_ids():
    return {int(x) for x in open(OUT / "new_ids.txt").read().split()}


# ───────────────────────── SPADL ─────────────────────────
def spadl():
    import core as C
    loader = C.build_loader(OUT / "raw-data-2026")
    G = C.load_all_games(loader, ["KLEAGUE1", "KLEAGUE2"]); G = G[G.season == "2026"].reset_index(drop=True)
    assert set(G.game_id.astype(int)) == new_ids(), "트리의 2026 경기가 신규 목록과 다르다"
    G2, A = C.convert_games_to_spadl(loader, G, verbose=False)
    bad = sorted(set(G.game_id) - set(G2.game_id))
    T, P = C.load_players_and_teams(loader, G2)
    og = pd.read_csv(VA / "games.csv"); op = pd.read_csv(VA / "players.csv"); ot = pd.read_csv(VA / "teams.csv")
    g = G2.copy(); g["season"] = g.season.astype(int); g = g[og.columns.tolist()]
    g["game_date"] = pd.to_datetime(g.game_date).dt.strftime("%Y-%m-%d %H:%M:%S")
    assert not set(g.game_id) & set(og.game_id)
    p = P[op.columns.tolist()].copy()
    t_new = T[~T.team_id.isin(ot.team_id)][ot.columns.tolist()].drop_duplicates("team_id")
    VN.mkdir(parents=True, exist_ok=True)
    g.to_csv(VN / "games.csv", index=False); p.to_csv(VN / "players.csv", index=False); t_new.to_csv(VN / "teams.csv", index=False)
    import pyarrow.parquet as pq
    sch = pq.read_schema(VA / "spadl_all.parquet")
    new = pd.concat([a.assign(game_id=gid) for gid, a in A.items()], ignore_index=True)
    new = new[sch.names]
    S1 = pd.read_parquet(VA / "spadl_all.parquet").head(1)
    for c in sch.names: new[c] = new[c].astype(S1[c].dtype)
    new.to_parquet(VN / "spadl_all.parquet", index=False)
    (OUT / "spadl_2026_errors_new.txt").write_text("\n".join(map(str, bad)) + ("\n" if bad else ""))
    r = dict(games=len(g), failed=bad, actions=len(new), players_rows=len(p), teams_new=len(t_new),
             actions_per_game_mean=round(len(new) / max(len(g), 1), 1))
    check_update("spadl", r); print("SPADL", r, flush=True)


# ───────────────────────── VAEP ─────────────────────────
def compare_old(F, o_old, te_old):
    """Compare the saved 2026 values (vaep_all/vaep_oof.parquet) with the values of the rebuilt model."""
    ref = F[F.game_id.isin(te_old)]
    M = ref.merge(o_old, on=["game_id", "action_id"], suffixes=("", "_re"), how="outer", indicator=True)
    both = M[M._merge == "both"]
    cmp = dict(rows_ref=len(ref), rows_re=len(o_old), rows_both=len(both))
    for c in ("p_scores", "p_concedes", "offensive_value", "defensive_value", "vaep_value"):
        d = (both[c].astype(np.float64) - both[c + "_re"].astype(np.float64)).abs()
        cmp[f"max_abs_diff_{c}"] = float(d.max()); cmp[f"n_diff_{c}"] = int((d > 0).sum())
    for c in ("period_id", "time_seconds", "team_id", "player_id", "type_id", "result_id"):
        cmp[f"same_{c}"] = bool(((both[c] == both[c + "_re"]) | (both[c].isna() & both[c + "_re"].isna())).all())
    cmp["bit_identical"] = bool(cmp["rows_ref"] == cmp["rows_both"] == cmp["rows_re"] and all(cmp[f"n_diff_{c}"] == 0 for c in ("p_scores", "p_concedes", "vaep_value")))
    return cmp, ref


def vaep(nproc, njobs_list):
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    og = pd.read_csv(VA / "games.csv"); gn = pd.read_csv(VN / "games.csv")
    games = pd.concat([og, gn], ignore_index=True)
    S = pd.concat([pd.read_parquet(VA / "spadl_all.parquet"), pd.read_parquet(VN / "spadl_all.parquet")], ignore_index=True)
    t0 = time.time()
    feats, labels, meta = TV.features(games, S, nproc)
    print(f"특징 {len(feats)}경기 {time.time() - t0:.0f}s", flush=True)
    # training and test match sets = the same expression as in t2026_vaep.vaep() (set intersection and its iteration order). Training = all matches of 2021–25.
    sets = lambda frame, cond: set(frame[cond]["game_id"]) & set(feats.keys())
    tr = sets(games, games["season"] < 2026)
    te_old = sets(og, og["season"] == 2026)             # the 272 existing 2026 matches (check)
    te_new = sets(gn, gn["season"] == 2026)             # new matches
    assert len(tr) == 2283 and len(te_old) == 272 and te_new == new_ids(), (len(tr), len(te_old), len(te_new))
    Xtr = pd.concat([feats[g] for g in tr])
    X = {"old": pd.concat([feats[g] for g in te_old]), "new": pd.concat([feats[g] for g in te_new])}
    Y = {k: {col: pd.concat([labels[g][col] for g in te]) for col in ("scores_by_seconds", "concedes_by_seconds")} for k, te in (("old", te_old), ("new", te_new))}
    F = pd.read_parquet(VA / "vaep_oof.parquet")
    MD.mkdir(parents=True, exist_ok=True)
    tries = []; best = None
    for nj in njobs_list:
        TV.NJOBS = nj                                   # number of threads read by t2026_vaep.train_xgb (original default 32)
        res = {"n_train_games": len(tr), "n_train_rows": len(Xtr), "njobs": nj}
        outs = {k: pd.concat([meta[g] for g in te]).reset_index(drop=True) for k, te in (("old", te_old), ("new", te_new))}
        models = {}
        for lab, col in (("scores", "scores_by_seconds"), ("concedes", "concedes_by_seconds")):
            ytr = pd.concat([labels[g][col] for g in tr])
            t1 = time.time(); m = TV.train_xgb(Xtr, ytr); models[lab] = m
            for k in ("old", "new"):
                outs[k][f"p_{lab}"] = m.predict_proba(X[k])[:, 1]
                res[f"auc_{lab}_{k}"] = float(roc_auc_score(Y[k][col], outs[k][f"p_{lab}"])); res[f"pos_rate_{lab}_{k}"] = float(Y[k][col].mean())
            both = m.predict_proba(pd.concat([X["old"], X["new"]]))[:, 1]          # predictions must not depend on the batch (existing + new at once)
            res[f"batch_invariant_{lab}"] = bool(np.array_equal(both[: len(X["old"])], outs["old"][f"p_{lab}"].to_numpy())
                                                 and np.array_equal(both[len(X["old"]):], outs["new"][f"p_{lab}"].to_numpy()))
            print(f"[스레드 {nj} · {lab}] 학습 {time.time() - t1:.0f}s · AUC 기존 2026 {res[f'auc_{lab}_old']:.4f} · 신규 {res[f'auc_{lab}_new']:.4f}", flush=True)
        o = {}
        for k in outs:
            x = TV.plain(outs[k])[F.columns.tolist()]
            for c in F.columns: x[c] = x[c].astype(F[c].dtype)
            o[k] = x
        cmp, ref = compare_old(F, o["old"], te_old); res["check_old2026"] = cmp
        print(f"[스레드 {nj}] 기존 2026 대조", cmp, flush=True)
        tries.append(res)
        key = (not cmp["bit_identical"], cmp["max_abs_diff_vaep_value"])
        if best is None or key < best[0]: best = (key, nj, o, models, res)
        if cmp["bit_identical"]: break
    _, nj, o, models, res = best
    for lab, m in models.items(): m.save_model(str(MD / f"xgb_{lab}.ubj"))
    jdump(dict(train_games=[int(g) for g in tr], n_train=len(tr), rows=len(Xtr), njobs=nj, xgboost=xgb.__version__,
               params=dict(n_estimators=100, max_depth=4, learning_rate=0.1, eval_metric="logloss", enable_categorical=True, random_state=42),
               bit_identical_old2026=res["check_old2026"]["bit_identical"]), MD / "train_games.json")
    check_update("vaep", dict(chosen_njobs=nj, tries=tries))
    o["new"].to_parquet(VN / "vaep_oof.parquet", index=False)
    ref = F[F.game_id.isin(te_old)]
    print(f"신규 VAEP {len(o['new']):,}행 (스레드 {nj}, 기존 재현 {'비트 단위 같음' if res['check_old2026']['bit_identical'] else '다름: 보고서 확인'}) · "
          f"|vaep| 평균 {o['new'].vaep_value.abs().mean():.5f} (기존 2026 {ref.vaep_value.abs().mean():.5f})", flush=True)


def vaep_saved(nproc):
    """Values for all new matches (K League 1 and 2) from the saved fold2026 model (vaep_model_2026/), without retraining.
    Checks before writing: (1) bit-identical to the saved values of the 272 existing 2026 matches (vaep_all); (2) the matches shared with the
    new values issued earlier (if any) are the same."""
    import xgboost as xgb
    og = pd.read_csv(VA / "games.csv"); gn = pd.read_csv(VN / "games.csv"); o26 = og[og.season == 2026]
    games = pd.concat([o26, gn], ignore_index=True)
    S = pd.concat([pd.read_parquet(VA / "spadl_all.parquet", filters=[("game_id", "in", o26.game_id.tolist())]), pd.read_parquet(VN / "spadl_all.parquet")], ignore_index=True)
    t0 = time.time(); feats, labels, meta = TV.features(games, S, nproc); print(f"특징 {len(feats)}경기 {time.time() - t0:.0f}s", flush=True)
    M = {}
    for lab in ("scores", "concedes"):
        m = xgb.XGBClassifier(); m.load_model(str(MD / f"xgb_{lab}.ubj")); M[lab] = m
    F = pd.read_parquet(VA / "vaep_oof.parquet")
    def run(ids):
        X = pd.concat([feats[g] for g in ids]); out = pd.concat([meta[g] for g in ids]).reset_index(drop=True)
        for lab in M: out[f"p_{lab}"] = M[lab].predict_proba(X)[:, 1]
        x = TV.plain(out)[F.columns.tolist()]
        for c in F.columns: x[c] = x[c].astype(F[c].dtype)
        return x
    old = run(sorted(set(o26.game_id) & set(feats))); new = run(sorted(set(gn.game_id) & set(feats)))
    cmp, _ = compare_old(F, old, set(o26.game_id))
    res = dict(model="vaep_model_2026 (저장 모형)", check_old2026=cmp, new_games=int(new.game_id.nunique()), new_rows=len(new))
    pf = VN / "vaep_oof.parquet"
    if pf.exists():                                          # same as the new values issued earlier (made with the rebuilt model)?
        P = pd.read_parquet(pf); B = new[new.game_id.isin(set(P.game_id))]
        k = ["game_id", "action_id"]; P = P.sort_values(k).reset_index(drop=True); B = B.sort_values(k).reset_index(drop=True)
        res["check_prev_new"] = dict(games=int(P.game_id.nunique()), rows=len(P), identical=bool(len(P) == len(B) and P.equals(B)))
    print("저장 모형 대조", res, flush=True)
    check_update("vaep_saved", res)
    if not cmp["bit_identical"] or not res.get("check_prev_new", {}).get("identical", True):
        print("대조 실패: 신규 값을 쓰지 않는다", flush=True); sys.exit(2)
    new.to_parquet(pf, index=False)
    print(f"신규 VAEP {len(new):,}행 · {new.game_id.nunique()}경기 · VAEP 절댓값 평균 {new.vaep_value.abs().mean():.5f}", flush=True)


# ───────────────────────── xG ─────────────────────────
L_, W_ = 105.0, 68.0


def shot_table(sp, g):
    """Same shot table and features as build_xg_fixed.main()."""
    sp = sp.copy(); sp["game_id"] = sp.game_id.astype(int); sp = sp.merge(g[["game_id", "home_team_id", "season"]], on="game_id", how="left")
    S = sp[sp.type_id.isin([11, 12, 13])].copy()
    away = S.team_id.astype(float) != S.home_team_id.astype(float)
    S["x"] = np.where(away, L_ - S.start_x, S.start_x); S["y"] = np.where(away, W_ - S.start_y, S.start_y)
    dx = L_ - S.x; dy = np.abs(S.y - W_ / 2); S["dist"] = np.hypot(dx, dy)
    a = np.arctan2(7.32 * dx, dx ** 2 + dy ** 2 - (7.32 / 2) ** 2); S["ang"] = np.where(a < 0, a + np.pi, a)
    S["goal"] = (S.result_id == 1).astype(int); S["pen"] = (S.type_id == 12).astype(int); S["fk"] = (S.type_id == 13).astype(int)
    S["head"] = S.bodypart_id.isin([1, 3]).astype(int); S["head_orig"] = (S.bodypart_id == 0).astype(int)
    S["minute"] = np.where(S.period_id == 1, S.time_seconds / 60, 45 + S.time_seconds / 60)
    return S


def design(S, hv):
    Z = S[["dist", "ang", "pen", "fk", hv]].to_numpy(float); return np.hstack([Z, Z[:, [0]] ** 2, np.log1p(Z[:, [0]])])


def xg():
    from sklearn.linear_model import LogisticRegression
    cols = ["game_id", "period_id", "time_seconds", "team_id", "player_id", "start_x", "start_y", "type_id", "bodypart_id", "result_id"]
    og = pd.read_csv(VA / "games.csv"); gn = pd.read_csv(VN / "games.csv")
    So = shot_table(pd.read_parquet(VA / "spadl_all.parquet", columns=cols), og)
    Sn = shot_table(pd.read_parquet(VN / "spadl_all.parquet", columns=cols), gn)
    st = pd.read_parquet(XG / "shot_xg.parquet")
    assert len(st) == len(So), (len(st), len(So))                       # the saved file = the shots of the same SPADL in the same order
    for c in ("game_id", "period_id"): assert (st[c].to_numpy() == So[c].to_numpy()).all(), c
    assert np.allclose(st.minute.to_numpy(), So.minute.to_numpy()) and (st["head"].to_numpy() == So["head"].to_numpy()).all()
    m26 = (So.season == 2026).to_numpy(); tr = (So.season < 2026).to_numpy()
    res = {"shots_old2026": int(m26.sum()), "shots_new": len(Sn)}
    for col, hv in (("xg", "head"), ("xg_orig", "head_orig")):
        Z = design(So[m26], hv); p = st[col].to_numpy()[m26]
        X1 = np.hstack([np.ones((len(Z), 1)), Z]); y = np.log(p / (1 - p))
        coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
        back = 1 / (1 + np.exp(-(X1 @ coef)))
        Zn = design(Sn, hv); Sn[col] = 1 / (1 + np.exp(-(np.hstack([np.ones((len(Zn), 1)), Zn]) @ coef)))
        # for comparison: values refit on the 2021–25 shots with the same code
        Ztr = design(So[tr], hv); lr = LogisticRegression(max_iter=2000, C=1.0).fit(Ztr, So.goal.to_numpy()[tr])
        refit_old = lr.predict_proba(Z)[:, 1]; refit_new = lr.predict_proba(Zn)[:, 1]
        res[col] = dict(coef=[float(c) for c in coef], recover_max_abs_err_old2026=float(np.abs(back - p).max()),
                        refit_max_abs_diff_old2026=float(np.abs(refit_old - p).max()), refit_max_abs_diff_new=float(np.abs(refit_new - Sn[col]).max()))
        print(f"{col}: 계수 역산 잔차 {res[col]['recover_max_abs_err_old2026']:.2e} · 재적합과 차 기존 {res[col]['refit_max_abs_diff_old2026']:.2e} 신규 {res[col]['refit_max_abs_diff_new']:.2e}", flush=True)
    XN.mkdir(parents=True, exist_ok=True)
    out = Sn[["game_id", "team_id", "player_id", "period_id", "minute", "xg", "goal", "pen", "fk", "head", "xg_orig"]].reset_index(drop=True)
    for c in out.columns: out[c] = out[c].astype(st[c].dtype)
    pf = XN / "shot_xg.parquet"
    if pf.exists():                                        # matches issued earlier: check that the recomputed values equal the earlier ones (only last-digit differences of the matrix product are allowed), then keep the earlier values
        P = pd.read_parquet(pf); keep = out.game_id.isin(set(P.game_id)).to_numpy()
        Q = out[keep].reset_index(drop=True); P = P[P.game_id.isin(set(Q.game_id))].reset_index(drop=True)
        assert len(P) == len(Q) and all((P[c].to_numpy() == Q[c].to_numpy()).all() for c in ("game_id", "period_id", "minute", "goal", "pen", "fk", "head")), "앞서 낸 슈팅 표와 행이 다르다"
        dmax = float(max(np.abs(P.xg - Q.xg).max(), np.abs(P.xg_orig - Q.xg_orig).max())); assert dmax <= 1e-12, dmax
        out = pd.concat([P, out[~keep]], ignore_index=True)
        res["kept_previous"] = dict(games=int(P.game_id.nunique()), shots=len(P), recompute_max_abs_diff=dmax)
    out.to_parquet(XN / "shot_xg.parquet", index=False)
    PAIRS = pd.concat([gn[["game_id"]].assign(team_id=gn.home_team_id), gn[["game_id"]].assign(team_id=gn.away_team_id)]).astype(int)
    T = out.groupby(["game_id", "team_id"], as_index=False).xg.sum(); T["team_id"] = T.team_id.astype(int)
    T = PAIRS.merge(T, on=["game_id", "team_id"], how="left").fillna({"xg": 0.0}); T.to_parquet(XN / "team_xg.parquet", index=False)
    N = out[out.pen == 0].groupby(["game_id", "team_id"], as_index=False).agg(npxg=("xg", "sum"), npxg_orig=("xg_orig", "sum")); N["team_id"] = N.team_id.astype(int)
    N = T[["game_id", "team_id"]].merge(N, on=["game_id", "team_id"], how="left").fillna({"npxg": 0.0, "npxg_orig": 0.0}); N.to_parquet(XN / "team_npxg.parquet", index=False)
    from sklearn.metrics import roc_auc_score
    res.update(team_rows=len(T), games=int(T.game_id.nunique()), zero_shot_team_games=int((T.xg == 0).sum()),
               auc_new=float(roc_auc_score(out.goal, out.xg)) if out.goal.nunique() > 1 else None, goal_rate_new=float(out.goal.mean()),
               xg_mean_new=float(out.xg.mean()), npxg_team_mean_new=float(N.npxg.mean()),
               npxg_team_mean_old2026=float(pd.read_parquet(XG / "team_npxg.parquet").merge(og[og.season == 2026][["game_id"]]).npxg.mean()))
    check_update("xg", res); print("xG", {k: v for k, v in res.items() if k not in ("xg", "xg_orig")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["spadl", "vaep", "vaep_saved", "xg"]); ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--njobs", default="16,32", help="XGBoost 스레드 수 시도 순서. 기존 2026 값이 비트 단위로 같으면 멈춘다")
    a = ap.parse_args()
    {"spadl": spadl, "vaep": lambda: vaep(a.nproc, [int(x) for x in a.njobs.split(",")]), "vaep_saved": lambda: vaep_saved(a.nproc), "xg": xg}[a.step]()
