"""Goalkeeper rows G01-G05 (value step).

G01 on-target shot faced : value = xGOT - goal, count channel 0. Non-penalty on-target shots (goal, save, keeper rush-out).
                           Keeper = owner of the linked Save (on target, rush-out) or Goal Conceded (goal) event; unlinked shots dropped.
                           Rush-out saves (no goal-mouth point) and on-target shots without a goal-mouth point use pre-shot xG as xGOT.
G02 / G03 aerial clearance success / failure : value = +xT / -xT at the action location, read in the opponent's attacking direction
G04 / G05 defensive line support (sweeping) success / failure : same as G02 / G03
xGOT: logistic regression on non-penalty on-target shots with a goal-mouth point. Features: logit(pre-shot xG),
      lateral distance from goal centre |gx - 0.5| * 7.32 m and its square, height gy * 2.44 m and its square, lateral x height,
      header, direct free kick. No keeper position. Season rule as build_xg_fixed.py: season s fit on seasons < s,
      2021 within-season match-level 4-fold. Pre-shot xG = <DATA_ROOT>/xg/shot_xg.parquet (already season ordered).
xT: season grid (xtlib), 2024 matches = xt_2024 (fit 2021-23), etc.
Events: v1-format tree t2425_2026/raw-data-2026 (2021-25 = old-format files, 2026 = adapter of new_raw), the same source
        as SPADL/VAEP, so player ids match the SPADL player_id. Event coordinates are in the acting team's frame
        (x = width 0..1, y = length 0..1 from its own goal line). Attacking frame of the actor (SPADL/xT convention):
        ax = y * 105, ay = (1 - x) * 68. Opponent's attacking frame: ax = (1 - y) * 105, ay = x * 68.

Run:  python gk_values.py --workers 12
"""
from __future__ import annotations

import repo_paths as RP
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAW1 = f"{env.A26}/raw-data-2026"
GAMES = f"{env.A26}/vaep_all/games.csv"
SHOT_XG = f"{RP.DATA}/xg/shot_xg.parquet"
OUTD = f"{env.OUT}/gk"
LGDIR = {587: "KLEAGUE1", 588: "KLEAGUE2"}
GW, GH = 7.32, 2.44
SAVE_WIN = (-0.5, 5.0)     # s after the shot (observed lag median 0.75 s, 99th pct 1.75 s)
GC_WIN = (-0.5, 10.0)      # s after the goal (median 0.78 s, 99th pct 2.1 s)
OUT_SEASONS = (2024, 2025, 2026)
PER = {"FIRST_HALF": 1, "SECOND_HALF": 2}


def parse(task):
    """One match -> shots and keeper-type events (raw, no model)."""
    gid, season, comp = task
    d = f"{RAW1}/{LGDIR[comp]}/{season}/match/{gid}"
    try:
        rows = json.load(open(f"{d}/event_data.json"))["result"]
        lu = json.load(open(f"{d}/lineup.json"))["result"]
    except Exception as e:
        return None, None, dict(game_id=gid, status=f"error {type(e).__name__}: {e}"[:200])
    gks = {int(p["player_id"]) for p in lu if p.get("position_name") == "GK"}
    S, K = [], []
    for r in rows:
        et = r.get("event_types") or []
        if r.get("player_id") is None or r.get("x") is None:
            continue
        base = dict(game_id=gid, season=season, event_id=r.get("id"), period=PER.get(r.get("event_period"), 0),
                    t=r["event_time"] / 1000.0, player_id=int(r["player_id"]), team_id=int(r["team_id"]),
                    ex=float(r["x"]), ey=float(r["y"]))
        subs = {(e.get("event_type"), e.get("sub_event_type")) for e in et}
        for e in et:
            t_ = e.get("event_type")
            if t_ == "Shot":
                bp = r.get("ball_position") if isinstance(r.get("ball_position"), dict) else {}
                S.append(dict(base, outcome=e.get("outcome"), head=int(e.get("body_part") == "Head"),
                              pen=int(("Set Piece", "Penalty Kick") in subs), fk=int(("Set Piece", "Freekick") in subs),
                              gx=bp.get("x"), gy=bp.get("y")))
            elif t_ in ("Save", "Goal Conceded", "Aerial Clearance", "Defensive Line Support"):
                K.append(dict(base, kind=t_, sub=e.get("sub_event_type"), outcome=e.get("outcome"), is_gk=int(r["player_id"]) in gks))
    return pd.DataFrame(S), pd.DataFrame(K), dict(game_id=gid, status="ok", n_shot=len(S), n_k=len(K))


def link(S: pd.DataFrame, K: pd.DataFrame) -> pd.DataFrame:
    """On-target non-penalty shots -> keeper event (save for on target / rush-out, goal conceded for goals). One keeper event per shot."""
    ont = S[S.outcome.isin(["On Target", "Goal", "Keeper Rush-Out"]) & (S.pen == 0)].copy()
    ont["k_event_id"] = None; ont["keeper_id"] = np.nan; ont["keeper_team"] = np.nan; ont["keeper_is_gk"] = False; ont["k_lag"] = np.nan
    used = set()
    Kg = {g: k.sort_values("t") for g, k in K[K.kind.isin(["Save", "Goal Conceded"])].groupby("game_id")}
    for i, r in ont.sort_values(["game_id", "t"]).iterrows():
        k = Kg.get(r.game_id)
        if k is None:
            continue
        kind, (lo, hi) = ("Goal Conceded", GC_WIN) if r.outcome == "Goal" else ("Save", SAVE_WIN)
        c = k[(k.kind == kind) & (k.team_id != r.team_id) & (k.period == r.period) & (k.t >= r.t + lo) & (k.t <= r.t + hi)]
        c = c[~c.event_id.isin(used)]
        if not len(c):
            continue
        q = c.iloc[0]; used.add(q.event_id)
        ont.loc[i, ["k_event_id", "keeper_id", "keeper_team", "keeper_is_gk", "k_lag"]] = [q.event_id, q.player_id, q.team_id, q.is_gk, q.t - r.t]
    return ont


def join_xg(ont: pd.DataFrame) -> pd.DataFrame:
    """Pre-shot xG from shot_xg.parquet by (game, player, period) and nearest time (minute * 60 == event_time / 1000)."""
    X = pd.read_parquet(SHOT_XG)
    X = X.assign(t=X.minute * 60.0, player_id=X.player_id.astype("Int64"))
    out = ont.copy(); out["xg_pre"] = np.nan; out["xg_dt"] = np.nan
    Xg = {k: g for k, g in X.groupby(["game_id", "player_id", "period_id"])}
    for i, r in out.iterrows():
        g = Xg.get((r.game_id, r.player_id, r.period))
        if g is None:
            continue
        dt = np.abs(g.t.to_numpy() - r.t); j = int(np.argmin(dt))
        if dt[j] <= 0.5:
            out.loc[i, ["xg_pre", "xg_dt"]] = [g.xg.iloc[j], dt[j]]
    return out


def feats(D: pd.DataFrame) -> np.ndarray:
    xg = np.clip(D.xg_pre.to_numpy(float), 1e-4, 1 - 1e-4)
    lat = np.abs(D.gx.to_numpy(float) - 0.5) * GW; hgt = D.gy.to_numpy(float) * GH
    return np.column_stack([np.log(xg / (1 - xg)), lat, lat ** 2, hgt, hgt ** 2, lat * hgt, D["head"].to_numpy(float), D.fk.to_numpy(float)])


def fit_xgot(F: pd.DataFrame):
    """Season-ordered out-of-sample xGOT (same rule as build_xg_fixed.fit_oof). Returns predictions and per-season records."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    Z = feats(F); y = (F.outcome == "Goal").to_numpy(int); sea = F.season.to_numpy(); gid = F.game_id.to_numpy()
    oof = np.zeros(len(y)); rec = {}
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    for s_ in sorted(pd.unique(sea)):
        te = sea == s_; tr = sea < s_
        if tr.sum() >= 2000:
            m = mk().fit(Z[tr], y[tr]); oof[te] = m.predict_proba(Z[te])[:, 1]
            lr = m[-1]; rec[int(s_)] = dict(fit="seasons " + ",".join(map(str, sorted(pd.unique(sea[tr])))), n_fit=int(tr.sum()),
                                            coef=dict(zip(["logit_xg", "lat", "lat2", "hgt", "hgt2", "latxhgt", "head", "fk"], lr.coef_[0].round(4).tolist())),
                                            intercept=float(lr.intercept_[0]))
        else:
            idx = np.flatnonzero(te)
            for a_, b_ in GroupKFold(n_splits=4).split(Z[idx], y[idx], gid[idx]):
                oof[idx[b_]] = mk().fit(Z[idx][a_], y[idx][a_]).predict_proba(Z[idx][b_])[:, 1]
            rec[int(s_)] = dict(fit=f"within {int(s_)}, match-level 4-fold", n_fit=int(te.sum()))
    return oof, rec


def main():
    from sklearn.metrics import roc_auc_score, brier_score_loss
    import xtlib
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUTD); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    g = pd.read_csv(GAMES)
    tasks = [(int(r.game_id), int(r.season), int(r.competition_id)) for r in g.itertuples()]
    if a.limit:
        tasks = [t for t in tasks if t[1] in (2021, 2024, 2025, 2026)][:: max(1, len(tasks) // a.limit)][: a.limit]
    with Pool(a.workers) as p:
        res = p.map(parse, tasks, chunksize=4)
    st = pd.DataFrame([r[2] for r in res])
    S = pd.concat([r[0] for r in res if r[0] is not None and len(r[0])], ignore_index=True)
    K = pd.concat([r[1] for r in res if r[1] is not None and len(r[1])], ignore_index=True)
    print(f"parsed {len(tasks)} matches {st.status.value_counts().to_dict()} · shots {len(S):,} · keeper-type events {len(K):,} · {time.time() - t0:.0f}s", flush=True)

    # ---- G01: on-target shots, keeper link, xGOT
    ont = join_xg(link(S, K))
    print(f"on-target non-penalty shots {len(ont):,} · linked to keeper event {ont.keeper_id.notna().mean():.3f} · "
          f"linked owner is roster GK {ont.loc[ont.keeper_id.notna(), 'keeper_is_gk'].mean():.4f} · pre-shot xG joined {ont.xg_pre.notna().mean():.4f}", flush=True)
    has_bp = ont.gx.notna() & ont.gy.notna() & (ont.outcome != "Keeper Rush-Out") & ont.xg_pre.notna()
    F = ont[has_bp].copy()
    oof, rec = fit_xgot(F)
    ont["xgot"] = np.nan; ont.loc[F.index, "xgot"] = oof
    ont["xgot_src"] = np.where(has_bp, "model", np.where(ont.outcome == "Keeper Rush-Out", "pre_xg_rushout", "pre_xg_no_goalmouth"))
    ont.loc[~has_bp, "xgot"] = ont.loc[~has_bp, "xg_pre"]
    ont["goal"] = (ont.outcome == "Goal").astype(int)
    fitrec = dict(definition=__doc__.split("xGOT:")[1].split("xT:")[0].strip(), seasons={})
    for s_ in sorted(F.season.unique()):
        m = F.season == s_; y = (F.outcome[m] == "Goal").to_numpy(int); p_ = oof[m.to_numpy()]
        pre = F.xg_pre[m].to_numpy()
        fitrec["seasons"][int(s_)] = dict(rec[int(s_)], n=int(m.sum()), goals=int(y.sum()), sum_xgot=float(p_.sum()),
                                          auc=float(roc_auc_score(y, p_)), brier=float(brier_score_loss(y, p_)),
                                          auc_pre_xg=float(roc_auc_score(y, pre)), brier_pre_xg=float(brier_score_loss(y, pre)))
        r_ = fitrec["seasons"][int(s_)]
        print(f"  xGOT {s_}: n {r_['n']:,} goals {r_['goals']} sum {r_['sum_xgot']:.1f} · AUC {r_['auc']:.3f} (pre-shot xG {r_['auc_pre_xg']:.3f}) · "
              f"Brier {r_['brier']:.4f} (pre {r_['brier_pre_xg']:.4f}) · {r_['fit']}", flush=True)
    fitrec["fallback_counts"] = ont.groupby(["season", "xgot_src"]).size().unstack(fill_value=0).to_dict(orient="index")
    fitrec["link"] = dict(on_target_nonpen=int(len(ont)), linked=int(ont.keeper_id.notna().sum()),
                          linked_owner_gk=float(ont.loc[ont.keeper_id.notna(), "keeper_is_gk"].mean()))
    cols_s = ["game_id", "season", "event_id", "period", "t", "player_id", "team_id", "ex", "ey", "outcome", "head", "fk", "gx", "gy",
              "xg_pre", "xgot", "xgot_src", "goal", "k_event_id", "keeper_id", "keeper_team", "keeper_is_gk", "k_lag"]
    for c in ("event_id", "k_event_id"):
        ont[c] = pd.array([None if v is None or v != v else int(v) for v in ont[c]], dtype="Int64")
    ont[cols_s].to_parquet(f"{a.out}/xgot_shots.parquet", index=False)

    # ---- rows per season
    lg = dict(zip(g.game_id, np.where(g.competition_id == 587, "K-LEAGUE1", "K-LEAGUE2")))
    for s_ in OUT_SEASONS:
        o = ont[(ont.season == s_) & ont.keeper_id.notna() & ont.xgot.notna()]
        g01 = pd.DataFrame(dict(game_id=o.game_id, season=s_, row_id="G01", player_id=o.keeper_id.astype("int64"), team_id=o.keeper_team.astype("int64"),
                                is_gk=o.keeper_is_gk.astype(bool), period=o.period, t=o.t, event_id=o.k_event_id,   # t = shot time
                                shot_event_id=o.event_id, ax=o.ey * 105.0, ay=(1 - o.ex) * 68.0, count=0, value=o.xgot - o.goal,
                                xgot=o.xgot, goal=o.goal, xgot_src=o.xgot_src, outcome=o.outcome, xt=np.nan))
        k = K[(K.season == s_) & K.kind.isin(["Aerial Clearance", "Defensive Line Support"])].copy()
        ok = k.outcome == "Successful"
        k["row_id"] = np.select([(k.kind == "Aerial Clearance") & ok, (k.kind == "Aerial Clearance") & ~ok,
                                 (k.kind == "Defensive Line Support") & ok], ["G02", "G03", "G04"], "G05")
        ax, ay = (1 - k.ey) * 105.0, k.ex * 68.0       # opponent's attacking frame
        xt = xtlib.xt_at(ax.to_numpy(), ay.to_numpy(), s_, 105.0, 68.0)
        g25 = pd.DataFrame(dict(game_id=k.game_id, season=s_, row_id=k.row_id, player_id=k.player_id.astype("int64"), team_id=k.team_id.astype("int64"),
                                is_gk=k.is_gk.astype(bool), period=k.period, t=k.t, event_id=k.event_id, shot_event_id=pd.NA,
                                ax=ax, ay=ay, count=1, value=np.where(ok, xt, -xt), xgot=np.nan, goal=np.nan, xgot_src=None,
                                outcome=k.outcome, xt=xt))
        R = pd.concat([g01, g25], ignore_index=True)
        for c in ("event_id", "shot_event_id"):
            R[c] = pd.array([None if v is None or v is pd.NA or v != v else int(v) for v in R[c]], dtype="Int64")
        R["league"] = R.game_id.map(lg); R["t_period"] = R.t - 2700.0 * (R.period - 1)
        R = R.sort_values(["game_id", "t"]).reset_index(drop=True)
        R.to_parquet(f"{a.out}/gk_{s_}.parquet", index=False)
        n_m = g[g.season == s_].game_id.nunique()
        by = R.groupby("row_id").agg(n=("value", "size"), per_match=("value", lambda v: len(v) / n_m), mean=("value", "mean"), sum=("value", "sum"))
        print(f"gk_{s_}: matches {n_m}, rows {len(R):,}, non-GK owners {int((~R.is_gk).sum())}\n{by.round(4).to_string()}", flush=True)
        fitrec.setdefault("rows", {})[s_] = by.round(5).reset_index().to_dict(orient="records")
    fitrec["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(f"{a.out}/xgot_fit.json", "w") as fh:
        json.dump(fitrec, fh, indent=1, default=str)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
