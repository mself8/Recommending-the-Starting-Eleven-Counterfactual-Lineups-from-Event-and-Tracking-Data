"""Pass-option values for rows T09-T10 (value step).

value = xT(player location at the pass moment fpk, season grid) x pc,  pc = sigmoid(a * lane_margin + b)
  - events: v5 detector output of the earlier pipeline (kind == 'po'); 2024-25 events_v5 of the earlier pipeline, 2026 det26 events_v5
  - fpk, lane_margin, line_any, targeted, received come from the detector; the position at fpk is re-read with the
    copied loader of the earlier pipeline (orig/load_v5.py) so left/right is kept; xT is read with the season grid (xtlib, same lookup as the earlier pipeline)
  - pc constants: logistic regression of 'received' on lane_margin over targeted options measured at the pass frame.
    Season rule: 2024 and 2025 matches use the 2024 fit, 2026 matches the 2024-25 fit.
  - nothing is dropped here. Flags for the tensor step:
      excl_received = option was received (counted in E27 only)
      excl_run      = fpk lies in a run of the same player, [f0, f1 + 8] frames (counted in the run rows only)
    row_id = T09 if line_any (line-breaking option) else T10.

Run:
  python po_values.py extract --season 2024 --workers 12     (per-match positions and flags, no pc)
  python po_values.py finalize                                (fit pc, write po_<season>.parquet)
Detector source: --events DIR on extract (or env VALUES_EV_<season>); default env.EV. --out DIR on both steps
  (default model_data/pipe/values/options). The events folder used is stored in each output row (events_dir).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env  # noqa: E402  (sets data paths before the loader of the earlier pipeline is imported)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUTD = f"{env.OUT}/options"
RUN_TAIL = 8          # frames (0.8 s) after a run end that still count as the run
PC_FIT = {2024: [2024], 2025: [2024], 2026: [2024, 2025]}


def extract(task):
    lg, season, gid, evd = task
    import load_v5
    import xtlib
    t0 = time.time()
    try:
        ev = pd.read_parquet(f"{evd}/{gid}.parquet")
        po = ev[ev.kind == "po"].reset_index(drop=True)
        rn = ev[ev.kind == "obr"].reset_index(drop=True)
        if not len(po):
            return None, dict(game_id=gid, status="no_po")
        G = load_v5.load(lg, season, gid)
        L, W = G["L"], G["W"]
        j = np.array([G["pidx"][int(p)] for p in po.pid])
        f = po.fpk.to_numpy(int)
        ax, ay = G["AX"][f, j].astype(float), G["AY"][f, j].astype(float)
        xt_orig = xtlib.xt_at(np.clip(np.nan_to_num(ax), 0, L - 1e-3), np.clip(np.nan_to_num(ay), 0, W - 1e-3), 2024, L, W)
        xt_s = xtlib.xt_at(np.clip(np.nan_to_num(ax), 0, L - 1e-3), np.clip(np.nan_to_num(ay), 0, W - 1e-3), season, L, W)
        # pass frame of the possession that the option belongs to
        pi = po.pi.to_numpy(int)
        pass_f = np.array([G["pp"][k]["f1"] if G["pp"][k]["end"] == "pass" else -1 for k in pi])
        # run link: same player, fpk in [f0, f1 + RUN_TAIL]
        run_f0 = np.full(len(po), -1); run_f1 = np.full(len(po), -1)
        if len(rn):
            for pid, g in rn.groupby("pid"):
                m = np.flatnonzero(po.pid.to_numpy() == pid)
                if not len(m):
                    continue
                a = g.f0.to_numpy(int); b = g.f1.to_numpy(int)
                hit = (f[m, None] >= a[None, :]) & (f[m, None] <= b[None, :] + RUN_TAIL)
                has = hit.any(1); first = hit.argmax(1)
                run_f0[m[has]] = a[first[has]]; run_f1[m[has]] = b[first[has]]
        per = G["per"][f].astype(int)
        out = pd.DataFrame(dict(
            game_id=gid, season=season, league=lg, api_pid=po.pid.to_numpy().astype(np.int64),
            team_id=G["team"][j].astype(np.int64), shirt=[G["shirt"].get(int(p), -1) for p in po.pid],
            period=per + 1, t=G["tm"][f], t_period=G["tm"][f] - 2700.0 * per, f=f,
            frame_index=G["fr"].frame_index.to_numpy()[f].astype(np.int64),
            po_t0=po.t0.to_numpy(), po_t1=po.t1.to_numpy(), pi=pi,
            ax=ax, ay=ay, L=L, W=W, xt=xt_s, xt_orig=xt_orig, xt_orig_stored=po.xt.to_numpy(),
            lane_margin=po.lane_margin.to_numpy(float), score_max=po.score_max.to_numpy(float),
            line_any=po.line_any.astype(bool).to_numpy(), targeted=po.targeted.astype(bool).to_numpy(),
            received=po.received.astype(bool).to_numpy(), pass_frame=pass_f, at_pass=(pass_f == f),
            run_f0=run_f0, run_f1=run_f1))
        out["excl_received"] = out.received
        out["excl_run"] = out.run_f0 >= 0
        out["row_id"] = np.where(out.line_any, "T09", "T10")
        return out, dict(game_id=gid, status="ok", sec=round(time.time() - t0, 1), n=len(out),
                         xt_orig_mismatch=int((~np.isclose(xt_orig, po.xt.to_numpy(), atol=1e-6)).sum()),
                         nan_pos=int(np.isnan(ax).sum()))
    except Exception as e:  # keep going, report per match
        import traceback
        return None, dict(game_id=gid, status=f"error {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"[:500])


def bridge(df: pd.DataFrame) -> pd.DataFrame:
    """api_pid (tracking/new-format id) -> player_id (SPADL/old-format id) by (game_id, team_id, shirt), as in pipeline_v5 of the earlier pipeline."""
    pl = pd.read_csv(env.PLAYERS_CSV, usecols=["game_id", "team_id", "player_id", "jersey_number"])
    pl = pl.rename(columns={"jersey_number": "shirt"}).drop_duplicates(["game_id", "team_id", "shirt"])
    out = df.merge(pl, on=["game_id", "team_id", "shirt"], how="left")
    out["player_id"] = out.player_id.astype("Int64")
    return out


def cmd_extract(a):
    os.makedirs(a.out, exist_ok=True)
    evd = env.ev_dir(a.season, a.events)
    tasks = [t + (evd,) for t in env.games(a.season, evd)]
    print(f"{a.season}: events {evd}", flush=True)
    if a.limit:
        tasks = tasks[:a.limit]
    t0 = time.time()
    with Pool(a.workers) as p:
        res = p.map(extract, tasks, chunksize=1)
    st = pd.DataFrame([r[1] for r in res])
    D = pd.concat([r[0] for r in res if r[0] is not None], ignore_index=True)
    D = bridge(D)
    D["events_dir"] = evd
    sfx = f"_limit{a.limit}" if a.limit else ""
    D.to_parquet(f"{a.out}/po_raw_{a.season}{sfx}.parquet", index=False)
    st.to_csv(f"{a.out}/po_raw_{a.season}{sfx}_status.csv", index=False)
    print(f"{a.season}: matches {len(tasks)}, status {st.status.str.split(' ').str[0].value_counts().to_dict()}, "
          f"events {len(D):,}, xT(2024 grid) vs stored mismatches {int(st.get('xt_orig_mismatch', pd.Series([0])).sum())}, "
          f"player_id bridged {D.player_id.notna().mean():.4f}, {time.time() - t0:.0f}s", flush=True)


def fit_pc(T: pd.DataFrame):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss
    X = T.lane_margin.to_numpy(float)[:, None]; y = T.received.to_numpy(bool)
    m = LogisticRegression(penalty=None, max_iter=1000).fit(X, y)
    a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
    p = 1 / (1 + np.exp(-(a * X[:, 0] + b)))
    pw = 1 / (1 + np.exp(-(1.371 * X[:, 0] + 1.619)))   # constants of the earlier pipeline (fit to SC xpass_completion, 2024 aligned)
    return dict(a=a, b=b, n=int(len(T)), n_games=int(T.game_id.nunique()), success_rate=float(y.mean()), mean_pc=float(p.mean()),
                auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
                orig_ab=[1.371, 1.619], orig_mean_pc=float(pw.mean()), orig_brier=float(brier_score_loss(y, pw)))


def cmd_finalize(a):
    raw = {s: pd.read_parquet(f"{a.out}/po_raw_{s}.parquet") for s in (2024, 2025, 2026)}
    fits = {}
    for s in (2024, 2025, 2026):
        key = "+".join(map(str, PC_FIT[s]))
        if key not in fits:
            D = pd.concat([raw[x] for x in PC_FIT[s]], ignore_index=True)
            T = D[D.targeted & D.at_pass & np.isfinite(D.lane_margin)]
            fits[key] = fit_pc(T)
            Tall = D[D.targeted & np.isfinite(D.lane_margin)]
            fits[key]["all_targeted_check"] = {k: v for k, v in fit_pc(Tall).items() if k in ("a", "b", "n", "auc")}
        fa = fits[key]
        R = raw[s]
        R["pc"] = 1 / (1 + np.exp(-(fa["a"] * R.lane_margin + fa["b"])))
        R["value"] = R.xt * R.pc
        R["pc_fit"] = key
        cols = ["game_id", "season", "league", "player_id", "api_pid", "team_id", "shirt", "row_id", "period", "t", "t_period", "f", "frame_index",
                "ax", "ay", "L", "W", "xt", "lane_margin", "pc", "value", "line_any", "targeted", "received", "excl_received", "excl_run",
                "run_f0", "run_f1", "at_pass", "pass_frame", "po_t0", "po_t1", "pi", "score_max", "xt_orig", "pc_fit"]
        if "events_dir" not in R.columns:      # older po_raw files without this column (their source was the env.EV of that time)
            R["events_dir"] = env.EV[s]
        R[cols + ["events_dir"]].to_parquet(f"{a.out}/po_{s}.parquet", index=False)
        keep = R[~R.excl_received & ~R.excl_run]
        print(f"po_{s}: events {len(R):,}, kept (not received, not in run) {len(keep):,} ({len(keep) / len(R):.1%}), "
              f"per match {len(keep) / R.game_id.nunique():.0f}, T09 share {keep.line_any.mean():.3f}, mean value {keep.value.mean():.4f}", flush=True)
    rec = dict(definition="value = xT_season(position at fpk) * pc, pc = 1/(1+exp(-(a*lane_margin+b)))",
               pc_target="received among targeted options measured at the pass frame (fpk == pass frame)",
               season_rule={str(k): "+".join(map(str, v)) for k, v in PC_FIT.items()}, fits=fits,
               events_dir={str(k): sorted(raw[k].events_dir.unique().tolist()) if "events_dir" in raw[k] else [env.EV[k]] for k in raw},
               written=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(f"{a.out}/pc_fit.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(fits, indent=1))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--season", type=int, required=True); e.add_argument("--workers", type=int, default=4)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--events", default=None, help="detector events folder (<game_id>.parquet); default env.ev_dir(season)")
    e.add_argument("--out", default=OUTD)
    fz = sub.add_parser("finalize"); fz.add_argument("--out", default=OUTD)
    a = ap.parse_args()
    {"extract": cmd_extract, "finalize": cmd_finalize}[a.cmd](a)


if __name__ == "__main__":
    main()
