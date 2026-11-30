"""Extract the reproduced events and the SC target events of the validation matches (A=2024, B=2025-02-15 to 2025-06-29) and store them in val/.

python model/cls2425/val_run2425.py --stage obe [--half A] [--limit N] [--workers 40] [--tag base]
Outputs: val/{stage}_{tag}_ours.parquet, val/{stage}_sc.parquet (SC once per stage)
"""
from __future__ import annotations
import ssac_env  # noqa: F401  (uses the modules of the earlier pipeline; must be imported before multiprocessing so that the process cap applies)
import argparse, os, sys, time, json
from multiprocessing import Pool
import numpy as np, pandas as pd

import load, sc_truth as st

SC_COLS = ["event_id", "event_type", "event_subtype", "bp_pid", "bp_carrier", "bp_targeted", "po", "t0", "t1", "team_id", "x_start", "y_start", "x_end", "y_end",
           "end_type", "start_type", "associated_player_possession_event_id", "associated_player_possession_end_type", "targeted", "received", "dangerous",
           "difficult_pass_target", "xthreat", "xpass_completion", "first_line_break", "second_last_line_break", "last_line_break", "pass_ahead",
           "organised_defense", "possession_danger", "beaten_by_possession", "beaten_by_movement", "stop_possession_danger", "reduce_possession_danger",
           "force_backward", "pressing_chain", "duration", "team_in_possession_phase_type", "player_position", "associated_off_ball_run_event_id", "passing_option_score"]

_A0, _H0 = st.good_games(); _AA = sorted(g for g, h in _H0.items() if h == "A")
_perm = np.random.default_rng(1).permutation(_AA); FOLD = {int(g): (1 if i < len(_AA) // 2 else 2) for i, g in enumerate(_perm)}
PRM = {"obe": json.loads(os.environ.get("OBE_PRM", "{}"))}


def work(task):
    gid, season, stage = task
    try:
        A_ = pd.read_parquet(f"{st.VAL}/align.parquet")
        G = load.load("K-LEAGUE1", season, gid)
        S = st.sc_events(gid, A_); S = S[[c for c in SC_COLS if c in S.columns]].copy(); S["gid"] = gid
        out = {"sc": S}
        out["pp"] = pd.DataFrame(G["pp"]).assign(gid=gid)
        if stage in ("obe", "all"):
            import obe
            out["obe"] = pd.DataFrame(obe.run(G, PRM.get("obe"))).assign(gid=gid)
        if stage == "pof":
            import po_obr
            _, frames = po_obr.po_frames(G)
            os.makedirs(f"{st.VAL}/pof", exist_ok=True); frames.assign(gid=gid).to_parquet(f"{st.VAL}/pof/{gid}.parquet", index=False)
        if stage in ("po", "all"):
            import po_obr, joblib
            M = joblib.load(f"{st.VAL}/po_model.joblib")
            clf = M["clf"]
            fold = FOLD.get(gid)          # A matches use the cross model (the one not trained on this match)
            if fold is not None: clf = joblib.load(f"{st.VAL}/_po_c{2 if fold == 1 else 1}.joblib")
            _, frames = po_obr.po_frames(G)
            sc_ = clf.predict_proba(frames[po_obr.FEATS].to_numpy(np.float32))[:, 1]
            thr = float(os.environ.get("PO_THR", M["thr"]))
            pe = po_obr.po_events(G, frames, sc_, thr, M.get("pc_ab", (1.0, 1.0)), M.get("danger_xt", 0.05))
            out["po"] = pe.assign(gid=gid)
            out["obr"] = po_obr.obr(G, pe, keep_all=True).assign(gid=gid)
        if stage == "obr":
            import po_obr
            pe = pd.read_parquet(f"{st.VAL}/po_{os.environ.get('OBR_PO_TAG', 'loose')}_po.parquet", filters=[("gid", "==", gid)])
            out["obr"] = po_obr.obr(G, pe, keep_all=True, **json.loads(os.environ.get("OBR_PRM", "{}"))).assign(gid=gid)
        # players present (set of matchable players): Bepro tracking players of this match + positions
        out["players"] = pd.DataFrame(dict(gid=gid, pid=G["pl"].astype(int), team=G["team"], gk=G["gk"],
                                           posn=[G["posn"].get(int(p)) for p in G["pl"]],
                                           frames=G["pres"].sum(0)))
        return out
    except Exception as e:
        import traceback
        return {"err": f"{gid} {type(e).__name__}: {e} {traceback.format_exc()[-400:]}"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="obe"); ap.add_argument("--half", default="AB"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=40); ap.add_argument("--tag", default="base"); a = ap.parse_args()
    A_, half = st.good_games()
    seas = A_.groupby("gid").season.first().to_dict()
    gids = [g for g in sorted(half) if half[g] in a.half]
    if a.limit: gids = gids[: a.limit]
    t0 = time.time()
    with Pool(a.workers) as pool: R = pool.map(work, [(g, int(seas[g]), a.stage) for g in gids], chunksize=1)
    errs = [r["err"] for r in R if "err" in r]
    for e in errs[:5]: print("ERR", e)
    R = [r for r in R if "err" not in r]
    if not R or len(R[0]) == 0: sys.exit(0)
    for k in R[0]:
        D = pd.concat([r[k] for r in R if k in r], ignore_index=True)
        D["half"] = D.gid.map(half)
        for c in D.columns:
            if D[c].dtype == object:
                try: D[c] = D[c].astype(float) if c in ("p_next_t",) else D[c]
                except Exception: pass
        fn = f"{st.VAL}/{a.stage}_{a.tag}_{k}.parquet"
        try: D.to_parquet(fn, index=False)
        except Exception:
            for c in D.columns:
                if D[c].dtype == object: D[c] = D[c].astype(str)
            D.to_parquet(fn, index=False)
    print(f"경기 {len(R)} 오류 {len(errs)} · {time.time() - t0:.0f}s", flush=True)
