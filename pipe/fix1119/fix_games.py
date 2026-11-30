#!/usr/bin/env python
"""fix1119 per-match steps (the matches with corrected ball coordinates are fixed and kept, not dropped).

Reruns the tracking-based steps of the two matches whose ball coordinates were corrected (126358 first half, 165462 second half), with the same code and models as the first run.
The code of the other steps and the raw data are not modified. redirect.install() makes only this process read the corrected copies of the two tracking.parquet files.
  det     detections events_v5: detect5.detect_one(match, season, fold=None) of the tensor step = the cls5f y24 full model ('full' in models.csv for both matches)
  labels  phase_all.work of the label step (phase, frames, prob, pp; y24 full model = label_fold −1 in phase_status) + phase_smooth.one (smooth, merge, clear)
  align   (check only) src/phase_v2 tag_events.work: error between the event start location and the ball location at the same time, per half
  units   build.build_units of the tensor step (table of action units). Detections = the det output above
With --orig the paths are not redirected (original tracking) and the same steps are written under repro/: a reproduction check that the first outputs are bit-identical.
Outputs: <DATA_ROOT>/pipe/fix1119/{detect5/events_v5, labels/<kind>/<season>, align, units/<season>} (reproduction check under repro/)
Usage: <python> fix_games.py det|labels|align|units [--orig]
  det, labels, align = the virtual-environment Python (same environment as the first run), units = the base conda Python
"""
import repo_paths as RP
import argparse, json, os, sys, time
from pathlib import Path
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
GAMES = [("K-LEAGUE1", 2024, 126358), ("K-LEAGUE1", 2025, 165462)]
FIXD = Path(f"{RP.DATA}/pipe/fix1119")


def setup(orig):
    if not orig:
        import redirect; redirect.install()
    root = FIXD / "repro" if orig else FIXD
    root.mkdir(parents=True, exist_ok=True)
    return root


def det(orig):
    root = setup(orig)
    sys.path.insert(0, f"{RP.REPO}/pipe/tensor")
    import detect5 as D5
    d = root / "detect5" / "events_v5"; d.mkdir(parents=True, exist_ok=True)
    out = []
    for lg, s, g in GAMES:
        t0 = time.time(); ev = D5.detect_one(g, s, None, lg); ev.to_parquet(d / f"{g}.parquet", index=False)
        k = ev.kind.value_counts().to_dict()
        out.append(dict(game_id=g, season=s, league=lg, model="full", status="ok", sec=round(time.time() - t0, 1), n_obe=k.get("obe", 0), n_po=k.get("po", 0), n_obr=k.get("obr", 0)))
        print(out[-1], flush=True)
    import pandas as pd
    pd.DataFrame(out).to_csv(root / "detect5" / "match_status.csv", index=False)


def labels(orig):
    root = setup(orig)
    sys.path.insert(0, f"{RP.REPO}/pipe/labels")
    import lablib as LB, phase_all as PA, phase_smooth as PS
    import pandas as pd
    out = root / "labels"; out.mkdir(parents=True, exist_ok=True)
    R = []
    for lg, s, g in GAMES:
        assert LB.model_of(s, g) == ("y24", -1), LB.model_of(s, g)
        r = PA.work((lg, s, g, str(out))); R.append(r); print({k: r[k] for k in list(r)[:8]}, flush=True)
        assert r["status"] == "ok", r["status"]
    pd.DataFrame(R).to_csv(out / "phase_status.csv", index=False)
    PS.OUT = str(out)                    # phase_smooth reads frames, pp and prob from the module-global OUT and writes below it (λ is read from labels/check/lambda.json at import)
    for v in ("smooth", "merge", "clear"):
        PS.VARIANT = v
        for lg, s, g in GAMES: PS.one((s, g))
        print(f"{v} 끝", flush=True)


def align(orig):
    root = setup(orig)
    sys.path.insert(0, f"{RP.REPO}/src/phase_v2")
    import numpy as np, pandas as pd
    import tag_events as TE
    sp = pd.read_parquet(f"{TE.EX}/spadl_all.parquet", columns=["game_id", "action_id", "period_id", "time_seconds", "team_id", "type_id", "start_x", "start_y"])
    rows = []
    for lg, s, g in GAMES:
        A = sp[sp.game_id == g].sort_values(["game_id", "period_id", "time_seconds", "action_id"])
        arr = {c: A[c].to_numpy() for c in A.columns if c != "game_id"}; arr["team_id"] = np.nan_to_num(arr["team_id"], nan=-1).astype(np.int64)
        seg, act, st, samp = TE.work((lg, s, g, arr))
        n = len(A); e = samp.iloc[:n].berr.to_numpy(); typ = arr["type_id"]; per = arr["period_id"]
        for p in (1, 2):
            m = (per == p) & np.isin(typ, [0, 1, 11]) & np.isfinite(e)      # start locations of passes, crosses and shots
            rows.append(dict(game_id=g, period=p, n=int(m.sum()), ball_err_med=round(float(np.median(e[m])), 3), ball_err_p90=round(float(np.percentile(e[m], 90)), 3)))
        rows.append(dict(game_id=g, period=0, **{k: st[k] for k in ("ball_err_med", "best_lag", "err_lag0", "poss_agree", "to_med")}))
        print(rows[-3:], flush=True)
    d = root / "align"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "ball_err_by_half.csv", index=False)


def units(orig):
    root = setup(orig)
    sys.path.insert(0, f"{RP.REPO}/pipe/tensor"); sys.path.insert(0, f"{RP.REPO}/pipe/tensor/vendor")
    import pandas as pd
    import config as CFG
    if not orig: CFG.DET5 = FIXD / "detect5" / "events_v5"        # corrected detections (files exist only for the two matches)
    import build as B
    V = pd.read_parquet(CFG.VAEP_DIR / "vaep_oof.parquet")
    for lg, s, g in GAMES:
        assert CFG.USE_DET5 and s in CFG.DET5_SEASONS
        d = root / "units" / str(s); d.mkdir(parents=True, exist_ok=True)
        t0 = time.time(); U, qa = B.build_units(g, s, lg, V=V[V.game_id == g].copy())
        U.to_parquet(d / f"{g}.parquet", index=False)
        print(dict(game_id=g, units=len(U), det=str(CFG.DET5), sec=round(time.time() - t0, 1)), flush=True)
        json.dump(qa, open(d / f"{g}_qa.json", "w"), ensure_ascii=False, default=float, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["det", "labels", "align", "units"]); ap.add_argument("--orig", action="store_true")
    a = ap.parse_args()
    {"det": det, "labels": labels, "align": align, "units": units}[a.step](a.orig)
