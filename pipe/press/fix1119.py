"""Recompute the pressing values of the two matches whose ball coordinates were corrected (126358 first half, 165462 second half) and merge them into the event-clock version.

Inputs (prepared by pipe/fix1119)
  tracking copy   <RAW_ROOT>/new_raw_patches/ball_flip_1119/ — read instead of the original inside this process only, via redirect (pipe/fix1119/redirect.py)
  new detections  <DATA_ROOT>/pipe/detect5_fix1119/events_v5/<mid>.parquet
  new labels      <DATA_ROOT>/pipe/labels26_fix1119/phase_clear/<season>/<mid>.parquet
Stages (call the same code and change only the paths inside this process; existing files are not written)
  build    strong-pressure situations and inputs. The pressure detector's lists were made from the flipped ball coordinates, so they are not used; the situations are found again with the same rule (build.presses_paper)
  sitx     counter-press clock, forced backward, zone, largest pressure intensity per defender
  predict  the same fitted models as in the original run (no retraining): 126358 = f2024_2 (the 2024 fold that leaves this match out), 165462 = s2025 (fit on 2024)
  rows     reassemble the whole event-clock version (three seasons), with the two matches replaced by the results above -> values/press/rows_evclock_fix1119/
Outputs: values/press/fix1119/ (intermediate outputs of the two matches), values/press/rows_evclock_fix1119/ (final pressing tables)
Usage: python fix1119.py [build sitx predict rows]
"""
from __future__ import annotations
import repo_paths as RP
import sys
sys.path.insert(0, f"{RP.REPO}/pipe/fix1119")
import redirect  # noqa: E402  (code of pipe/fix1119, read only: redirects only the tracking.parquet paths of the two matches to the copies)
redirect.install()

import json, os, time  # noqa: E402
from pathlib import Path  # noqa: E402
import numpy as np, pandas as pd, torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B  # noqa: E402

MAIN = Path(f"{RP.DATA}") / "pipe" / "values" / "press"
FIX = MAIN / "fix1119"
FINAL = MAIN / "rows_evclock_fix1119"
DET_FIX = Path(f"{RP.DATA}") / "pipe" / "detect5_fix1119" / "events_v5"
LAB_FIX = Path(f"{RP.DATA}") / "pipe" / "labels26_fix1119" / "phase_clear"
MATCHES = {126358: (2024, "K-LEAGUE1", "f2024_2"), 165462: (2025, "K-LEAGUE1", "s2025")}


def log(msg):
    print(f"[{time.strftime('%T')}] {msg}", flush=True)


def stage_build():
    B.OUT = FIX
    orig = B.press_list
    B.press_list = lambda lg, s, m: None if m in MATCHES else orig(lg, s, m)   # for the two matches, find the situations again with the same rule
    for mid, (season, lg, _) in MATCHES.items():
        _, res = B.one((season, lg, mid, str(DET_FIX / f"{mid}.parquet")))
        log(f"build {mid}: {res if isinstance(res, str) else {k: res.get(k) for k in ('press_src', 'sit', 'contacts', 'ts_mismatch', 'sec')}}")


def stage_sitx():
    import sitx as SX
    B.OUT = FIX; SX.XOUT = FIX
    for mid, (season, lg, _) in MATCHES.items():
        log(f"sitx {mid}: {SX.one((season, lg, mid))[1]}")


def stage_predict():
    import train as TR
    from model import LSTMGNN
    F = json.load(open(MAIN / "splits" / "fits.json"))
    for mid, (season, lg, fit) in MATCHES.items():
        S = F[fit]
        assert [season, mid] in S["apply"], f"{mid} 이 {fit} 적용 경기가 아님"
        assert mid not in {m for _, m in S["train"] + S["valid"]}, f"{mid} 이 {fit} 학습·검증에 있음"
        M = json.load(open(MAIN / "models" / fit / "manifest.json"))
        model = LSTMGNN(); model.load_state_dict(torch.load(MAIN / "models" / fit / "model.pt", map_location="cpu"))
        P = TR.predict_keys(model, FIX, [(season, mid)], M["pos_weight"], "cpu"); P["fit"] = fit
        out = FIX / "models" / fit; out.mkdir(parents=True, exist_ok=True)
        P.to_parquet(out / "pred_apply_fix1119.parquet", index=False)
        log(f"predict {mid} ({fit}): {len(P)} situations {json.dumps(TR.metrics(P.y5, P.xpr))}")


def stage_rows():
    B.OUT = MAIN                      # undo a switch to FIX made by an earlier stage (the other matches are read from the main folder)
    import rows_da as R
    R.XOUT = MAIN
    assert R.CP_CLOCK == "event"
    orig_read, orig_lab, orig_pred = R.read, R.label_segments, R.predictions

    def read(sub, season, mids):
        a = orig_read(sub, season, [m for m in mids if m not in MATCHES])
        fx = [m for m in mids if m in MATCHES]
        root = FIX
        fs = [root / sub / str(season) / f"{m}.parquet" for m in fx]
        b = [pd.read_parquet(f) for f in fs if f.exists()]
        return pd.concat([a] + b, ignore_index=True) if b else a

    def label_segments(season, mid):
        if mid in MATCHES:
            _, _, PH = R.tensor_mods()
            return PH.normalize(pd.read_parquet(LAB_FIX / str(season) / f"{mid}.parquet")), "labels26_fix1119"
        return orig_lab(season, mid)

    def predictions():
        P = orig_pred(); P = P[~P.match_id.isin(list(MATCHES))]
        Q = pd.concat([pd.read_parquet(f) for f in sorted((FIX / "models").glob("*/pred_apply*.parquet"))], ignore_index=True)
        Q = Q[["match_id", "input_i", "xpr", "fit"]].assign(xpr=lambda d: d.xpr.astype(float))
        P = pd.concat([P, Q], ignore_index=True)
        assert not P.duplicated(["match_id", "input_i"]).any()
        return P

    R.read, R.label_segments, R.predictions = read, label_segments, predictions
    R.ROUT = FINAL; FINAL.mkdir(parents=True, exist_ok=True)
    P = R.predictions(); checks = {}
    keep = ["match_id", "season", "league", "period", "t_star", "ts_star", "k0", "input_i", "def_team", "att_team", "api_pid", "player_id",
            "w", "pmax", "C_d", "xpr", "sumw", "fit", "kind", "result", "row_id", "row", "phase", "phase_gap_s", "zone", "ball_x", "ball_y",
            "y5", "since_loss_ms", "since_ourev_ms", "back_min_dx", "n_part", "is_presser", "lab_poss", "phase_fixed", "phase_prev_opp"]
    for season in (2024, 2025, 2026):
        S, D, C, qa = R.season_tables(season, P)
        D[keep].rename(columns={"t_star": "t", "w": "w_d"}).to_parquet(FINAL / f"press_sitdef_{season}.parquet", index=False)
        C.to_parquet(FINAL / f"press_rows_{season}.parquet", index=False)
        S.to_parquet(FINAL / f"press_sit_{season}.parquet", index=False)
        qa["fix1119"] = {str(m): dict(situations=int((S.match_id == m).sum()), cells=int((C.match_id == m).sum()),
                                      credit=float(C.loc[C.match_id == m, "value"].sum())) for m in MATCHES if MATCHES[m][0] == season}
        checks[season] = qa
        log(f"rows {season}: situations {qa['situations']}, credit_in_cells {qa['credit_in_cells_share']:.6f}, kind {qa['kind_share']}, fix {qa['fix1119']}")
    json.dump(dict(defaults=dict(tau=R.TAU, cp_ms=R.CP_MS, back_m=R.BACK_M, cp_clock=R.CP_CLOCK),
                   fix1119=dict(matches=sorted(MATCHES), note="공 좌표 바로잡은 두 경기(126358 전반, 165462 후반)를 같은 적합 모형으로 다시 냄"),
                   seasons=checks), open(FINAL / "rows_checks.json", "w"), indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    for st in (sys.argv[1:] or ["build", "sitx", "predict", "rows"]):
        log(f"stage {st}")
        {"build": stage_build, "sitx": stage_sitx, "predict": stage_predict, "rows": stage_rows}[st]()
    log("hits since start: " + str(len([h for h in redirect.hits() if h[:10] == time.strftime('%F')])))
