"""Recount the 9 pressing rows (T11–T19) per strong-pressure situation. CPU, per season.

Inputs (outputs of build.py, sitx.py, train.py)
  sit   strong-pressure situations (paper definition: first crossing of 0.9 by the pressure intensity on the ball carrier, 5 s gap, presser at least 2 m/s) and the 5-second regain label y5
  sitd  situation x defender (w > 0): w, pmax (largest pressure intensity put on any single opponent)
  sitx  counter-press clock (since_loss_ms), minimum dx of the attacking team's passes (back_min_dx), 12-zone index of the ball position at k0 (zone; attacking team's direction = the rule for reading defensive actions)
  pred  xPr per situation (fits by the season rule: 2024 = out-of-fold predictions of the 5 folds, 2025 <- 2024, 2026 <- 2024–25)
Definitions (defaults; in brackets = values tried in the sensitivity analysis)
  participation  pmax of defender d > TAU (0.5; the threshold for entering the share weight of paper Sec. 2.5 = w_d > 0) (0.7, 0.9)
  share          C_d = xPr x w_d / Σ_(defending team) w (the shares of the participants sum to xPr)
  kind           counter-press: the attacking team's (opponent's) current possession came in play from our possession, and the situation starts within CP_MS (5 s) of that turnover
                 press: not a counter-press and at least 2 participating defenders · pressure: not a counter-press and 1 participant
  result         regain/break-up = y5 (exPressV2 label) > forced backward = within 5 s a pass or cross of the attacking team with dx in the attacking direction ≤ BACK_M (−8 m; same value as the forced-backward rule of the earlier pipeline) (−5, −12)
                 > no result
  phase          our defending phase that pairs with the opponent's attacking phase at k0 (tensor phase.assign_prev_opp: the last opponent possession segment that started before k0)
  zone           12-zone index of the ball position at k0 (opponent's attacking direction, actual pitch size)
  row            kind x result -> T11–T19 (pressure, press, counter-press x regain/break-up, forced backward, no result)
Outputs
  values/press/press_sitdef_<season>.parquet  defender-situation table (one line per participant)
  values/press/press_rows_<season>.parquet    player-match x row x zone x phase cells (tensor cells format: match_id, player_id, row, zone, phase, count, value + row_id)
  values/press/rows_checks.json, rows_results.md
Usage: python rows_da.py [--seasons 2024,2025,2026]
"""
from __future__ import annotations
import argparse, json, os, sys
from functools import lru_cache
from pathlib import Path
import repo_paths as RP
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B  # noqa: E402

TAU = 0.5
CP_MS = 5000.0
# counter-press clock: "event" (default: from our last on-ball event) or "ball_state" (the first version = the files directly under values/press/).
# Switch to PRESS_CP_CLOCK=ball_state only to rebuild the first version.
CP_CLOCK = os.environ.get("PRESS_CP_CLOCK", "event")
BACK_M = -8.0
SENS_TAU = (0.5, 0.7, 0.9)
SENS_BACK = (-5.0, -8.0, -12.0)
LABEL_DIRS = [Path(f"{RP.DATA}") / "pipe" / "labels" / "phase_clear", Path(f"{RP.DATA}") / "pipe" / "ingest26" / "labels" / "phase_clear"]
MERGED = Path(f"{RP.DATA}") / "pipe" / "ingest26" / "a26_merged"
XOUT = Path(os.environ.get("PRESS_SITX_OUT", B.OUT))      # location of sitx and sitd (can be changed for tests)
ROUT = Path(os.environ.get("PRESS_ROWS_OUT", B.OUT))      # output location of this script
KIND = ["압박", "프레싱", "역압박"]
RES = ["탈환·끊음", "후방 유도", "결과 없음"]
ROW = {(k, r): f"T{11 + 3 * i + j}" for i, k in enumerate(KIND) for j, r in enumerate(RES)}
PHASE_FIX = 8   # 'defending transition' (tensor PHASES order: attacking 0–4, defending 5–9 = opponent's attacking phase + 5, transition = 3)


@lru_cache(maxsize=1)
def tensor_mods():
    """Code of the tensor step (read only): row numbers, phase assignment, player IDs. Because of the new 2026 matches, the paths are switched to the merged view inside this process only (same as ingest26 check_tensor_compat)."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(B.TENSOR))
    import config as CFG
    CFG.A26 = MERGED; CFG.V1_TREE = MERGED / "raw-data-2026"; CFG.VAEP_DIR = MERGED / "vaep_all"
    import events as EV
    import phase as PH
    return CFG, EV, PH


def label_segments(season, mid):
    _, _, PH = tensor_mods()
    for d in LABEL_DIRS:
        f = d / str(season) / f"{mid}.parquet"
        if f.exists():
            return PH.normalize(pd.read_parquet(f)), ("ingest26" if "ingest26" in str(d) else "labels")
    return None, None


def read(sub, season, mids):
    root = XOUT if sub in ("sitx", "sitd") else B.OUT
    fs = [root / sub / str(season) / f"{m}.parquet" for m in mids]
    fs = [f for f in fs if f.exists()]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def predictions():
    P = [pd.read_parquet(f) for f in sorted((B.OUT / "models").glob("*/pred_apply*.parquet"))]
    P = pd.concat(P, ignore_index=True)
    assert not P.duplicated(["match_id", "input_i"]).any(), "한 상황에 예측이 두 개"
    return P[["match_id", "input_i", "xpr", "fit"]].assign(xpr=lambda d: d.xpr.astype(float))


def classify(S, Dd, tau=TAU, back_m=BACK_M, clock=CP_CLOCK):
    """S (situations) + Dd (situation x defender) -> kind, result and row of each situation, participation flags."""
    part = Dd.pmax > tau
    npart = Dd[part].groupby(["match_id", "input_i"]).size().rename("n_part")
    S = S.drop(columns=["n_part"], errors="ignore").merge(npart, on=["match_id", "input_i"], how="left")
    S["n_part"] = S.n_part.fillna(0).astype(int)
    sl = S.since_loss_ms if clock == "ball_state" else S.since_ourev_ms
    cp = sl.le(CP_MS) & sl.notna()
    S["kind"] = np.where(cp, "역압박", np.where(S.n_part >= 2, "프레싱", "압박"))
    back = S.back_min_dx.le(back_m) & S.back_min_dx.notna()
    S["result"] = np.where(S.y5.astype(bool), "탈환·끊음", np.where(back, "후방 유도", "결과 없음"))
    S["row_id"] = [ROW[(k, r)] for k, r in zip(S.kind, S.result)]
    return S, part


def sum_check(S, D):
    """Largest |Σ_participants C_d − xPr| over situations (must be 0 at the default threshold 0.5, where participants = w > 0)."""
    g = D.groupby(["match_id", "input_i"]).C_d.sum()
    x = S.set_index(["match_id", "input_i"]).xpr.reindex(g.index)
    d = (g - x).abs()
    return float(d.max()) if d.notna().any() else float("nan")


def season_tables(season, P, only=None):
    CFG, EV, PH = tensor_mods()
    mids = [m for s, lg, m, _ in B.match_list([season]) if not only or m in only]
    S = read("sit", season, mids); Dd = read("sitd", season, mids); X = read("sitx", season, mids)
    qa = dict(season=season, matches_listed=len(mids), matches_sit=int(S.match_id.nunique()) if len(S) else 0,
              matches_sitx=int(X.match_id.nunique()) if len(X) else 0)
    S = S.merge(X.drop(columns=["L", "W"]), on=["match_id", "input_i"], how="left").merge(P, on=["match_id", "input_i"], how="left")
    qa["sit_no_sitx"] = int(S.zone.isna().sum())
    qa["sit_no_pred"] = int(S.xpr.isna().sum())
    # phase (labels per match)
    ph = np.full(len(S), -1, np.int16); gap = np.full(len(S), np.nan); lab_src = {}; labp = np.full(len(S), "nolabel", object)
    for mid, idx in S.groupby("match_id").groups.items():
        Sg, src = label_segments(season, mid); lab_src[src] = lab_src.get(src, 0) + 1
        if Sg is None:
            continue
        U = S.loc[idx, ["period", "t_star", "def_team"]].rename(columns={"t_star": "t", "def_team": "team_id"})
        p_, _, g_ = PH.assign_prev_opp(U, Sg)
        ph[S.index.get_indexer(idx)] = p_; gap[S.index.get_indexer(idx)] = g_
        _, st_, _ = PH.assign(U, Sg, tol=0.0)            # team in possession according to the label at k0 (for checks)
        att = S.loc[idx, "att_team"].to_numpy(); dfn = S.loc[idx, "def_team"].to_numpy()
        labp[S.index.get_indexer(idx)] = np.where(st_ == att, "att", np.where(st_ == dfn, "def", "none"))
    S["phase"] = ph; S["phase_gap_s"] = gap; S["lab_poss"] = labp
    # Situations whose label at the start gives possession to the pressing team (us) are all kept, but their phase is set to 'defending transition'.
    # In our phase set, transition also contains the SkillCorner chaotic phase, so the paired attacking phase is taken as transition. Kind and result are unchanged.
    S["phase_prev_opp"] = S.phase.astype(np.int16)
    S["phase_fixed"] = S.lab_poss.eq("def")
    S.loc[S.phase_fixed, "phase"] = PHASE_FIX
    qa["label_src"] = lab_src; qa["sit_phase_unknown"] = int((S.phase < 0).sum())
    assert S.loc[S.phase_fixed, "phase"].eq(PHASE_FIX).all()
    qa["phase_gap_gt0"] = float((S.phase_gap_s > 0).mean()); qa["phase_gap_gt3s"] = float((S.phase_gap_s > 3).mean())
    S, part = classify(S, Dd)
    # defender-situation table
    D = Dd[part].merge(S[["match_id", "input_i", "season", "league", "period", "t_star", "ts_star", "k0", "def_team", "att_team", "xpr", "fit",
                          "sumw", "kind", "result", "row_id", "phase", "phase_gap_s", "zone", "ball_x", "ball_y", "y5", "since_loss_ms", "since_ourev_ms", "back_min_dx",
                          "n_part", "presser", "lab_poss", "phase_fixed", "phase_prev_opp"]], on=["match_id", "input_i"], how="left")
    D["C_d"] = D.xpr * D.w / D.sumw
    pid = np.full(len(D), -1, np.int64); miss = 0
    for mid, idx in D.groupby("match_id").groups.items():
        _, a2c, _ = EV.id_maps(EV.roster(int(mid)))
        v = np.array([a2c.get(int(a), -1) for a in D.loc[idx, "api_pid"]], np.int64)
        pid[D.index.get_indexer(idx)] = v; miss += int((v < 0).sum())
    D["player_id"] = pid
    D["row"] = D.row_id.map({r: CFG.ROW_IDS.index(r) for r in ROW.values()}).astype(np.int16)
    D["is_presser"] = D.api_pid == D.presser
    qa["sitdef_rows"] = len(D); qa["player_unmapped"] = miss
    # cell table (only participations with phase, zone, player and prediction)
    ok = (D.phase >= 0) & (D.zone >= 0) & (D.player_id >= 0) & D.C_d.notna()
    C = (D[ok].groupby(["match_id", "player_id", "row", "zone", "phase"], sort=True)
         .agg(count=("C_d", "size"), value=("C_d", "sum")).reset_index())
    C["row_id"] = C.row.map({CFG.ROW_IDS.index(r): r for r in ROW.values()})
    C = C.astype(dict(match_id=np.int64, player_id=np.int64, row=np.int16, zone=np.int8, phase=np.int8, count=np.float32, value=np.float32))
    # checks and distributions
    Sp = S[S.xpr.notna()]
    tot = float(Sp.xpr.sum())
    qa.update(situations=int(len(S)), situations_pred=int(len(Sp)), participants=int(len(D)), participants_per_sit=float(len(D) / max(len(S), 1)),
              defenders_unique=int(D.api_pid.nunique()),
              credit_total=tot, credit_in_cells=float(C.value.sum()), credit_in_cells_share=float(C.value.sum() / tot) if tot else float("nan"),
              credit_lost_phase=float(D.loc[(D.phase < 0) & D.C_d.notna(), "C_d"].sum()), credit_lost_zone=float(D.loc[(D.zone < 0) & D.C_d.notna(), "C_d"].sum()),
              credit_lost_player=float(D.loc[(D.player_id < 0) & D.C_d.notna(), "C_d"].sum()),
              count_in_cells=float(C["count"].sum()), sum_check=sum_check(S, D),
              kind_share=S.kind.value_counts(normalize=True).round(4).to_dict(), result_share=S.result.value_counts(normalize=True).round(4).to_dict(),
              row_share_sit=S.row_id.value_counts(normalize=True).sort_index().round(4).to_dict(),
              row_count=C.groupby("row_id")["count"].sum().astype(int).to_dict(), row_value=C.groupby("row_id").value.sum().round(2).to_dict(),
              row_value_per_count=(C.groupby("row_id").value.sum() / C.groupby("row_id")["count"].sum()).round(4).to_dict(),
              y5_rate=float(S.y5.mean()), cp_rate=float((S.kind == "역압박").mean()),
              lab_poss=S.groupby("lab_poss").agg(share=("y5", "size"), y5=("y5", "mean"), xpr=("xpr", "mean"), credit=("xpr", "sum")).assign(
                  share=lambda d: d.share / len(S), credit=lambda d: d.credit / tot if tot else np.nan).round(4).to_dict("index"),
              lab_poss_def_gap_median_s=float(S.loc[S.lab_poss == "def", "phase_gap_s"].median()) if (S.lab_poss == "def").any() else None,
              phase_fixed_n=int(S.phase_fixed.sum()), phase_fixed_share=float(S.phase_fixed.mean()),
              phase_fixed_credit_share=float(S.loc[S.phase_fixed & S.xpr.notna(), "xpr"].sum() / tot) if tot else float("nan"),
              phase_fixed_participants=int(D.phase_fixed.sum()),
              phase_share=D[ok].groupby("phase").size().div(ok.sum()).round(4).to_dict(),
              by_league={lg: dict(situations=int(len(g)), kind=g.kind.value_counts(normalize=True).round(4).to_dict()) for lg, g in S.groupby("league")})
    # sensitivity: participation threshold, forced-backward distance
    sens = {}
    for tau in SENS_TAU:
        St, pt = classify(S, Dd, tau=tau)
        Dt = Dd[pt].merge(St[["match_id", "input_i", "row_id", "xpr", "sumw"]], on=["match_id", "input_i"])
        sens[f"tau_{tau}"] = dict(kind_share=St.kind.value_counts(normalize=True).round(4).to_dict(),
                                  participants=int(len(Dt)), participants_per_sit=round(len(Dt) / max(len(St), 1), 3),
                                  credit_share_participants=round(float((Dt.xpr * Dt.w / Dt.sumw).sum() / tot), 4) if tot else None,
                                  row_count=Dt.row_id.value_counts().sort_index().to_dict())
    for clk in ("ball_state", "event"):
        St, pt = classify(S, Dd, clock=clk)
        Dt = Dd[pt].merge(St[["match_id", "input_i", "row_id", "phase_fixed"]], on=["match_id", "input_i"])
        sens[f"clock_{clk}"] = dict(kind_share=St.kind.value_counts(normalize=True).round(4).to_dict(),
                                    kind_share_fixed=St[St.phase_fixed].kind.value_counts(normalize=True).round(4).to_dict(),
                                    kind_share_notfixed=St[~St.phase_fixed].kind.value_counts(normalize=True).round(4).to_dict(),
                                    row_count=Dt.row_id.value_counts().sort_index().to_dict())
    for bm in SENS_BACK:
        St, _ = classify(S, Dd, back_m=bm)
        sens[f"back_{bm}"] = dict(result_share=St.result.value_counts(normalize=True).round(4).to_dict())
    qa["sensitivity"] = sens
    return S, D, C, qa


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seasons", default="2024,2025,2026"); ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="", help="시험용: 경기 id 쉼표 목록")
    a = ap.parse_args()
    only = {int(x) for x in a.only.split(",")} if a.only else None
    P = predictions(); checks = {}
    for season in [int(s) for s in a.seasons.split(",")]:
        S, D, C, qa = season_tables(season, P, only)
        keep = ["match_id", "season", "league", "period", "t_star", "ts_star", "k0", "input_i", "def_team", "att_team", "api_pid", "player_id",
                "w", "pmax", "C_d", "xpr", "sumw", "fit", "kind", "result", "row_id", "row", "phase", "phase_gap_s", "zone", "ball_x", "ball_y",
                "y5", "since_loss_ms", "since_ourev_ms", "back_min_dx", "n_part", "is_presser", "lab_poss", "phase_fixed", "phase_prev_opp"]
        ROUT.mkdir(parents=True, exist_ok=True)
        D[keep].rename(columns={"t_star": "t", "w": "w_d"}).to_parquet(ROUT / f"press_sitdef_{season}{a.tag}.parquet", index=False)
        C.to_parquet(ROUT / f"press_rows_{season}{a.tag}.parquet", index=False)
        S.to_parquet(ROUT / f"press_sit_{season}{a.tag}.parquet", index=False)
        checks[season] = qa
        print(season, json.dumps({k: qa[k] for k in ("matches_listed", "situations", "situations_pred", "participants", "credit_in_cells_share",
                                                     "kind_share", "result_share", "player_unmapped", "sit_phase_unknown")}, ensure_ascii=False), flush=True)
    json.dump(dict(defaults=dict(tau=TAU, cp_ms=CP_MS, back_m=BACK_M, cp_clock=CP_CLOCK), seasons=checks), open(ROUT / f"rows_checks{a.tag}.json", "w"),
              indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
