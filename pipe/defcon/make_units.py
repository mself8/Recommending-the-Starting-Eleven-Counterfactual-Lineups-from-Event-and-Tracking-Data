"""DEFCON credits -> action units (units format of the tensor step) and cells for T20 block and T21 allow.

Boundary rules (pilot_check.split_credits): remove the on-ball share p x D of the intercepting or blocking player, fouls, everything of goalkeepers, and the shares of contact defenders.
  block (T20) = disturbing, deterring and the positional share of the intercepting player; allow (T21) = conceding. count = remaining DEFCON weight, value = remaining credit.
The contact source is the same as for the pressing rows (tensor config): 2024–25 = detect5/events_v5, 2026 = det26_m2425/sc_rep/events_v5.
units format (same columns as tensor/units of the tensor step): match_id, season, src="defcon", key (offball_block, offball_allow), player_id (canonical ID),
  api_pid (v2 ID), team_id (defending team), period, t (seconds elapsed within the period), x, y (defender position, defending team's attacking direction, L x W m of that venue), L, W,
  count, val_direct, vaep (NaN) + DEFCON columns (defense_type, from_action, actor_api_pid, fit).
cells: built by calling assemble.assemble_match of the tensor step unchanged, with the same phase and zone rules (row 70 = T20, 71 = T21).
Outputs: <full>/units/<season>/<mid>.parquet, <full>/cells/<season>/<mid>.parquet, <full>/units/_qa.jsonl
"""
from __future__ import annotations

import repo_paths as RP
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
TENSOR = Path(f"{RP.REPO}/pipe/tensor")
sys.path.insert(0, str(TENSOR))          # config, phase, zones and assemble of the tensor step (read only)
sys.path.insert(1, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import assemble as AS  # noqa: E402
import config as TCFG  # noqa: E402
import phase as PH  # noqa: E402
from pilot_check import split_credits  # noqa: E402

RAW = Path(f"{RP.RAW}/new_raw")
MD = Path(f"{RP.DATA}")
# after the 2026 import (ingest26): 2026 detections, labels, lineups and units use the superset from the import (existing matches are identical to the existing files)
ING = MD / "pipe" / "ingest26"
CONTACT = {2024: MD / "pipe" / "detect5" / "events_v5", 2025: MD / "pipe" / "detect5" / "events_v5",
           2026: ING / "det26_m2425" / "sc_rep" / "events_v5"}
LINEUPS = MD / "pipe" / "labels26" / "lineups.parquet"
TUNITS = MD / "pipe" / "tensor26" / "units"
TUNITS_OLD = MD / "pipe" / "tensor" / "units"
TCFG.PHASE_DIR = MD / "pipe" / "labels26" / "phase_clear"      # 2024 and 2025 are links to the existing folders, 2026 = existing + new
SHIFT_EXCLUDED = set(json.load(open(ING / "excluded_tracking_2026_shift.json"))["match_ids"])
SLACK_MS = 500


def contact_table(lg: str, season: int, mid: int):
    """obe rows -> (period_id, carrier, defender, t0_ms, t1_ms). The periods are split by the first-half length of the 10 Hz frame table (frames of the earlier pipeline)."""
    f = CONTACT[season] / f"{mid}.parquet"
    if not f.exists():
        return None
    v5 = pd.read_parquet(f)
    o = v5[v5.kind == "obe"].copy()
    t = pq.read_table(RAW / lg / str(season) / "match" / str(mid) / "tracking.parquet", columns=["period_order", "frame_index"]).to_pandas()
    t = t[(t.frame_index % 3) == 0].drop_duplicates()
    F1 = int((t.period_order == 0).sum())
    o["period_id"] = np.where(o.f0 < F1, 1, 2)
    o["t0_ms"] = (o.t0 * 1000).round().astype(np.int64)
    o["t1_ms"] = (o.t1 * 1000).round().astype(np.int64)
    return o[["period_id", "carrier", "pid", "t0_ms", "t1_ms"]].rename(columns={"pid": "defender"})


def contact_sets(ep: pd.DataFrame, ct: pd.DataFrame, side_of: dict) -> dict:
    out = {}
    if ct is None or not len(ct):
        return out
    g = {k: v for k, v in ct.groupby(["period_id", "carrier"])}
    for i, r in ep.iterrows():
        pid = int(str(r.object_id).split("_")[1])
        m = g.get((int(r.period_id), pid))
        if m is None:
            continue
        m = m[(m.t0_ms <= r.time_ms) & (r.time_ms <= m.t1_ms + SLACK_MS)]
        if len(m):
            out[i] = {side_of[int(d)] for d in m.defender if int(d) in side_of}
    return out


def build(mid: int, lg: str, season: int, full: Path, fit: str, write=True) -> dict:
    cr = pd.read_parquet(full / "scores" / f"{mid}_credits.parquet")
    ep = pd.read_parquet(full / "scores" / f"{mid}_epv.parquet")
    lu = pd.read_parquet(full / "conv" / "lineup" / f"{mid}.parquet")
    gk = set(lu.loc[lu.advanced_position == "goal_keeper", "object_id"])
    side_of = dict(zip(lu.player_id.astype(int), lu.object_id))
    team_of = dict(zip(lu.object_id, lu.team_id.astype(int)))
    ct = contact_table(lg, season, mid)
    cs = contact_sets(ep, ct, side_of)
    c = split_credits(cr, ep, gk, cs)
    qa = dict(match_id=mid, season=season, league=lg, fit=fit, contact_src=ct is not None, shift_excluded=mid in SHIFT_EXCLUDED, n_actions=len(ep), n_credit_rows=len(c),
              n_actions_in_contact=len(cs), sum_credit=float(c.player_credit.sum()),
              **{k: float(c[k].sum()) for k in ("T20", "T21", "rm_onball", "rm_foul", "rm_gk", "rm_contact", "rm_other")})
    # action units
    keep20 = (c.n20 > 0) | (c.T20 != 0)
    keep21 = (c.n21 > 0) | (c.T21 != 0)
    U = pd.concat([c[keep20].assign(key="offball_block", count=c.n20, val_direct=c.T20),
                   c[keep21].assign(key="offball_allow", count=c.n21, val_direct=c.T21)], ignore_index=True)
    # pitch size: L and W from the units of the tensor step (else 105 x 68)
    L, W, lw_src = 105.0, 68.0, "default_105x68"
    tu = TUNITS / str(season) / f"{mid}.parquet"
    if not tu.exists():
        tu = TUNITS_OLD / str(season) / f"{mid}.parquet"
    if tu.exists():
        # in the units of the tensor step, tracking-based sources (offball, obe, obr, po) use the actual pitch size of the venue, event-based sources use 105 x 68.
        # DEFCON units replace tracking-based off-ball rows, so they use that size.
        lw = pd.read_parquet(tu, columns=["L", "W", "src"])
        for s_ in ("offball", "obe", "obr", "po"):
            g = lw[lw.src == s_][["L", "W"]].drop_duplicates()
            if len(g) == 1:
                L, W, lw_src = float(g.L.iloc[0]), float(g.W.iloc[0]), f"tensor_units:{s_}"
                break
    # defender position: def_ax, def_ay are in the attacking direction of the attacking team (opponent), 105 x 68 m -> flip to the defending team's attacking direction and scale to L x W
    U["x"] = (105.0 - U.def_ax) / 105.0 * L
    U["y"] = (68.0 - U.def_ay) / 68.0 * W
    U["L"], U["W"] = L, W
    U["t"] = U.t_sec.astype(float)
    U["period"] = U.period_id.astype(int)
    U["api_pid"] = U.defender_pid.astype(np.int64)
    U["team_id"] = U.defender.map(team_of).astype(float)
    Lu = pd.read_parquet(LINEUPS, filters=[("match_id", "==", mid)], columns=["api_pid", "player_id"])
    a2c = dict(zip(Lu.api_pid.astype(np.int64), Lu.player_id.astype(np.int64)))
    U["player_id"] = U.api_pid.map(a2c).fillna(-1).astype(np.int64)
    U = U.assign(match_id=mid, season=season, src="defcon", vaep=np.nan, from_action=U["index"].astype(int),
                 actor_api_pid=U.actor_pid.astype(np.int64), fit=fit)
    cols = ["match_id", "season", "src", "key", "player_id", "api_pid", "team_id", "period", "t", "x", "y", "L", "W", "count",
            "val_direct", "vaep", "from_action", "actor_api_pid", "defense_type", "fit"]
    U = U[cols].reset_index(drop=True)
    qa.update(n_units=len(U), units_no_player=int((U.player_id < 0).sum()), lw_src=lw_src,
              units_T20=float(U.loc[U.key == "offball_block", "val_direct"].sum()), units_T21=float(U.loc[U.key == "offball_allow", "val_direct"].sum()))
    # cells: assembly function of the tensor step (same phase and zone rules)
    S = PH.load_segments(season, mid)
    qa["phase_labels"] = S is not None
    cells = None
    if S is not None and len(U):
        cells, U2, aq, st, nun = AS.assemble_match(U.copy(), S, season, mid, stage="v1")
        qa.update(cells=len(cells), cells_T20=float(cells.loc[cells.row == 70, "value"].sum()), cells_T21=float(cells.loc[cells.row == 71, "value"].sum()),
                  phase_unknown=int(aq.get("phase_unknown", 0)), no_player=int(aq.get("no_player", 0)),
                  defensive_phase_share=float((U2.phase >= 5).mean()) if len(U2) else np.nan)
    if write:
        for sub in ("units", "cells"):
            (full / sub / str(season)).mkdir(parents=True, exist_ok=True)
        U.to_parquet(full / "units" / str(season) / f"{mid}.parquet", index=False)
        if cells is not None:
            cells.to_parquet(full / "cells" / str(season) / f"{mid}.parquet", index=False)
    return qa


def run_one(args):
    mid, lg, season, full, fit = args
    try:
        return build(mid, lg, season, Path(full), fit)
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(match_id=mid, status="error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1200:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default=f"{RP.DATA}/pipe/defcon/full")
    ap.add_argument("--split_file", default=f"{RP.DATA}/pipe/defcon/splits/full_splits_v2.json")
    ap.add_argument("--matches", type=int, nargs="*", default=None, help="비우면 점수가 있는 경기 전부")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fit", default=None, help="적합 이름을 직접 줄 때(2026 새 경기 = s2026)")
    a = ap.parse_args()
    full = Path(a.full)
    sp = json.load(open(a.split_file))
    fit_of = {m: k for k, v in sp.items() for m in v["apply"]}
    have = sorted(int(p.name.split("_")[0]) for p in (full / "scores").glob("*_credits.parquet"))
    mids = a.matches if a.matches else have
    inv = pd.concat([pd.read_csv(f"{RP.DATA}/pipe/defcon/splits/inventory_{s}.csv") for s in (2024, 2025, 2026)])
    meta = inv.set_index("match_id")[["league", "season"]]
    jobs = [(m, meta.at[m, "league"], int(meta.at[m, "season"]), str(full), a.fit or fit_of.get(m, "?")) for m in mids if m in meta.index]
    from concurrent.futures import ProcessPoolExecutor
    log = open(full / "units_qa.jsonl", "a")
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_one, jobs):
            log.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
            log.flush()
            if r.get("status") == "error":
                print(json.dumps(r, ensure_ascii=False)[:600], flush=True)
    print("done", len(jobs))
