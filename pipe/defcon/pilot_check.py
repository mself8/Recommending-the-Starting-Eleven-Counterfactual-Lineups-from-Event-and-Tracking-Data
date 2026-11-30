"""DEFCON credits -> split into the two off-ball defence rows (T20 block, T21 allow), and pilot checks.

Rules
  block (T20) = disturbing (disturb_*), deterring (deter_pass), positional share of the intercepting or blocking player ((1 − p) x responsibility)
  allow (T21) = conceding (concede_*)
  removed shares = on-ball share p x D (intercepting or blocking player) · fouls (foul) · everything of goalkeepers · contact defenders (counted by the pressing rows)
  contacts: rows with kind == "obe" in events_v5 of the earlier pipeline (defender in pid, ball carrier in carrier, t0–t1). If the action time lies in
        [t0, t1 + 0.5 s] of the same carrier, the shares of the defenders of that interval are removed. The periods are split by the 10 Hz frame number (f0).
Checks: (1) per action, sum of credits = team value D (2) kept shares + removed shares = sum of credits (3) share of non-contact defenders in contact intervals
"""
from __future__ import annotations

import repo_paths as RP
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RAW = Path(f"{RP.RAW}/new_raw")
ROOT = Path(f"{RP.DATA}/pipe/defcon")
V5 = {2024: Path(f"{RP.UPSTREAM}/t2425_phase/sc_rep/events_v5"),
      2025: Path(f"{RP.UPSTREAM}/t2425_phase/sc_rep/events_v5"),
      2026: Path(f"{RP.DATA}/det26/sc_rep/events_v5")}
SLACK_MS = 500


def contact_table(lg: str, season: int, mid: int) -> pd.DataFrame:
    """obe rows -> (period_id, carrier, defender, t0_ms, t1_ms). The periods are split by the first-half length of the 10 Hz frame table (phase_rules.frames)."""
    v5 = pd.read_parquet(V5[season] / f"{mid}.parquet")
    o = v5[v5.kind == "obe"].copy()
    t = pq.read_table(RAW / lg / str(season) / "match" / str(mid) / "tracking.parquet", columns=["period_order", "frame_index"]).to_pandas()
    t = t[(t.frame_index % 3) == 0].drop_duplicates()
    F1 = int((t.period_order == 0).sum())
    o["period_id"] = np.where(o.f0 < F1, 1, 2)
    o["t0_ms"] = (o.t0 * 1000).round().astype(np.int64)
    o["t1_ms"] = (o.t1 * 1000).round().astype(np.int64)
    return o[["period_id", "carrier", "pid", "t0_ms", "t1_ms", "subtype"]].rename(columns={"pid": "defender"})


def contact_sets(ep: pd.DataFrame, ct: pd.DataFrame, side_of: dict) -> dict:
    """Action index -> set of object_ids of the contact defenders."""
    out = {}
    for i, r in ep.iterrows():
        pid = int(str(r.object_id).split("_")[1])
        m = ct[(ct.period_id == r.period_id) & (ct.carrier == pid) & (ct.t0_ms <= r.time_ms) & (r.time_ms <= ct.t1_ms + SLACK_MS)]
        if len(m):
            out[i] = {side_of[int(d)] for d in m.defender if int(d) in side_of}
    return out


def split_credits(cr: pd.DataFrame, ep: pd.DataFrame, gk_objs: set, contact: dict) -> pd.DataFrame:
    """Split each credit row into block, allow and removed shares. Credit of a row = kept shares + removed shares."""
    c = cr.copy()
    c["defense_type"] = c["defense_type"].astype(str)
    D = c["team_credit"].astype(float)
    p = c["index"].map(ep["p_target"]).astype(float).fillna(1.0)
    onball = np.where(c.defense_type.str.startswith("intercept"), p * D, 0.0)
    # if the intercepting player's weight is 1 (no intended target), all of it is on-ball
    onball = np.where(c.defense_type.str.startswith("intercept") & (c.weight.astype(float) >= 1 - 1e-9), c.player_credit, onball)
    c["onball"] = onball
    rest = c.player_credit.astype(float) - c.onball
    c["is_gk"] = c.defender.isin(gk_objs)
    c["is_contact"] = [d in contact.get(i, set()) for i, d in zip(c["index"], c.defender)]
    c["is_foul"] = c.defense_type.eq("foul")
    c["rm_onball"] = np.where(~c.is_gk & ~c.is_foul, c.onball, 0.0)
    c["rm_foul"] = np.where(c.is_foul & ~c.is_gk, c.player_credit, 0.0)
    c["rm_gk"] = np.where(c.is_gk, c.player_credit, 0.0)
    keep = rest.where(~c.is_gk & ~c.is_foul, 0.0)
    c["rm_contact"] = np.where(c.is_contact, keep, 0.0)
    keep = keep.where(~c.is_contact, 0.0)
    cat = c.defense_type
    c["T20"] = np.where(cat.str.startswith(("disturb", "deter", "intercept")), keep, 0.0)
    c["T21"] = np.where(cat.str.startswith("concede"), keep, 0.0)
    c["rm_other"] = keep - c.T20 - c.T21
    parts = c[["T20", "T21", "rm_onball", "rm_foul", "rm_gk", "rm_contact", "rm_other"]].sum(axis=1)
    assert np.allclose(parts, c.player_credit.astype(float), atol=1e-9), "남긴 몫 + 뺀 몫 ≠ 크레딧"
    # count: DEFCON weight (the on-ball share p is removed)
    w = c.weight.astype(float).fillna(0)
    w_on = np.where(c.defense_type.str.startswith("intercept") & ~c.is_gk, np.where(w >= 1 - 1e-9, w, p), 0.0)
    wk = (w - w_on) * (~c.is_gk & ~c.is_foul & ~c.is_contact)
    c["n20"] = np.where(cat.str.startswith(("disturb", "deter", "intercept")), wk, 0.0)
    c["n21"] = np.where(cat.str.startswith("concede"), wk, 0.0)
    return c


def conservation(cr: pd.DataFrame, ep: pd.DataFrame) -> dict:
    s = cr.groupby("index").player_credit.sum()
    d = (-ep["diff"]).astype(float)
    t = ep.defense_type.astype(str)
    df = pd.DataFrame({"D": d, "S": s.reindex(ep.index).fillna(0.0), "type": t})
    df["has_rows"] = df.index.isin(s.index)
    df["exact"] = (df.D - df.S).abs() < 1e-6
    by = df.groupby("type").agg(n=("D", "size"), exact=("exact", "mean"), D=("D", "sum"), S=("S", "sum"), no_rows=("has_rows", lambda x: float((~x).mean())))
    return dict(n_actions=len(df), exact_share=float(df.exact.mean()), sum_D=float(df.D.sum()), sum_credit=float(df.S.sum()),
                abs_D=float(df.D.abs().sum()), abs_gap=float((df.D - df.S).abs().sum()), by_type=by.round(4).reset_index().to_dict("records"))


def main(run: Path, matches: list, out_name="pilot_check"):
    import bepro_defcon as B
    from make_features import league_of, SEASON_OF
    res, allc, alle = {}, [], []
    for mid in matches:
        lg = league_of(mid)
        season = SEASON_OF[mid]
        cr = pd.read_parquet(run / "scores" / f"{mid}_credits.parquet")
        ep = pd.read_parquet(run / "scores" / f"{mid}_epv.parquet")
        lu = pd.read_parquet(ROOT / "conv" / "lineup" / f"{mid}.parquet")
        gk = set(lu.loc[lu.advanced_position == "goal_keeper", "object_id"])
        side_of = dict(zip(lu.player_id.astype(int), lu.object_id))
        ct = contact_table(lg, season, mid)
        cs = contact_sets(ep, ct, side_of)
        c = split_credits(cr, ep, gk, cs)
        cons = conservation(cr, ep)
        tot = c[["T20", "T21", "rm_onball", "rm_foul", "rm_gk", "rm_contact", "rm_other"]].sum().to_dict()
        in_contact = c[c["index"].isin(list(cs))]
        # in actions inside contact intervals, share of non-contact defenders in the absolute credit (two versions: goalkeepers excluded, on-ball share also excluded)
        a_all = in_contact[~in_contact.is_gk]
        noncontact_share = float(a_all.loc[~a_all.is_contact, "player_credit"].abs().sum() / max(a_all.player_credit.abs().sum(), 1e-12))
        pos = a_all.player_credit - a_all.onball
        noncontact_share_pos = float(pos[~a_all.is_contact].abs().sum() / max(pos.abs().sum(), 1e-12))
        res[mid] = dict(league=lg, conservation={k: v for k, v in cons.items() if k != "by_type"}, by_type=cons["by_type"],
                        partition=tot, n_actions_in_contact=len(cs), share_actions_in_contact=len(cs) / max(len(ep), 1),
                        noncontact_share_abs=noncontact_share, noncontact_share_abs_excl_onball=noncontact_share_pos)
        c["match_id"] = mid
        allc.append(c)
        ep2 = ep.copy()
        ep2["in_contact"] = ep2.index.isin(list(cs))
        alle.append(ep2)
    C = pd.concat(allc, ignore_index=True)
    E = pd.concat(alle)
    (run / "check").mkdir(exist_ok=True)
    C.to_parquet(run / "check" / f"{out_name}_credits_split.parquet")
    E.to_parquet(run / "check" / f"{out_name}_epv.parquet")
    json.dump(res, open(run / "check" / f"{out_name}.json", "w"), ensure_ascii=False, indent=1, default=float)
    return res, C, E


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--matches", type=int, nargs="+", required=True)
    ap.add_argument("--name", default="pilot_check")
    a = ap.parse_args()
    r, C, E = main(Path(a.run), a.matches, a.name)
    print(json.dumps(r, ensure_ascii=False, indent=1, default=float)[:6000])


def team_xg_correlation(C: pd.DataFrame, E: pd.DataFrame) -> dict:
    """Team-match level: correlation of the defending team's DEFCON sum (all credits) and of its block + allow sum with the opponent's xG (penalties excluded)."""
    xg = pd.read_parquet(f"{RP.DATA}/xg/shot_xg.parquet")
    rows = []
    for mid, g in C.groupby("match_id"):
        lu = pd.read_parquet(ROOT / "conv" / "lineup" / f"{mid}.parquet")
        team_of = dict(zip(lu.object_id, lu.team_id))
        teams = lu.team_id.unique()
        g = g.assign(team=g.defender.map(team_of))
        x = xg[(xg.game_id == mid) & (xg.pen == 0)]
        for t in teams:
            opp = [u for u in teams if u != t][0]
            gt = g[g.team == t]
            rows.append(dict(match_id=mid, team_id=int(t), defcon=float(gt.player_credit.sum()), t20=float(gt.T20.sum()),
                             t21=float(gt.T21.sum()), t2021=float(gt.T20.sum() + gt.T21.sum()),
                             opp_npxg=float(x[x.team_id == opp].xg.sum())))
    T = pd.DataFrame(rows)
    out = dict(n_team_matches=len(T))
    for c in ("defcon", "t2021", "t20", "t21"):
        out[f"r_{c}_vs_opp_npxg"] = float(T[c].corr(T.opp_npxg))
        out[f"rho_{c}_vs_opp_npxg"] = float(T[c].corr(T.opp_npxg, method="spearman"))
    return out, T
