"""Builds the defensive targets: prevented points × DEFCON blocks (preparation for the defensive split experiment; no training).
Definition
  Segments : opponent attacking segments (labels26/attempts_clear + points_clear_seg, phases 0–4). Prevented points = max(0, mean segment points of that phase − actual points).
  Means    : one per phase (shared by the whole league). Training seasons of each test only: A (train 2024 → test 2025) = 2024, B (train 2024–25 → test 2026) = 2024–25. Only segments of training matches (exclude_v3 removed) are used.
             The same means are used for the test-season targets (for evaluation) ⇒ the 2024 and 2025 values differ between A and B, so the folders are separate: final_vaep_def/A/{2024,2025}.parquet · final_vaep_def/B/{2024,2025,2026}.parquet
  Timing   : the same final rule as definition S6. Calls final_defs.assign_final unchanged (attaches the defending team's blocks to the attacking team's segments: [t_start − 0.1 s, t_end), on overlap the later-starting segment, for shots the rule "within 3 s of the segment end" — block rows whose defense_type is *_shot).
  Split    : in proportion to the size of the DEFCON blocks (key = offball_block, val_direct > 0), among the outfield players of the defending team who have a block in that segment. Goalkeepers (lineups is_gk of that match) are removed from numerator and denominator. Points of segments without blocks are dropped.
             DEFCON data = defcon/full/deliver/<season>/actions_T20_T21.parquet; the two matches with corrected ball coordinates (126358 · 165462) come from defcon/fix1119/deliver.
Output columns: the columns of final_vaep/<season>.parquet as they are (attacking v_* included) + d_hb · d_mb · d_lb · d_dt · d_ds (high block, medium block, low block, defending transition, defending set play = opponent phases 0–4; match totals, not per 90 minutes) + has_def.
             Matches without DEFCON rows (126485 in 2024) get d_* = missing (NaN) and has_def = False (unknown, not 0 points). The training code removes the defensive cells of those rows from the loss.
Other outputs: final_vaep_def/means.json, final_vaep_def/{A,B}/<season>_drops.parquet (prevented-point totals and dropped points per match, defending team and phase), MD5SUMS.txt
Run: nice -n 19 python def_targets.py build          (stops instead of overwriting existing files)
"""
import repo_paths as RP
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
sys.path.insert(0, f"{RP.REPO}/pipe/player_points")
from final_defs import assign_final                                                     # final timing rule of S6 (the same function)

PIPE = Path(f"{RP.DATA}/pipe"); LAB = PIPE / "labels26"; PP = PIPE / "player_phase_points"; DEFC = PIPE / "defcon"; OUTD = PP / "final_vaep_def"
EXCL = set(int(m) for m in pd.read_csv(PIPE / "model" / "points_v3" / "root" / "exclude_v3.csv").query("exclude").match_id)
PHD = ["hb", "mb", "lb", "dt", "ds"]; DCOL = [f"d_{p}" for p in PHD]; SPLIT = {"A": ([2024], 2025), "B": ([2024, 2025], 2026)}   # test: (training seasons, test season)


def load_segments():
    """All attacking segments (435,766 rows): attempt_id · match · season · attacking team (team_id) · defending team (opp_id) · half · phase · times · points. Row number = segment number."""
    A = pd.read_parquet(LAB / "attempts_clear.parquet", columns=["attempt_id", "match_id", "season", "team_id", "opp_id", "period", "phase_code", "t_start", "t_end"]).merge(pd.read_parquet(LAB / "points_clear_seg.parquet", columns=["attempt_id", "pts"]), on="attempt_id", how="left", validate="one_to_one")
    assert A.pts.notna().all() and A.phase_code.isin(range(5)).all() and (A.team_id != A.opp_id).all(); return A.reset_index(drop=True)


def gk_set():
    L = pd.read_parquet(LAB / "lineups.parquet", columns=["match_id", "player_id", "is_gk"]); L = L[L.is_gk.astype(bool)]; return set(zip(L.match_id.astype(int), L.player_id.astype(int)))


def load_blocks(season, gk):
    """DEFCON block rows of the season (positive, outfield players) and the set of matches that have DEFCON values. Two matches use the corrected version."""
    cols = ["match_id", "key", "player_id", "team_id", "period", "t", "val_direct", "defense_type"]; D = pd.read_parquet(DEFC / "full" / "deliver" / str(season) / "actions_T20_T21.parquet", columns=cols); fx = DEFC / "fix1119" / "deliver" / str(season) / "actions_T20_T21.parquet"
    if fx.exists():
        X = pd.read_parquet(fx, columns=cols); assert not (set(X.match_id) & set(D.match_id)), "바로잡은 경기가 이미 full에 있다"; D = pd.concat([D, X], ignore_index=True)
    have = set(int(m) for m in D.match_id.unique()); b = D[(D.key == "offball_block") & (D.val_direct > 0)].copy(); b["team_id"] = b.team_id.astype("int64")
    is_gk = np.fromiter(((m, p) in gk for m, p in zip(b.match_id.astype(int), b.player_id.astype(int))), bool, len(b)); n_gk = int(is_gk.sum()); b = b[~is_gk].reset_index(drop=True); b["shot"] = b.defense_type.str.endswith("_shot"); return b, have, n_gk


def assign_blocks(b, A):
    """Block rows → row number of the opponent (attacking team) segment (−1 = not attached). Inputs: the segments A of one season (row numbers kept) and the blocks b."""
    out = np.full(len(b), -1, np.int64); seg = {k: g.sort_values("t_start") for k, g in A.groupby(["match_id", "period", "team_id"])}
    own = {k: np.sort(g.t_start.to_numpy()) for k, g in A.groupby(["match_id", "period", "team_id"])}; teams = {m: sorted(set(g.team_id) | set(g.opp_id)) for m, g in A.groupby("match_id")}
    for (m, per, dt), idx in b.groupby(["match_id", "period", "team_id"]).indices.items():
        tm = teams.get(m)
        if tm is None or len(tm) != 2 or dt not in tm: continue
        at = tm[0] if tm[1] == dt else tm[1]; g = seg.get((m, per, at))                      # at = attacking team (the opponent)
        if g is None: continue
        ts, te = g.t_start.to_numpy(), g.t_end.to_numpy(); ot = own.get((m, per, dt), np.zeros(0))   # segments of the attacking team, and segment starts of the other (defending) team = opp_ts of S6
        ii, ok, _ = assign_final(ts, te, b.t.to_numpy()[idx], b.shot.to_numpy()[idx], ot); out[idx[ok]] = g.index.to_numpy()[ii[ok]]
    return out


def seg_shares(b, at_seg):
    """Attached blocks → share per segment × player (proportional to block size within the segment). at_seg = output of assign_blocks. Returned table: seg, player_id, share."""
    x = b[at_seg >= 0].assign(seg=at_seg[at_seg >= 0]).groupby(["seg", "player_id"], sort=True).val_direct.sum().rename("w").reset_index(); tot = x.groupby("seg").w.transform("sum"); x["share"] = x.w / tot; return x[["seg", "player_id", "share"]]


def train_matches(seasons, A):
    """Training matches used for the means: matches with segments in the training seasons, minus exclude_v3."""
    return set(int(m) for m in A[A.season.isin(seasons)].match_id.unique()) - EXCL


def phase_means(A, matches):
    x = A[A.match_id.isin(matches)].groupby("phase_code").pts.agg(["mean", "size"]); return np.array([float(x.loc[k, "mean"]) for k in range(5)]), [int(x.loc[k, "size"]) for k in range(5)]


def targets(A, shares, means):
    """Segments A of one season (row number = segment number) and the share table → (player table, totals and dropped points per match, defending team and phase). Player table: match_id, team_id, player_id, d_* (non-zero players only)."""
    prev = np.maximum(means[A.phase_code.to_numpy()] - A.pts.to_numpy(float), 0.0); P = pd.Series(prev, index=A.index); x = shares.assign(d=shares.share.to_numpy() * P.loc[shares.seg].to_numpy(), match_id=A.match_id.loc[shares.seg].to_numpy(), team_id=A.opp_id.loc[shares.seg].to_numpy(), ph=A.phase_code.loc[shares.seg].to_numpy())
    W = x.pivot_table(index=["match_id", "team_id", "player_id"], columns="ph", values="d", aggfunc="sum").reindex(columns=range(5)).fillna(0.0); W.columns = DCOL
    has = pd.Series(False, index=A.index); has.loc[shares.seg.unique()] = True; s = pd.DataFrame(dict(match_id=A.match_id, team_id=A.opp_id, ph=A.phase_code, total=prev, dropped=np.where(has, 0.0, prev), n_seg=1, n_seg_drop=(~has).astype(int)))
    return W.reset_index(), s.groupby(["match_id", "team_id", "ph"]).sum().reset_index()


def season_frame(season, W, have):
    """final_vaep/<season>.parquet + d_* (+ has_def). Matches without DEFCON get NaN."""
    F = pd.read_parquet(PP / "final_vaep" / f"{season}.parquet"); out = F.merge(W, on=["match_id", "team_id", "player_id"], how="left", validate="one_to_one"); hd = out.match_id.isin(have); out["has_def"] = hd.to_numpy(); out.loc[hd, DCOL] = out.loc[hd, DCOL].fillna(0.0); assert not out.loc[hd, DCOL].isna().any().any() and out.loc[~hd, DCOL].isna().all().all(); n_lost = len(W) - int((out.merge(W[["match_id", "team_id", "player_id"]], on=["match_id", "team_id", "player_id"], how="inner").shape[0])); assert n_lost == 0, f"final_vaep에 행이 없는 막음 선수-경기 {n_lost}"; return out[[*F.columns, *DCOL, "has_def"]]


def build(out_dir=OUTD, A=None, blocks=None, write=True):
    """Builds everything. If A and blocks are given, uses those data (for the leakage test). → {("A"|"B", season): DataFrame}, summary dict."""
    A = load_segments() if A is None else A; gk = gk_set(); out, info = {}, {"means": {}, "n_gk_rows": {}, "split": {}}; cache = {}
    def season_parts(s):
        if s not in cache:
            b, have, n_gk = blocks[s] if blocks is not None else load_blocks(s, gk); As = A[A.season == s]; at = assign_blocks(b, As); cache[s] = (As, seg_shares(b, at), have, dict(n_block=len(b), n_attached=int((at >= 0).sum()), n_gk=n_gk, n_seg=int(len(As)), n_seg_with=int(len(np.unique(at[at >= 0])))))
        return cache[s]
    for sp, (tr, te) in SPLIT.items():
        means, n = phase_means(A, train_matches(tr, A)); info["means"][sp] = dict(train_seasons=tr, means=means.tolist(), n_segments=n, n_matches=len(train_matches(tr, A)))
        for s in tr + [te]:
            As, sh, have, st = season_parts(s); W, dr = targets(As, sh, means); F = season_frame(s, W, have); out[(sp, s)] = F; info["split"][f"{sp}/{s}"] = dict(**st, prevented=float(dr.total.sum()), dropped=float(dr.dropped.sum()), by_phase=[dict(phase=PHD[k], prevented=float(dr[dr.ph == k].total.sum()), dropped=float(dr[dr.ph == k].dropped.sum()), n_seg=int(dr[dr.ph == k].n_seg.sum()), n_seg_drop=int(dr[dr.ph == k].n_seg_drop.sum())) for k in range(5)], sum_players=float(F[DCOL].sum().sum()), no_defcon_matches=sorted(int(m) for m in set(F.match_id) - have))
            if write: d = Path(out_dir) / sp; d.mkdir(parents=True, exist_ok=True); fp = d / f"{s}.parquet"; assert not fp.exists(), f"이미 있다: {fp}"; F.to_parquet(fp, index=False); dr.to_parquet(d / f"{s}_drops.parquet", index=False)
    if write: (Path(out_dir) / "means.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    return out, info


if __name__ == "__main__":
    assert len(sys.argv) > 1 and sys.argv[1] == "build", __doc__
    res, info = build(); print(json.dumps(info["means"], ensure_ascii=False, indent=1)); print(json.dumps({k: {q: v for q, v in d.items() if q != "by_phase"} for k, d in info["split"].items()}, ensure_ascii=False, indent=1))
