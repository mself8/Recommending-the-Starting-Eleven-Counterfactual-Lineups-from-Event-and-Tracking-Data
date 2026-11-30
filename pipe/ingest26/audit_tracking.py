#!/usr/bin/env python
"""Tracking check for K League 1 and 2, 2026 (ingest26): every 2026 match in the store (existing + new).

1) The completeness rule of t2026_trk_audit of the earlier pipeline (its copy orig/experiments/t2026_trk_audit.audit is called as is):
   valid 1-minute chunks in both halves ≥ 40 · tracked players per team ≥ 11 · median players per frame ≥ 18 -> status ok / chunks / players
2) Indicators of the same kind as in the data notes of the raw data (data_issues_2026.md): missing time (min), longest gap (min),
   share of frames with 22 players.
   missing = sum over the gaps between consecutive frames of a half that exceed 1 s (gap − 1 frame). Time outside the start and end of a half
   is not counted.
3) Check for a truncated second half: last match_time per half (min). An older local copy was cut at 60.0 minutes of match time.
Output: OUT/tracking_audit_2026_k1.csv · tracking_audit_2026_k2.csv · OUT/excluded_tracking_2026_new.json (new matches of both leagues that
fail rule 1)
Run: python audit_tracking.py [--workers 4]
"""
import repo_paths as RP
import argparse, json, os, sys
sys.dont_write_bytecode = True
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "orig" / "experiments"))
import t2026_trk_audit as TA  # noqa: E402

OUT = Path(os.environ.get("INGEST26_OUT", f"{RP.DATA}/pipe/ingest26"))
NEWRAW = Path(f"{RP.RAW}/new_raw")


def extra(lg, gid):
    t = pq.read_table(NEWRAW / lg / "2026" / "match" / str(gid) / "tracking.parquet", columns=["period_order", "match_time", "frame_index", "player_id"]).to_pandas()
    r = {}
    fr = t.drop_duplicates(["period_order", "frame_index"])[["period_order", "match_time"]]
    miss = 0.0; longest = 0.0
    for po, q in fr.groupby("period_order"):
        mt = np.sort(q.match_time.to_numpy()) / 1000.0
        d = np.diff(mt); step = np.median(d) if len(d) else 0.0
        gap = d[d > 1.0]
        miss += float((gap - step).sum()); longest = max(longest, float(gap.max()) if len(gap) else 0.0)
        start = 0.0 if po == 0 else 2700.0
        r[f"first_min_p{po}"] = round((mt[0] - start) / 60, 2); r[f"last_min_p{po}"] = round((mt[-1] - start) / 60, 2)
        r[f"last_clock_min_p{po}"] = round(mt[-1] / 60, 2)
    P = t[t.player_id != 0]
    n = P.groupby(["period_order", "frame_index"]).size()
    r.update(missing_min=round(miss / 60, 2), longest_gap_min=round(longest / 60, 2), frames=int(len(fr)),
             share_22=round(float((n == 22).sum() / max(len(fr), 1)), 4), ball_frames_share=round(float(t[t.player_id == 0].drop_duplicates(["period_order", "frame_index"]).shape[0] / max(len(fr), 1)), 4))
    return r


def one(task):
    lg, gid = task
    r = TA.audit((lg, int(gid)))
    if r.get("status") != "no_file": r.update(extra(lg, gid))
    return r


def main(workers):
    TA.NEW = NEWRAW
    newids = {int(x) for x in open(OUT / "new_ids.txt").read().split()}
    tasks = [(lg, int(x)) for lg in ("K-LEAGUE1", "K-LEAGUE2") for x in sorted(os.listdir(NEWRAW / lg / "2026" / "match")) if x.isdigit()]
    with Pool(workers) as pool: R = pd.DataFrame(pool.map(one, tasks))
    R["is_new"] = R.game_id.isin(newids)
    for lg, tag in (("K-LEAGUE1", "k1"), ("K-LEAGUE2", "k2")): R[R.league == lg].to_csv(OUT / f"tracking_audit_2026_{tag}.csv", index=False)
    bad = R[(R.status != "ok") & R.is_new]
    json.dump(dict(description="신규 2026 K리그1 경기 중 트래킹 불완전(t2026_trk_audit 과 같은 기준)", criterion="두 하프 유효 1분 청크 ≥ 40 · 팀별 트래킹 선수 ≥ 11 · 프레임당 선수 중앙값 ≥ 18",
                   match_ids=[int(x) for x in bad.game_id], matches=bad.to_dict("records")), open(OUT / "excluded_tracking_2026_new.json", "w"), ensure_ascii=False, indent=1, default=float)
    cols = ["league", "game_id", "is_new", "status", "chunks_p0", "chunks_p1", "players_home", "players_away", "med_players_per_frame", "missing_min", "longest_gap_min", "share_22", "last_min_p1"]
    print(f"점검 {len(R)}경기 (신규 {int(R.is_new.sum())}) · status {R.status.value_counts().to_dict()} · 신규 불완전 {list(bad.game_id)}")
    print("결측 5분 초과:\n" + R[R.missing_min > 5][cols].to_string(index=False))
    print("22명 프레임 비율 < 10%:\n" + R[R.share_22 < 0.10][cols].to_string(index=False))
    print("후반 마지막 시각(분) 분포:", R.last_min_p1.describe().round(2).to_dict())
    print("후반이 경기 시각 60분 근처에서 끝난 경기:", R[(R.last_clock_min_p1 > 59) & (R.last_clock_min_p1 < 61)].game_id.tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    main(a.workers)
