#!/usr/bin/env python
"""Measure the 5 K League 2 matches of data_issues in which 'the player coordinates are shifted in one direction relative to the ball
coordinates' (ingest26). It only measures; nothing is corrected.

At each kick (v2 events pass, cross and shot, with the player of that event), in the nearest tracking frame (within ±0.1 s), collect
  d = ball position − position of that player (m, fixed pitch coordinates: x = length 0..L, y = width 0..W, pitch size from info.json of the v1 tree)
and report the median distance |d| and the mean vector (dx, dy), split by half × home/away. If the shift has a fixed direction on the pitch,
both halves and both sides show the same sign.
Control group: a few ordinary K League 2 matches of the same season.
Output: OUT/shift_check_k2.json, summary on screen
"""
import repo_paths as RP
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

OUT = Path(f"{RP.DATA}/pipe/ingest26")
RAW = Path(f"{RP.RAW}/new_raw/K-LEAGUE2/2026/match")
TREES = [Path(f"{RP.UPSTREAM}/t2425_2026/raw-data-2026/KLEAGUE2/2026/match"), OUT / "raw-data-2026" / "KLEAGUE2" / "2026" / "match"]
SHIFT = [219454, 219267, 219376, 219268, 219380]
REF = [219263, 219300, 219330, 219360, 219395, 219420, 219470, 219500]
KICK = {"pass", "cross", "shot"}


def dims(gid):
    for t in TREES:
        f = t / str(gid) / "info.json"
        if f.exists():
            v = json.load(open(f))["result"]["venue"]; return float(v["ground_width"]), float(v["ground_height"])
    return 105.0, 68.0


def measure(gid):
    d = RAW / str(gid); L, W = dims(gid)
    t = pq.read_table(d / "tracking.parquet", columns=["period_order", "match_time", "frame_index", "player_id", "x", "y"]).to_pandas()
    t["x"] = t.x / 1e4 * L; t["y"] = t.y / 1e4 * W
    lu = json.load(open(d / "lineup.json"))["data"][0]; home = int(lu["home_team_id"])
    ev = json.load(open(d / "event_data.json"))["data"]
    K = [(int(e["period_order"]), int(e["event_time"]), int(e["player_id"]), int(e["team_id"])) for e in ev
         if e.get("player_id") and {x["event_type"] for x in e.get("events") or []} & KICK]
    rows = []
    fr = t.drop_duplicates(["period_order", "frame_index"])[["period_order", "frame_index", "match_time"]]
    ball = t[t.player_id == 0].set_index(["period_order", "frame_index"])[["x", "y"]]
    pl = t[t.player_id != 0].set_index(["period_order", "frame_index", "player_id"])[["x", "y"]]
    for po, g in fr.groupby("period_order"):
        g = g.sort_values("match_time"); mt = g.match_time.to_numpy(); fi = g.frame_index.to_numpy()
        for p_, et, pid, tid in (k for k in K if k[0] == po):
            i = np.clip(np.searchsorted(mt, et), 1, len(mt) - 1); i = i - 1 if abs(mt[i - 1] - et) <= abs(mt[i] - et) else i
            if abs(mt[i] - et) > 100: continue
            key = (po, int(fi[i]))
            if key not in ball.index or (po, int(fi[i]), pid) not in pl.index: continue
            b = ball.loc[key]; p = pl.loc[(po, int(fi[i]), pid)]
            b = b.iloc[0] if isinstance(b, pd.DataFrame) else b
            rows.append(dict(period=po + 1, side="home" if tid == home else "away", dx=float(b.x - p.x), dy=float(b.y - p.y)))
    R = pd.DataFrame(rows); R["dist"] = np.hypot(R.dx, R.dy)
    out = dict(game_id=gid, L=L, W=W, n=len(R), dist_median=round(float(R.dist.median()), 2), dx_mean=round(float(R.dx.mean()), 2), dy_mean=round(float(R.dy.mean()), 2),
               shift_len=round(float(np.hypot(R.dx.mean(), R.dy.mean())), 2))
    out["by_period_side"] = {f"{int(k[0])}{k[1][0]}": dict(n=int(len(v)), dist=round(float(v.dist.median()), 2), dx=round(float(v.dx.mean()), 2), dy=round(float(v.dy.mean()), 2))
                             for k, v in R.groupby(["period", "side"])}
    return out


def main():
    res = {"shift": [measure(g) for g in SHIFT], "reference": [measure(g) for g in REF if (RAW / str(g)).exists()]}
    ref = pd.DataFrame(res["reference"])
    res["reference_summary"] = dict(dist_median=round(float(ref.dist_median.median()), 2), shift_len_median=round(float(ref.shift_len.median()), 2))
    json.dump(res, open(OUT / "shift_check_k2.json", "w"), ensure_ascii=False, indent=1)
    for r in res["shift"] + res["reference"]:
        tag = "밀림" if r["game_id"] in SHIFT else "대조"
        print(f"{tag} {r['game_id']}: 차는 순간 거리 중앙값 {r['dist_median']} m · 평균 벡터(공−선수) ({r['dx_mean']}, {r['dy_mean']}) 길이 {r['shift_len']} m · "
              + " ".join(f"{k}:({v['dx']},{v['dy']})" for k, v in r["by_period_side"].items()))
    print("대조군 요약", res["reference_summary"])


if __name__ == "__main__":
    main()
