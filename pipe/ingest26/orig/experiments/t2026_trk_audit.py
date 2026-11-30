"""2026 tracking completeness check: applies the criteria of new_raw/excluded_tracking_matches.json (2024-25) to 2026.

Criterion (same as the existing list): both halves have >= 40 valid one-minute chunks (normal: 45-53). Valid chunk = that minute (counted from the period start) has a frame with player coordinates.
Added (found in 2026): incomplete if a team has fewer than 11 distinct players in the tracking or the median number of players per frame is < 18 (e.g. 219071 = 9 players).
Output: OUT/phase/excluded_tracking_2026.json (match_ids · matches) · OUT/phase/tracking_audit_2026.csv
Run: python -m experiments.t2026_trk_audit
"""
import repo_paths as RP
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

NEW = Path(f"{RP.RAW}/new_raw")
OUT = Path(os.environ.get("T26_OUT", f"{RP.UPSTREAM}/t2425_2026")) / "phase"


def audit(task):
    lg, gid = task
    d = NEW / lg / "2026" / "match" / str(gid)
    f = d / "tracking.parquet"
    r = dict(game_id=gid, league=lg, bytes=f.stat().st_size if f.exists() else 0)
    if not f.exists() or r["bytes"] == 0: r.update(status="no_file"); return r
    t = pq.read_table(f, columns=["period_order", "match_time", "frame_index", "player_id"]).to_pandas()
    lu = json.load(open(d / "lineup.json"))["data"][0]; team = {int(p["player_id"]): int(p["team_id"]) for p in lu["lineup"]}
    P = t[t.player_id != 0]
    r["rows"] = len(t); r["players"] = int(P.player_id.nunique())
    tp = P.drop_duplicates("player_id").player_id.map(team)
    for k, tid in (("home", int(lu["home_team_id"])), ("away", int(lu["away_team_id"]))): r[f"players_{k}"] = int((tp == tid).sum())
    r["unknown_pid"] = int(tp.isna().sum())
    for po in (0, 1):
        q = P[P.period_order == po]
        start = 0 if po == 0 else 2_700_000
        r[f"chunks_p{po}"] = int(((q.match_time - start) // 60000).nunique()) if len(q) else 0
        r[f"frames_p{po}"] = int(q.frame_index.nunique())
    pf = P.groupby(["period_order", "frame_index"]).size()
    r["med_players_per_frame"] = float(pf.median()) if len(pf) else 0.0
    ok_chunks = r["chunks_p0"] >= 40 and r["chunks_p1"] >= 40
    ok_players = r["players_home"] >= 11 and r["players_away"] >= 11 and r["med_players_per_frame"] >= 18
    r["status"] = "ok" if (ok_chunks and ok_players) else ("chunks" if not ok_chunks else "players")
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(OUT.parent / "games_2026_meta.csv")
    tasks = [(r.league, int(r.game_id)) for r in meta.itertuples()]
    with Pool(int(os.environ.get("NPROC", 16))) as pool: R = pd.DataFrame(pool.map(audit, tasks))
    R.to_csv(OUT / "tracking_audit_2026.csv", index=False)
    bad = R[R.status != "ok"]
    json.dump(dict(description="2026 트래킹 불완전 경기 (t2026_trk_audit) — excluded_tracking_matches.json 과 같은 청크 기준 + 선수 수 기준",
                   criterion="두 하프 유효 1분 청크 ≥ 40 · 팀별 트래킹 선수 ≥ 11 · 프레임당 선수 중앙값 ≥ 18",
                   match_ids=[int(x) for x in bad.game_id], matches=bad.to_dict("records")), open(OUT / "excluded_tracking_2026.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(f"2026 트래킹 점검 {len(R)}경기 · 정상 {int((R.status == 'ok').sum())} · 불완전 {len(bad)}: {bad[['game_id', 'status', 'chunks_p0', 'chunks_p1', 'players_home', 'players_away', 'med_players_per_frame']].to_dict('records')}")
    print(R[["chunks_p0", "chunks_p1", "players", "med_players_per_frame"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
