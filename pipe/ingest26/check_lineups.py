#!/usr/bin/env python
"""Check the lineup.json of the new matches: the same key structure as the existing 2026 matches, 11 starters per team, and every event and
tracking player in the squad list.
Run: python check_lineups.py   (output: OUT/lineup_check_new.csv, summary on screen)
"""
import repo_paths as RP
import json, os, sys
sys.dont_write_bytecode = True
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq

OUT = Path(os.environ.get("INGEST26_OUT", f"{RP.DATA}/pipe/ingest26"))
NEWRAW = Path(f"{RP.RAW}/new_raw")


def mdir(gid):
    for lg in ("K-LEAGUE1", "K-LEAGUE2"):
        d = NEWRAW / lg / "2026" / "match" / str(gid)
        if d.exists(): return d
    raise FileNotFoundError(gid)


def keys(gid):
    d = json.load(open(mdir(gid) / "lineup.json"))["data"][0]
    return set(d), set().union(*[set(p) for p in d["lineup"]])


def main():
    new = [int(x) for x in open(OUT / "new_ids.txt").read().split()]
    old = sorted(int(x) for x in os.listdir(NEWRAW / "K-LEAGUE1" / "2026" / "match") if x.isdigit() and int(x) not in set(new))
    ko, kp = keys(old[0])
    rows = []
    for g in new:
        d = json.load(open(mdir(g) / "lineup.json"))["data"][0]; lu = d["lineup"]
        k1, k2 = set(d), set().union(*[set(p) for p in lu])
        ids = {int(p["player_id"]) for p in lu}
        st = pd.Series([int(p["team_id"]) for p in lu if p.get("is_starting")]).value_counts()
        ev = json.load(open(mdir(g) / "event_data.json"))["data"]
        evp = {int(e["player_id"]) for e in ev if e.get("player_id") is not None}
        tp = set(pq.read_table(mdir(g) / "tracking.parquet", columns=["player_id"]).column(0).unique().to_pylist()) - {0}
        rows.append(dict(game_id=g, league=mdir(g).parent.parent.parent.name, same_top_keys=k1 == ko, same_player_keys=k2 == kp, n_lineup=len(lu),
                         starters_home=int(st.get(int(d["home_team_id"]), 0)), starters_away=int(st.get(int(d["away_team_id"]), 0)),
                         event_pids_not_in_lineup=len(evp - ids), tracking_pids_not_in_lineup=len(tp - ids),
                         shirt_missing=sum(1 for p in lu if not str(p.get("shirt_number") or "").isdigit())))
    R = pd.DataFrame(rows); R.to_csv(OUT / "lineup_check_new.csv", index=False)
    print(f"신규 {len(R)}경기 {R.league.value_counts().to_dict()} · 키 구조 같음 {int((R.same_top_keys & R.same_player_keys).sum())} · 선발 11/11 {int(((R.starters_home == 11) & (R.starters_away == 11)).sum())} · "
          f"이벤트 선수 명단 밖 {int(R.event_pids_not_in_lineup.sum())} · 트래킹 선수 명단 밖 {int(R.tracking_pids_not_in_lineup.sum())} · 등번호 없음 {int(R.shirt_missing.sum())} · "
          f"명단 인원 {R.n_lineup.min()}–{R.n_lineup.max()}")


if __name__ == "__main__":
    main()
