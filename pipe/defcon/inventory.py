"""Match list per season: league, date, tracking size, exclusion list, whether contact outputs exist. Output: splits/inventory_<season>.csv"""
import repo_paths as RP
import json, os, sys
from pathlib import Path
import pandas as pd
RAW = Path(f"{RP.RAW}/new_raw")
EXCL = set(json.load(open(RAW / "excluded_tracking_matches.json"))["match_ids"])
V5 = {2024: Path(f"{RP.UPSTREAM}/t2425_phase/sc_rep/events_v5"),
      2025: Path(f"{RP.UPSTREAM}/t2425_phase/sc_rep/events_v5"),
      2026: Path(f"{RP.DATA}/det26/sc_rep/events_v5")}
season = int(sys.argv[1])
rows = []
for lg in ("K-LEAGUE1", "K-LEAGUE2"):
    for m in sorted(os.listdir(RAW / lg / str(season) / "match")):
        d = RAW / lg / str(season) / "match" / m
        try:
            info = json.load(open(d / "info.json"))["data"][0]
        except Exception:
            continue
        tp = d / "tracking.parquet"
        rows.append(dict(league=lg, season=season, match_id=int(m), date=info["match_start_time"][:19],
                         trk_mb=round(tp.stat().st_size / 1e6, 1) if tp.exists() else 0.0,
                         excluded=int(m) in EXCL, has_v5=(V5[season] / f"{m}.parquet").exists(),
                         has_events=(d / "event_data.json").exists()))
df = pd.DataFrame(rows).sort_values(["date", "match_id"])
df["usable"] = (df.trk_mb > 1) & ~df.excluded & df.has_events
df.to_csv(f"{RP.DATA}/pipe/defcon/splits/inventory_{season}.csv", index=False)
print(df.groupby("league")[["usable", "has_v5"]].sum(), len(df))
