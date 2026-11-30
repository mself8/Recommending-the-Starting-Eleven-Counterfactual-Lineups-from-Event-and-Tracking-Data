"""Paths shared by the value scripts. Import this before load_v5 / phase_rules (copied modules of the earlier pipeline in orig/).

Same settings as the 2026 detector run (model/run26_det.py): raw = <RAW_ROOT>/new_raw,
pitch sizes from the v1-format tree (2021-25 links + 2026 files).
"""
import repo_paths as RP
import os
import sys

A26 = f"{RP.UPSTREAM}/t2425_2026"
os.environ.setdefault("TRK_RAW", f"{RP.RAW}/new_raw")
os.environ.setdefault("PH_LEGACY", f"{A26}/raw-data-2026")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(k, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "orig")):
    if p not in sys.path:
        sys.path.insert(0, p)

# detector outputs (read only). Originally: 2024-25 matches = 2024-label model (v5 of the earlier pipeline), 2026 = 2024-25-label model.
# The 168 aligned 2024 matches need 5-fold cross outputs (the v5 of the earlier pipeline is in-sample there).
# Defaults below; override per season with --events DIR in po_values.py / run_obso.py or env VALUES_EV_<season>.
# A detector folder must hold <game_id>.parquet files with the events_v5 columns (kind po / obr, frame numbers of load_v5).
# 2024-25 = detect5 (single standard: aligned 168 = fold models f1-f5, others = cls5f y24 full model).
#        Before that: <TRK_OUT>/tracking/sc_rep/events_v5 (full model of the earlier pipeline, in-sample on the aligned 168).
EV = {2024: f"{RP.DATA}/pipe/detect5/events_v5",
      2025: f"{RP.DATA}/pipe/detect5/events_v5",
      2026: f"{RP.DATA}/det26_m2425/sc_rep/events_v5"}   # earlier: det26 (2024-label model of the earlier pipeline)
ALIGN = {2024: f"{RP.TRK_OUT}/tracking/align_games.parquet",
         2025: f"{RP.TRK_OUT}/tracking/align_games.parquet",
         2026: f"{A26}/phase/align_games.parquet"}
# SPADL tables (old-format IDs) for the api_pid -> player_id bridge, as in pipeline_v5 of the earlier pipeline
PLAYERS_CSV = f"{A26}/vaep_all/players.csv"   # 2021-26, unique per (game_id, team_id, jersey_number)
OUT = f"{RP.DATA}/pipe/values"


def ev_dir(season: int, override: str | None = None) -> str:
    """Detector events folder for a season: explicit override > env VALUES_EV_<season> > default EV."""
    d = override or os.environ.get(f"VALUES_EV_{int(season)}") or EV[int(season)]
    assert os.path.isdir(d), f"events folder not found: {d}"
    return os.path.abspath(d)


def games(season: int, ev: str | None = None):
    """(league, season, game_id) of matches that have detector output for this season in folder ev (default ev_dir)."""
    import pandas as pd
    ev = ev or ev_dir(season)
    ag = pd.read_parquet(ALIGN[season])
    ag = ag[(ag.status == "ok")]
    if "season" in ag.columns:
        ag = ag[ag.season.astype(float) == season]
    have = {int(f.split(".")[0]) for f in os.listdir(ev) if f.endswith(".parquet") and f.split(".")[0].isdigit()}
    return [(r.league, season, int(r.game_id)) for r in ag.itertuples() if int(r.game_id) in have]
