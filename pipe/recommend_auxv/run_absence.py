"""Rerun the absence analysis (two definitions: the 60% rule, absence.py; at least 4 of the previous 5 matches, absence_recent.py) for both
seasons with the player auxiliary model and the new recommendation dumps.
Output: figures/data_aux/absence_cases_morning.csv, absence_cands_morning.csv (60% rule), absence_cases_recent.csv, absence_cands_recent.csv
(4-of-5 rule). The existing files are not touched (fc.FIGD = data_aux).
"""
import auxfc                                                                   # noqa: F401
import sys
import time
import absence, absence_recent

T0 = time.time(); absence.main(); print(f"60% 기준 끝 {(time.time() - T0) / 60:.1f}분", flush=True); absence_recent.main(); print(f"4/5 기준 끝 {(time.time() - T0) / 60:.1f}분", flush=True)
