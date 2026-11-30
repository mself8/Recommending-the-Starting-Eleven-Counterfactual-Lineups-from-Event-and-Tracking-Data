# Copy of the tracking modules' trk_paths.py, unchanged. Set TRK_RAW etc. before import (see ../env.py).
"""Central paths for the tracking modules of the code release.

Every path the pipeline reads or writes is derived from the variables below.
Override any of them with an environment variable of the same name.

    TRK_ROOT        repository root (default: the folder of this file)
    TRK_RAW         raw event/tracking data, one folder per league/season/match
    TRK_RAW_LEGACY  raw data in the layout read by the SPADL converter (vaep/)
    TRK_SC_RAW      reference labels (tracking-derived events and phases) for set A/B
    TRK_OUT         all intermediate and final outputs (default: <root>/outputs)
    TRK_LOGS        logs and run environment files (default: <root>/logs)
"""
import os
from pathlib import Path

ROOT = os.environ.get("TRK_ROOT", str(Path(__file__).resolve().parent))
RAW = os.environ.get("TRK_RAW", os.path.join(ROOT, "data", "raw"))
RAW_LEGACY = os.environ.get("TRK_RAW_LEGACY", os.path.join(ROOT, "data", "raw_legacy"))
SC_RAW = os.environ.get("TRK_SC_RAW", os.path.join(ROOT, "data", "reference_labels"))
OUT = os.environ.get("TRK_OUT", os.path.join(ROOT, "outputs"))
OUT_EVENT = os.path.join(OUT, "event")          # event-side features (SPADL, VAEP, xG, xT, on-ball tables)
OUT_TRK = os.path.join(OUT, "tracking")         # tracking channels, phases, detectors
WORK = os.path.join(OUT, "work")                # analysis outputs (intervals, null runs, case studies)
LOGS = os.environ.get("TRK_LOGS", os.path.join(ROOT, "logs"))
