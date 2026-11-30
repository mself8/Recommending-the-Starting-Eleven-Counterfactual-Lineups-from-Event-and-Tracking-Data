"""Central paths of the code release.

Every absolute path that the pipeline reads or writes is built from one of the names below.
Each name can be moved with the environment variable given next to it; the defaults put
everything under the repository root. The shell drivers read the same variables
(REPO_ROOT, DATA_ROOT and PYTHON must be set for them).

    REPO           REPO_ROOT      repository root (default: the folder of this file)
    DATA           DATA_ROOT      intermediate and final outputs of the pipeline (default: <repo>/model_data)
    RAW            RAW_ROOT       raw provider data: event, tracking and line-up files per league, season and match
    UPSTREAM       UPSTREAM_ROOT  event tables of the earlier event pipeline (SPADL actions, VAEP, xT, match,
                                  player and team tables per season), read by the steps of this release
    UPSTREAM_VAEP  UPSTREAM_VAEP  output folder of the VAEP step of that pipeline
    LEGACY_ROOT    LEGACY_ROOT    raw data and match tables of 2021-2025 in the older layout
    TRK_OUT        TRK_OUT        outputs of the tracking modules under tracking/ (default: <repo>/outputs)
    PRESS_ROOT     PRESS_ROOT     lists of strong-pressure situations written by the pressure detector
    OBSO_ROOT      OBSO_ROOT      static tables of the public OBSO implementation (data/static/Transition_gauss.csv)
    TMP            TMPDIR         temporary files
    SCRATCH        SCRATCH_DIR    scratch folder for staged files and checks (default: <TMP>/scratch)
"""
import os
import tempfile

REPO = os.environ.get("REPO_ROOT", os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DATA_ROOT", os.path.join(REPO, "model_data"))
RAW = os.environ.get("RAW_ROOT", os.path.join(REPO, "raw"))
UPSTREAM = os.environ.get("UPSTREAM_ROOT", os.path.join(REPO, "upstream", "outputs"))
UPSTREAM_VAEP = os.environ.get("UPSTREAM_VAEP", os.path.join(REPO, "upstream", "vaep"))
LEGACY_ROOT = os.environ.get("LEGACY_ROOT", os.path.join(REPO, "legacy"))
TRK_OUT = os.environ.get("TRK_OUT", os.path.join(REPO, "outputs"))
PRESS_ROOT = os.environ.get("PRESS_ROOT", os.path.join(REPO, "press_situations"))
OBSO_ROOT = os.environ.get("OBSO_ROOT", os.path.join(REPO, "obso"))
TMP = os.environ.get("TMPDIR", tempfile.gettempdir())
SCRATCH = os.environ.get("SCRATCH_DIR", os.path.join(TMP, "scratch"))
os.makedirs(SCRATCH, exist_ok=True)                                          # a few checks write straight into it
