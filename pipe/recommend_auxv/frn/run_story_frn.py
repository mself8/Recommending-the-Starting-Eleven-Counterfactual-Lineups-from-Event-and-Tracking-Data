"""Run an example script (story_*, fig_data_aux, run_absence, ...) with the corrected recommender (recsys_frn, foreign-player limit as in the
league rules): the copy is put in place of recsys, then the script runs unchanged.
Usage: AUXTAG=auxdfrn AUXSRC=points_v3_auxd AUXABL=points_v3_auxd_abl python run_story_frn.py ../story_fig3.py"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import recsys_frn                                                              # noqa: E402
sys.modules["recsys"] = recsys_frn
script = Path(sys.argv[1]).resolve(); sys.argv = [str(script)] + sys.argv[2:]
runpy.run_path(str(script), run_name="__main__")
