"""Version name and paths in one place (default auxv = the VAEP version). Other versions are selected with AUXTAG.
  AUXTAG          version name. Model points_v3_{TAG}, ablation points_v3_{TAG}_abl, links points_v3_{TAG}root, data recommend_{TAG}, figure data data_{TAG}
  AUXSRC, AUXABL  model folder names, when they are given separately (for checks)
The code and results of recommend_aux (the count version) are not touched.
"""
import repo_paths as RP
import os
from pathlib import Path

TAG = os.environ.get("AUXTAG", "auxv")
assert TAG != "aux", "횟수판(recommend_aux)은 이 폴더에서 돌리지 않는다"
PIPE = Path(f"{RP.DATA}/pipe")
MOD, OLDM, OLDR = PIPE / "model", PIPE / "model" / "points_v3", PIPE / "recommend"
SRC, ABL = MOD / os.environ.get("AUXSRC", f"points_v3_{TAG}"), MOD / os.environ.get("AUXABL", f"points_v3_{TAG}_abl")
ROOT_, NEWR = MOD / f"points_v3_{TAG}root", PIPE / f"recommend_{TAG}"
FIGD = Path(f"{RP.REPO}/figures/data_{TAG}")
RECGRID, RECPART = NEWR / f"rec_grid_{TAG}", NEWR / "rec_part"
EVALC = NEWR / "evalc"
SDJ = NEWR / "units" / f"sD_{TAG}.json"
T3 = os.environ.get("AUXT3", f"table3_{TAG}")          # to evaluate the main model alone first: AUXT3=table3_auxv_main (kept apart from the full evaluation file)
POST = "post_eval.json" if T3 == f"table3_{TAG}" else f"post_eval_{T3.replace(f'table3_{TAG}_', '')}.json"
COUNT_FIGD, COUNT_EVALC = Path(f"{RP.REPO}/figures/data_aux"), PIPE / "recommend_aux" / "evalc"     # the 'count version' column of the three-column comparison
