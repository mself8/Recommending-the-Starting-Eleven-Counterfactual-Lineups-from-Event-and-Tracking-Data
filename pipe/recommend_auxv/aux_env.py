"""Environment for runs in which the main model is the player auxiliary model (points_v3_aux A_aux and B_aux, 5 seeds, with the set block).
The base code and the earlier results are not touched; only the model path (rcommon.PV3), the data folder (rcommon.OUT) and the run name of 'prop' ({t}_aux) change. Import it before any other module.
The seed*.pt files read by the scorer are copies without the auxiliary-head keys (make_links.py).
"""
import repo_paths as RP
import sys
from pathlib import Path

PIPE_REC = Path(f"{RP.REPO}/pipe/recommend")
for p in (str(PIPE_REC / "figcand"), str(PIPE_REC)):
    if p not in sys.path: sys.path.insert(0, p)
import rcommon                                                                # noqa: E402
import aux_tag                                                                # noqa: E402

AUXROOT = aux_tag.ROOT_
NEWOUT = aux_tag.NEWR
OLDOUT = rcommon.PIPE / "recommend"
rcommon.PV3 = AUXROOT
rcommon.OUT = NEWOUT
rcommon.MODELS["prop"] = "{t}_aux"
rcommon.MODELS["prop_notrk"] = "{t}_auxnotrk"                              # version without the 21 tracking rows (points_v3_aux_abl)
import scorer                                                                  # noqa: E402
assert scorer.PV3 == AUXROOT and scorer.OUT == NEWOUT, (scorer.PV3, scorer.OUT)


def check():
    print("PV3 =", scorer.PV3, "| OUT =", scorer.OUT, "| prop =", rcommon.MODELS["prop"], "|", (AUXROOT / "A_aux" / "result.json").resolve())
