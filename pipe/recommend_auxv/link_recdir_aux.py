"""Link the baseline families (unchanged) from the existing rec_grid_best_nat2 into rec_grid_aux, the recommendation dump folder read by evalc.
Only prop and prop_notrk (dumps and shuffle nulls) are made anew."""
import repo_paths as RP
from pathlib import Path
from os import symlink, path
import aux_tag
O = Path(f"{RP.DATA}/pipe/recommend/rec_grid_best_nat2"); N = aux_tag.RECGRID; N.mkdir(exist_ok=True)
for fam in ("vaepsum", "mins", "teambuilder", "rapm", "linear_notrk", "linear", "higformer"):
    for s in (2025, 2026):
        t = N / f"{fam}_{s}.pkl"
        if not (t.exists() or t.is_symlink()): symlink(path.realpath(O / f"{fam}_{s}.pkl"), t)
print(sorted(p.name for p in N.iterdir()))
