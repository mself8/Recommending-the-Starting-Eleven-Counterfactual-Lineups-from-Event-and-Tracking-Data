"""Model without tracking data ('notrkall'): train_points_def_abl.py with one more change to its input, nothing else.

The 51 event and goalkeeper rows (row families E and G) lose their phase split. For every row and zone the ten phase slots are
merged into the first slot and the other nine are set to 0, so the model keeps its structure:
  count face: the log(1 + count) of each phase is turned back into a count, the counts are added and log1p is taken again;
  value face: the values are added.
Run with --zero-family T (the 21 tracking rows set to 0, as in the 'w/o tracking' ablation) and --team-cols notr (no team
records, as in the 'w/o team records' ablation). Targets (phase points), the player auxiliary targets of stage 1, the
match-condition terms (home, Elo difference), grid, seeds and splits are those of the other versions of Table 4 (driver
auxd_abl3.sh). The three scalars (minutes, started, tracking available) stay, as in the 'w/o tracking' ablation.
CPU threads: train_points_def_abl.py sets 4; the environment variable NOTRKALL_THREADS (unset by default) replaces that number,
for runs on the CPU only (nothing else changes).
python train_points_def_notrkall.py <arguments of train_points_def_abl.py>   (output: --out, plus variant.json)"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import inputs
import train_points_def_abl as T

MERGE = ("E", "G")                                                     # row families whose phase slots are merged
SUMMARY = {}
_load = inputs.load_input


def merge_phases(PI, chunk=4096):
    """Merge the phase slots of the rows of the MERGE families into slot 0, in place; returns totals before and after."""
    assert PI.name == "tensor" and PI.tidx.ndim == 4, "only for the tensor input (faces, rows, zones, phases)"
    rows = np.concatenate([np.arange(a, b) for (a, b), nm in zip(PI.fam, PI.fam_names) if str(nm)[:1] in MERGE])
    cc, cv = PI.tidx[0][rows], PI.tidx[1][rows]                         # column indices [rows, zones, phases] of the two faces
    n_r, n_z, n_p = cc.shape
    tot = dict(count_before=0.0, count_after=0.0, value_before=0.0, value_after=0.0)
    for i0 in range(0, len(PI.X), chunk):
        i1 = min(i0 + chunk, len(PI.X)); n = i1 - i0
        c = np.expm1(PI.X[i0:i1][:, cc.ravel()].astype(np.float64)).reshape(n, n_r, n_z, n_p)
        v = PI.X[i0:i1][:, cv.ravel()].astype(np.float64).reshape(n, n_r, n_z, n_p)
        tot["count_before"] += c.sum(); tot["value_before"] += v.sum()
        PI.X[i0:i1, cc[..., 1:].ravel()] = 0.0; PI.X[i0:i1, cv[..., 1:].ravel()] = 0.0
        PI.X[i0:i1, cc[..., 0].ravel()] = np.log1p(c.sum(-1)).reshape(n, -1).astype(np.float32)
        PI.X[i0:i1, cv[..., 0].ravel()] = v.sum(-1).reshape(n, -1).astype(np.float32)
        tot["count_after"] += np.expm1(PI.X[i0:i1][:, cc.ravel()].astype(np.float64)).sum(); tot["value_after"] += PI.X[i0:i1][:, cv.ravel()].astype(np.float64).sum()
    return dict(families=[str(nm) for nm in PI.fam_names if str(nm)[:1] in MERGE], rows=int(n_r), zones=int(n_z), phases=int(n_p),
                slot_kept=0, **{k: float(x) for k, x in tot.items()})


def load_input(kind, root, tensor_dir=None):
    PI = _load(kind, root, tensor_dir)
    SUMMARY.update(merge_phases(PI)); print(f"phase slots of the event and goalkeeper rows merged: {SUMMARY}", flush=True)
    return PI


if __name__ == "__main__":
    inputs.load_input = load_input                                       # train_points_def_abl.main() reads its input through this
    if os.environ.get("NOTRKALL_THREADS"):                               # the number of CPU threads that main() sets
        _set = torch.set_num_threads; torch.set_num_threads = lambda n: _set(int(os.environ["NOTRKALL_THREADS"]))
    out = Path(sys.argv[sys.argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
    try:
        T.main()
    finally:
        json.dump(dict(variant="notrkall", merge_phases=SUMMARY, args=sys.argv[1:], device="cuda" if torch.cuda.is_available() else "cpu",
                       threads=torch.get_num_threads()), open(out / "variant.json", "w"), indent=1)
