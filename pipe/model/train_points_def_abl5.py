"""Input ablations of the main model (R² of D). Only "events" is in the paper (Table 4, w/o event data); the others are optional.
Runs train_points_def.py (the main model) unchanged except for one part of the inputs or the player encoder, chosen by --abl5:
  decay  = the recency weights ω_k are equal over a player's history (no 45-day half-life); the attention over past matches is unchanged
  zones  = each input row's 12 zone values are replaced by their mean before the match encoder (location removed; count and value kept)
  phases = each input row's 10 phase values are replaced by their mean before the match encoder (phase split removed)
  values = the value face (VAEP, xT, exPressV2, DEFCON, … sums) is set to 0 after standardization, i.e. to its training mean; only the count face is read
  events = every input derived from event data is set to 0 before standardization: the event rows (family E) and the goalkeeper rows (family G);
           the tracking rows, the three scalars, the team records and the targets are unchanged
Everything else (grid, seeds, set block, targets, splits, excluded matches) is the same as the other versions of Table 4.
The zone and phase means and the zeroed value face are taken inside a copy of MatchEncoder2._forward_phase, so the input table is
not copied (a copy does not fit in GPU memory).
Usage: python train_points_def_abl5.py --abl5 {decay,zones,phases,values,events} <train_points_def.py arguments>
(drivers: auxd_abl5.sh, auxd_abl5b.sh for decay, zones and phases; auxd_abl5c.sh for values; auxd_abl5d.sh for events)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
i = sys.argv.index("--abl5"); ABL = sys.argv[i + 1]; del sys.argv[i:i + 2]
assert ABL in ("decay", "zones", "phases", "values", "events"), ABL
import types
import torch
import numpy as np
import train_points_def as T

if ABL == "events":                                         # zero the event (E) and goalkeeper (G) families, as --zero-family does for one family
    _load = T.inputs.load_input
    def _load_zero(*a, **k):
        PI = _load(*a, **k)
        fams = [j for j, nm in enumerate(PI.fam_names or []) if str(nm)[:1] in ("E", "G")]
        assert len(fams) == 2, PI.fam_names
        for j in fams:
            f0, f1 = PI.fam[j]; zc = np.unique(PI.tidx[:, f0:f1].ravel()); PI.X[:, zc] = 0.0
            print(f"abl5 events: family {PI.fam_names[j]} (rows {f0}-{f1 - 1}), {len(zc):,} input columns set to 0", flush=True)
        return PI
    T.inputs.load_input = _load_zero

_orig = T.PointsNet.__init__


def _init(self, *a, **k):
    _orig(self, *a, **k)
    if ABL == "events":
        return
    if ABL == "decay":
        self.enc.lam = 0.0                                  # exp(0) = 1 for every past match, normalized to 1/K
        return
    menc = self.enc.menc; dim = {"zones": 3, "phases": 4}.get(ABL)          # X[:, tidx] = [n, faces (0 count, 1 value), rows, zones, phases]
    def _fp(m, X):                                                                # nets.MatchEncoder2._forward_phase with the mean taken on the gathered inputs (no extra copy of X)
        n = X.shape[0]; NC, NB, NP = m.tidx.shape[1], m.tidx.shape[2], m.NP
        assert m.tidx.ndim == 4 and NB == 12 and NP == 10, tuple(m.tidx.shape)
        Xt = X[:, m.tidx]
        if ABL == "values": Xt[:, 1] = 0.0                                          # the gathered copy, not X itself
        else: Xt = Xt.mean(dim=dim, keepdim=True).expand_as(Xt)
        T = Xt.permute(0, 2, 4, 1, 3).reshape(n * NC * NP, m.NF, NB)
        if m.conv_x is not None: T = T + torch.relu(m.conv_x(T))
        pc = torch.relu(m.percat(T.reshape(n * NC * NP, m.NF * NB))).reshape(n, NC, NP, 4).permute(0, 2, 1, 3)
        fz = torch.cat([torch.relu(l_(pc[:, :, a:b].reshape(n, NP, (b - a) * 4)) + m.phb[:, j]) for j, (l_, (a, b)) in enumerate(zip(m.famlin, m.fam))], -1)
        ht = torch.relu((m.mix(fz) * m.phg[None]).sum(1))
        return m.out(torch.cat([ht, torch.relu(m.slin(X[:, m.sidx]))], 1))
    menc._forward_phase = types.MethodType(_fp, menc)


T.PointsNet.__init__ = _init
T.log(f"abl5 = {ABL} (train_points_def_abl5.py)") if hasattr(T, "log") else None
if __name__ == "__main__":
    T.main()
