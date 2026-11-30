"""Phase v4 labeler: production (phase_v4_build) and the final check evaluation use the same path.

Possessing team, context (since, kind, npp, tpid) and chaotic/direct/set_play = v3 rules (phase_rules_v3, params_v3.json) as is.
4-class phase (build-up, progression, finishing, transition) = frame probabilities from a LightGBM trained on A (model/phase_v4_lgb.txt) -> add class bias -> (mode=ppavg) average over our PP intervals -> argmax.
label(F, P, O) -> dict(lab4[str: x, build_up, create, finish, transition], team, inplay, prob[n,4], lab_raw (v3 raw labels with the 4-class slots replaced by v4), ctx)
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE) + "/phase_v3")
import feat_v4 as fv4

MD = (MP.OUT_TRK + "/phase_v4/model")
PRM3 = json.load(open((MP.OUT_TRK + "/phase_v3/params_v3.json")))
NAMES = np.array(["build_up", "create", "finish", "transition"], dtype=object)


class Labeler:
    def __init__(self, md=MD, threads=1):
        self.md = md; self.cfg = json.load(open(f"{md}/config.json")); self._m = None; self.threads = threads
        self.bias = np.asarray(self.cfg.get("bias", [0, 0, 0, 0]), np.float32); self.mode = self.cfg.get("mode", "raw")

    @property
    def model(self):
        if self._m is None:
            import lightgbm as lgb
            self._m = lgb.Booster(model_file=f"{self.md}/phase_v4_lgb.txt")
        return self._m

    def label(self, F, P, O, L=105.0):
        X, team, aux = fv4.frame_features(F, P, O, PRM3)
        n = len(F); pr = np.zeros((n, 4), np.float32); m = team > 0
        if m.any(): pr[m] = self.model.predict(X.loc[m, self.cfg["features"]], num_threads=self.threads)      # 1 thread inside worker processes (avoids OpenMP oversubscription)
        lp = np.log(np.maximum(pr, 1e-9)) + self.bias
        if self.mode == "ppavg":
            lp2 = lp.copy()
            for r in P.sort_values(["po", "f0"]).itertuples():
                if r.f1 >= n or team[r.f1] != r.team: continue
                lp2[r.f0:r.f1 + 1] = lp[r.f0:r.f1 + 1].mean(0)
            lp = lp2
        lab4 = NAMES[np.argmax(lp, 1)].astype(object); lab4[~m] = "x"
        # raw labels: keep v3 chaotic, direct, set_play; 4-class slots come from v4. A transition starting from a regain in the opponent half becomes quick_break.
        raw = aux["lab"].astype(object).copy(); keep = np.isin(raw, ["chaotic", "direct", "set_play"])
        raw = np.where(keep, raw, lab4)
        qb = (raw == "transition") & (X.kind.to_numpy() == 1) & (X.x_s.to_numpy() >= L / 2)
        raw = np.where(qb, "quick_break", raw).astype(object)
        ctx = dict(since=X.since.to_numpy(), kind=X.kind.to_numpy().astype(np.int8), npp=X.npp.to_numpy().astype(np.int16), tpid=aux["tpid"])
        return dict(lab4=lab4, team=team, inplay=aux["inplay"], prob=pr, lab_raw=raw, ctx=ctx)


class EvalFn:
    """eval_v4 label function (SC comparison matches: organization features from phase_v4/cache/{gid}_org.parquet)."""
    def __init__(self, md=MD, org_dir=(MP.OUT_TRK + "/phase_v4/cache")): self.md = md; self.org_dir = org_dir; self._lb = None
    def __call__(self, gid, F, P, S):
        if self._lb is None: self._lb = Labeler(self.md)
        O = pd.read_parquet(f"{self.org_dir}/{gid}_org.parquet")
        r = self._lb.label(F, P, O)
        return r["lab4"], r["team"], r["inplay"]
