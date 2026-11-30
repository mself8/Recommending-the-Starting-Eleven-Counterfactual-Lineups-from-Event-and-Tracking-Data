"""Phase v4 training experiment: A only (2024, 168 matches), match-level K-fold cross-fitting. Each fold trains LightGBM on the remaining matches and predicts all frames of the held-out matches.

Labels: frames of the 4 SC classes (build-up, progression, finishing, transition[+quick break]) where our possession team = SC possession team (lag-corrected alignment). One training frame every STRIDE frames.
Output: phase_v4/cv/{tag}/{gid}.npy (float16 [F, 4] probabilities; 0 for frames without our team)
python src/phase_v4/learn_v4.py --tag base [--folds 4]
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE) + "/phase_v3")
import phase_eval as pe

CACHE = (MP.OUT_TRK + "/phase_v4/cache"); OUT = (MP.OUT_TRK + "/phase_v4")
Y4 = {"build_up": 0, "create": 1, "finish": 2, "transition": 3, "quick_break": 3}
DROP = {"tpid", "team", "sc", "sc_team", "sc_l0", "sc_team_l0"}
CAT = ["lab", "lab0", "struct", "kind", "pp_end", "pp_lab_end"]
SEED = 20261011


def feats(cols, drop_extra=()):
    return [c for c in cols if c not in DROP and c not in set(drop_extra)]


def load_train(gids, stride=3, drop_extra=()):
    Xs, ys = [], []
    for g in gids:
        X = pd.read_parquet(f"{CACHE}/{g}_feat.parquet")
        m = X.sc.isin(list(Y4)) & (X.team > 0) & (X.team == X.sc_team)
        idx = np.flatnonzero(m.to_numpy())[::stride]
        fc = feats(X.columns, drop_extra)
        Xs.append(X.iloc[idx][fc]); ys.append(X.sc.iloc[idx].map(Y4).to_numpy())
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys)


def fit(X, y, params, threads=10, w=None):
    import lightgbm as lgb
    p = dict(objective="multiclass", num_class=4, learning_rate=0.08, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=1.0, num_threads=threads, verbose=-1, seed=SEED)
    p.update(params.get("lgb", {}))
    ds = lgb.Dataset(X, y, weight=w, categorical_feature=[c for c in CAT if c in X.columns], free_raw_data=False)
    return lgb.train(p, ds, num_boost_round=params.get("rounds", 300))


def predict_game(model, g, drop_extra=()):
    X = pd.read_parquet(f"{CACHE}/{g}_feat.parquet")
    fc = feats(X.columns, drop_extra)
    pr = np.zeros((len(X), 4), np.float32); m = (X.team > 0).to_numpy()
    if m.any(): pr[m] = model.predict(X.loc[m, fc], num_threads=4)
    return pr


def _fold(args):
    k, tr_g, te_g, params, tag = args
    t0 = time.time()
    X, y = load_train(tr_g, params.get("stride", 3), params.get("drop", ()))
    w = None
    if params.get("cw"):
        cw = np.asarray(params["cw"], float); w = cw[y]
    model = fit(X, y, params, threads=params.get("threads", 10), w=w)
    for g in te_g: np.save(f"{OUT}/cv/{tag}/{g}.npy", predict_game(model, g, params.get("drop", ())).astype(np.float16))
    imp = pd.Series(model.feature_importance("gain"), index=model.feature_name()).sort_values(ascending=False)
    return k, time.time() - t0, imp


def folds(gids, K=4):
    rng = np.random.RandomState(SEED); g = np.array(sorted(gids)); rng.shuffle(g)
    return [list(g[i::K]) for i in range(K)]


def run_cv(tag, params, K=4):
    os.makedirs(f"{OUT}/cv/{tag}", exist_ok=True)
    json.dump(params, open(f"{OUT}/cv/{tag}/params.json", "w"), indent=1, default=str)
    H = pe.halves(); A = [g for g, h in H.items() if h == "A"]
    FO = folds(A, K)
    tasks = [(k, [g for j, f in enumerate(FO) if j != k for g in f], FO[k], params, tag) for k in range(K)]
    with Pool(K) as p: R = p.map(_fold, tasks)
    imp = sum(r[2] for r in R) / K
    return [r[1] for r in R], imp


class Pred:
    """CV predictions -> labels. mode: raw (per-frame argmax) . ppend (our PP span = prediction at the PP end frame) . ppavg (mean probability over the PP span). bias = per-class log-probability offset."""
    NAMES = np.array(["build_up", "create", "finish", "transition"], dtype=object)
    def __init__(self, tag, mode="raw", bias=(0, 0, 0, 0), prm=None, d=None):
        self.tag = tag; self.mode = mode; self.bias = np.asarray(bias, float); self.prm = prm; self.d = d or f"{OUT}/cv/{tag}"
    def probs(self, gid, F, P, team):
        pr = np.load(f"{self.d}/{gid}.npy").astype(np.float32)
        lp = np.log(np.maximum(pr, 1e-9)) + self.bias
        if self.mode in ("ppend", "ppavg"):
            Pp = P.sort_values(["po", "f0"]).reset_index(drop=True); n = len(F)
            lp2 = lp.copy()
            for r in Pp.itertuples():
                if r.f1 >= n or team[r.f1] != r.team: continue
                if self.mode == "ppend": lp2[r.f0:r.f1 + 1] = lp[r.f1]
                else: lp2[r.f0:r.f1 + 1] = lp[r.f0:r.f1 + 1].mean(0)
            lp = lp2
        return lp
    def __call__(self, gid, F, P, S):
        import phase_rules_v3 as r3
        lab, team, inplay, struct = r3.labels(F, P, self.prm)
        lp = self.probs(gid, F, P, team)
        out = self.NAMES[np.argmax(lp, 1)].astype(object)
        out[team <= 0] = "x"
        return out, team, inplay


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="base"); ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--params", default="{}"); a = ap.parse_args()
    prm = json.loads(a.params)
    t = time.time(); secs, imp = run_cv(a.tag, prm, a.folds)
    print(f"CV {a.tag} {time.time() - t:.0f}s (겹 {[round(s) for s in secs]})"); print((imp / imp.sum()).round(4).head(30).to_string())
