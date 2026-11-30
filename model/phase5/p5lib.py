"""Shared code of the 5-class phase classifier.

5 classes: build-up (build_up+direct), create (create), finish (finish), transition (transition+quick_break+chaotic), set play (set_play).
Disruption frames have no target (not used for training; in scoring, any phase we assign to them counts as a wrong prediction of that phase).
Input: 77 frame features (v4 feature cache of the earlier pipeline) + 10 set-play features (phase_sp/sp_lib) = 87. Settings are the same as in method 2 (phase_sp/method2_exp.py); only the number of classes is 5.
Folds: sort the labelled matches and cut a default_rng(1) permutation into 5 parts (same split as for the detectors in cls5f/env5.py).
Season order: y24 = 168 labelled matches of 2024 (2024 values = 5 folds, 2025 values = full model); y2425 = 307 labelled matches of 2024+2025 (2026 values = full model).
"""
import repo_paths as RP
import os, sys, json
sys.path.insert(0, f"{RP.REPO}/model/cls2425"); sys.path.insert(0, f"{RP.REPO}/model/phase_sp")
os.environ.setdefault("SSAC_SPLIT", "new")
import ssac_env
import numpy as np, pandas as pd
import learn_v4 as l4, phase_eval as pe, phase_rules_v3 as r3, sc_truth as st
import sp_lib as sl

C5 = ["build_up", "create", "finish", "transition", "set_play"]
KO5 = ["빌드업", "창출", "마무리", "전환", "세트피스"]
MAP5 = {"build_up": 0, "direct": 0, "create": 1, "finish": 2, "transition": 3, "quick_break": 3, "chaotic": 3, "set_play": 4}
WMD = f"{RP.UPSTREAM}/t2425_phase/phase_v4/model"
FEATS = json.load(open(f"{WMD}/config.json"))["features"] + sl.FEATS
PRM = json.load(open(f"{ssac_env.OUT}/tracking/phase_v3/params_v3.json"))
SPD = f"{RP.DATA}/phase_sp/feat"; ROOT = f"{RP.DATA}/phase5"
P5 = dict(objective="multiclass", num_class=5, learning_rate=0.05, num_leaves=127, min_data_in_leaf=300, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=l4.SEED)
A_, H = st.good_games(); SEAS = A_.groupby("gid").season.first().to_dict()
G24 = sorted(g for g in H if SEAS[g] == 2024); G25 = sorted(g for g in H if SEAS[g] == 2025); G26 = sorted(g for g in H if SEAS[g] == 2026)


def folds(gids, K=5):
    A = sorted(int(g) for g in gids); perm = np.random.default_rng(1).permutation(A)
    f = {int(g): i * K // len(A) for i, g in enumerate(perm)}
    return [[g for g in A if f[g] == k] for k in range(K)]


def X_of(g):
    X = pd.read_parquet(f"{l4.CACHE}/{g}_feat.parquet"); Z = pd.read_parquet(f"{SPD}/{g}_sp.parquet")
    assert len(X) == len(Z), g
    X[sl.FEATS] = Z[sl.FEATS].to_numpy(); X["sp_type"] = X.sp_type.astype(int)
    return X


def load_xy(gids, stride=2):
    Xs, ys = [], []
    for g in gids:
        X = X_of(g); y = X.sc.map(MAP5); m = y.notna() & (X.team > 0) & (X.team == X.sc_team)
        idx = np.flatnonzero(m.to_numpy())[::stride]; Xs.append(X.iloc[idx][FEATS]); ys.append(y.iloc[idx].astype(int).to_numpy())
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys)


def fit(gids, threads):
    import lightgbm as lgb
    X, y = load_xy(gids); cat = [c for c in list(l4.CAT) + ["sp_type"] if c in X.columns]
    return lgb.train(dict(P5, num_threads=threads), lgb.Dataset(X, y, categorical_feature=cat, free_raw_data=False), num_boost_round=600)


def predict(model, g, d, threads=4):
    X = X_of(g); pr = np.zeros((len(X), 5), np.float32); m = (X.team > 0).to_numpy()
    if m.any(): pr[m] = model.predict(X.loc[m, FEATS], num_threads=threads)
    np.save(f"{d}/{g}.npy", pr.astype(np.float16))


def lp_game(pr, bias, P, team):
    """Average the log probabilities within each player-possession segment (ppavg). Adding the bias after the average gives the same result."""
    lp = np.log(np.maximum(pr.astype(np.float32), 1e-9)) + np.asarray(bias, np.float32); n = len(lp); lp2 = lp.copy()
    for r in P.sort_values(["po", "f0"]).itertuples():
        if r.f1 >= n or team[r.f1] != r.team: continue
        lp2[r.f0:r.f1 + 1] = lp[r.f0:r.f1 + 1].mean(0)
    return lp2


def sc_frames(F, S):
    """Scoring frames: SkillCorner player-possession segments (lag-corrected) -> [(frame indices, SkillCorner phase, SkillCorner team)] (same definition as eval_v4)"""
    out = []
    for po in (0, 1):
        idx = np.flatnonzero(F.per.to_numpy() == po)
        if not len(idx): continue
        tt = F.tm.to_numpy()[idx]; s = S[S.po == po]
        k0 = np.searchsorted(tt, s.t0.to_numpy()); k1 = np.searchsorted(tt, np.maximum(s.t1.to_numpy(), s.t0.to_numpy() + 0.1))
        for j in range(len(s)):
            if k1[j] > k0[j]: out.append((idx[k0[j]:k1[j]], s.ph.iloc[j], int(s.team.iloc[j])))
    return out


def macro5(y, lp, ok, b):
    p = np.where(ok, np.argmax(lp + b, 1), 99); f = []
    for c in range(5):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c)); f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))
