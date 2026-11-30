"""Choose the smoothing penalty λ of the phase labels (168 SkillCorner-aligned matches of 2024, 5-fold cross-predictions only).

Problem: the classifier argmax often switches labels in the frames between player possessions (ball in flight) and between possessions, so there are about 1.5 times as many segments of the same team and phase as in SkillCorner.
Remedy: Viterbi decoding with a penalty λ (in log-probability units) for each label change within the same team possession (lablib.smooth).
Criterion: the λ whose total number of build-up + create + finish segments is closest to the total number of SkillCorner instances (transition and set play are left out of the criterion, because their gap comes from the different number of team possessions and cannot be closed with λ).
     A λ whose frame agreement (same scored frames as eval5, 5-class F1) falls more than 0.005 below that of λ = 0 is dropped from the candidates.
Check: with the same λ, the numbers for the 139 aligned 2025 matches (y24 full model) and the 22 aligned 2026 matches (y2425 full model) are reported as well (not used for the choice).
python select_lambda.py → <DATA_ROOT>/pipe/labels/check/lambda.csv, lambda.json
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/ingest26/labels_main")
import json, os
import numpy as np, pandas as pd
from multiprocessing import Pool
import lablib as LB
L = LB.L
LAMS = (0, 2, 5, 10, 20, 40, 80)


def one(args):
    g, d, tag = args
    F, P, S = L.pe.load_game(g); X = pd.read_parquet(f"{L.l4.CACHE}/{g}_feat.parquet", columns=["team", "tpid"])
    team = X.team.to_numpy(); tp = X.tpid.to_numpy().astype(np.int64); tp[team <= 0] = -1
    lp = L.lp_game(np.load(f"{d}/{g}.npy"), LB.bias_of(tag), P, team); per = F.per.to_numpy()
    fr_sc = L.sc_frames(F, S); out = []
    for lam in LAMS:
        lab = LB.smooth(lp, tp, lam); lab[team <= 0] = -1
        ch = np.r_[True, (lab[1:] != lab[:-1]) | (team[1:] != team[:-1]) | (per[1:] != per[:-1])]
        st = np.flatnonzero(ch); st = st[(lab[st] >= 0) & (team[st] > 0)]
        cnt = pd.crosstab(team[st], lab[st]).reindex(columns=range(5), fill_value=0)
        y = np.concatenate([np.full(len(fr), L.MAP5.get(ph, -1), np.int8) for fr, ph, tm in fr_sc])
        o = np.concatenate([np.where(team[fr] == tm, lab[fr], -1).astype(np.int8) for fr, ph, tm in fr_sc])
        tp_ = [int(np.sum((y == c) & (o == c))) for c in range(5)]; fp_ = [int(np.sum((y != c) & (o == c))) for c in range(5)]; fn_ = [int(np.sum((y == c) & (o != c))) for c in range(5)]
        for t in cnt.index: out.append(dict(match_id=g, team_id=int(t), lam=lam, **{f"n{k}": int(cnt.loc[t, k]) for k in range(5)}))
        out.append(dict(match_id=g, team_id=-1, lam=lam, **{f"tp{k}": tp_[k] for k in range(5)}, **{f"fp{k}": fp_[k] for k in range(5)}, **{f"fn{k}": fn_[k] for k in range(5)}))
    return out


def summarize(D, SC):
    rows = []
    for lam, d in D.groupby("lam"):
        c = d[d.team_id > 0]; e = d[d.team_id < 0].sum()
        f1 = [2 * e[f"tp{k}"] / max(2 * e[f"tp{k}"] + e[f"fp{k}"] + e[f"fn{k}"], 1) for k in range(5)]
        rows.append(dict(lam=lam, **{f"횟수_{L.KO5[k]}": round(c[f"n{k}"].mean(), 1) for k in range(5)}, **{f"F1_{L.KO5[k]}": round(f1[k], 3) for k in range(5)}, F1_평균=round(float(np.mean(f1)), 3)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs(f"{LB.OUT}/check", exist_ok=True)
    SC = pd.read_csv(f"{LB.OUT}/check/sc_counts_2024.csv"); ref = {k: SC[f"inst_{k}"].mean() for k in range(5)}
    sets = [("2024 정렬(5폴드)", L.G24, f"{L.ROOT}/y24/cv", "y24"), ("2025 정렬(y24)", L.G25, f"{L.ROOT}/y24/test", "y24"), ("2026 정렬(y2425)", L.G26, f"{L.ROOT}/y2425/test", "y2425")]
    res = []
    for nm, gids, d, tag in sets:
        with Pool(4) as p: R = p.map(one, [(g, d, tag) for g in gids], chunksize=2)
        D = pd.DataFrame([r for rr in R for r in rr]).fillna(0); S_ = summarize(D, SC); S_.insert(0, "경기", nm); res.append(S_)
    A = pd.concat(res, ignore_index=True); A.to_csv(f"{LB.OUT}/check/lambda.csv", index=False)
    a = A[A.경기 == "2024 정렬(5폴드)"].copy(); f0 = float(a[a.lam == 0].F1_평균.iloc[0])
    tgt = ref[0] + ref[1] + ref[2]; a["차"] = (a[["횟수_빌드업", "횟수_창출", "횟수_마무리"]].sum(1) - tgt).abs()
    ok = a[a.F1_평균 >= f0 - 0.005]; lam = int(ok.sort_values("차").lam.iloc[0])
    json.dump(dict(lam=lam, sc_ref={L.KO5[k]: round(ref[k], 2) for k in range(5)}, f1_lam0=f0), open(f"{LB.OUT}/check/lambda.json", "w"), ensure_ascii=False)
    pd.set_option("display.width", 250); print(A.to_string(index=False)); print("스킬코너 2024 인스턴스", {L.KO5[k]: round(ref[k], 1) for k in range(5)}, "· 고른 λ", lam)
