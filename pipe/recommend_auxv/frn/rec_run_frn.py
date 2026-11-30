"""Rerun the recommendation with the foreign-player limit corrected to the league rules (recsys_frn) only on the team-matches it can change,
and merge them with the other rows of the dump made before the correction (recommend_auxd/rec_grid_auxd).
Team-matches that can change = all of the 2026 K League 1 + team-matches whose match-day squad has a player of North Korean nationality.
Of the others, a few per season are rerun to check that all values equal the rows before the correction (shuffle nulls included).
Run: AUXTAG=auxdfrn AUXSRC=points_v3_auxd AUXABL=points_v3_auxd_abl NW=18 python rec_run_frn.py --families prop --check 12
Output: recommend_auxdfrn/rec_grid_auxdfrn/<family>_<season>.pkl (+ _nulls.npy), logs/rec_run_frn_<family>.json (check)
"""
import repo_paths as RP
import argparse
import fcntl
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import recsys_frn                                                              # noqa: E402
sys.modules["recsys"] = recsys_frn                                             # the recommend read by rec_run_aux, scorer etc. becomes the corrected copy
import frn_rules                                                               # noqa: E402
import rec_run_aux as RR                                                       # noqa: E402  (aux_env: AUXTAG paths)
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402
import torch                                                                   # noqa: E402

from rcommon import OUT                                                        # noqa: E402
from scorer import PointsModel                                                 # noqa: E402

OLD = Path(f"{RP.DATA}/pipe/recommend_auxd/rec_grid_auxd"); BIO = OUT / "nationality" / "player_bio_aug_20261119_v2.parquet"
LG = pd.read_parquet(f"{RP.DATA}/pipe/labels26/games.parquet").set_index("match_id").league


def same(a, b):
    """Are all values of two dump rows equal (arrays and NaN included)?"""
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray): return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b): return True
    if a is None or b is None: return a is b
    try: return bool(a == b)
    except Exception: return False


REC_KEYS = ("rec", "G", "slot", "n_iter", "overlap", "same", "coach", "coach_G")


def num_diff(a, b):
    """Largest |difference| over the numeric fields that the two rows share."""
    m = 0.0
    for k in set(a) & set(b):
        x, y = a[k], b[k]
        if isinstance(x, (int, float, np.floating, np.integer)) and isinstance(y, (int, float, np.floating, np.integer)) and not isinstance(x, bool):
            if not (np.isnan(x) and np.isnan(y)): m = max(m, abs(float(x) - float(y)))
    return m


def rec_same(a, b): return all(same(a.get(k), b.get(k)) for k in REC_KEYS if k in a and k in b)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--families", default="prop"); p.add_argument("--tests", default="A,B"); p.add_argument("--check", type=int, default=12); p.add_argument("--nulls", type=int, default=24); p.add_argument("--aff-limit", type=int, default=0, help="점검용: 바뀔 수 있는 팀-경기 앞 N개만"); p.add_argument("--out-sub", default="", help="점검용 출력 하위 폴더")
    a = p.parse_args(); torch.set_num_threads(1); od = RR.aux_env.aux_tag.RECGRID / a.out_sub if a.out_sub else RR.aux_env.aux_tag.RECGRID; od.mkdir(parents=True, exist_ok=True); const = dict(json.load(open(OUT / "grid" / "best_const.json")))
    for k in ("topk", "fcap", "max_iter"): const[k] = int(const[k])
    sDj = json.load(open(RR.aux_env.aux_tag.SDJ)); lock = open(f"{RP.REPO}/.heavy.lock", "a")
    for fam in a.families.split(","):
        rep = {}
        for te in a.tests.split(","):
            T0 = time.time(); C = pd.read_pickle(OUT / "cases" / f"cases_{te}.pkl"); C = C[C.split == "test"].reset_index(drop=True)
            ctx = pd.read_pickle(OUT / "cases" / f"ctx_{te}.pkl"); bio = pd.read_parquet(BIO); ctx["FRN"] = set(bio[bio.foreign == 1].pid.astype(int)); B = RR.bscore.load(te)
            if fam in ("prop", "prop_notrk"): PM = PointsModel(te, fam); sD = sDj[f"{te}_{fam}"]["sD"]
            else: PM = None; sD = B.sD[fam]
            RR.G_.update(C=C, ctx=ctx, const=const, LIB=ctx["LIB"], fam=fam, PM=PM, B=B, sD=sD, nulls=a.nulls if fam in ("prop", "prop_notrk") else 0)
            lg = C.match_id.map(LG); aff = [i for i in range(len(C)) if (int(C.season[i]) == 2026 and lg[i] == "K-LEAGUE1") or (frn_rules._nk() & set(int(x) for x in C.pool[i]))]
            aff = aff[:a.aff_limit] if a.aff_limit else aff; rng = np.random.default_rng(7); rest = [i for i in range(len(C)) if i not in set(aff) and not ((int(C.season[i]) == 2026 and lg[i] == "K-LEAGUE1") or (frn_rules._nk() & set(int(x) for x in C.pool[i])))]; chk = sorted(rng.choice(rest, min(a.check, len(rest)), replace=False).tolist())
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                with Pool(int(os.environ.get("NW", 12))) as pool: res = pool.map(RR.one_case, aff + chk, chunksize=2)
            finally: fcntl.flock(lock, fcntl.LOCK_UN)
            got = dict(zip(aff + chk, res)); s = int(C.season.iloc[0]); assert (C.season == s).all()
            oldR = pd.read_pickle(OLD / f"{fam}_{s}.pkl"); assert [(d["match_id"], d["team_id"]) for d in oldR] == list(zip(C.match_id.astype(int), C.team_id.astype(int))), "고치기 전 덤프의 행 순서가 사례와 다르다"
            oldN = np.load(OLD / f"{fam}_{s}_nulls.npy") if a.nulls and fam in ("prop", "prop_notrk") else None
            same_chk = [same(got[i][0], oldR[i]) and (oldN is None or np.array_equal(got[i][1], oldN[:, i])) for i in chk]
            chk_rec = [rec_same(got[i][0], oldR[i]) for i in chk]; chk_num = max([num_diff(got[i][0], oldR[i]) for i in chk] + [0.0]); chk_null = max([float(np.abs(got[i][1] - oldN[:, i]).max()) for i in chk] + [0.0]) if oldN is not None else None
            newR = list(oldR); newN = None if oldN is None else oldN.copy(); n_changed = 0
            for i in aff:
                d, nn = got[i]; n_changed += int(not rec_same(d, oldR[i]))
                if set(oldR[i]) < set(d): d = {k: d[k] for k in oldR[i]}                  # keep only the fields of the dump before the correction (baseline, earlier run code)
                newR[i] = d
                if newN is not None: newN[:, i] = nn
            pd.to_pickle(newR, od / f"{fam}_{s}.pkl")
            if newN is not None: np.save(od / f"{fam}_{s}_nulls.npy", newN)
            rep[s] = dict(n_cases=len(C), n_affected=len(aff), n_affected_k1_2026=int(sum(1 for i in aff if int(C.season[i]) == 2026 and lg[i] == "K-LEAGUE1")), n_affected_nk=int(sum(1 for i in aff if frn_rules._nk() & set(int(x) for x in C.pool[i]))),
                          n_affected_rec_changed=n_changed, n_check=len(chk), check_identical=int(sum(same_chk)), check_rec_identical=int(sum(chk_rec)), check_max_num_diff=chk_num, check_max_null_diff=chk_null, check_ids=[(int(C.match_id[i]), int(C.team_id[i])) for i in chk], minutes=round((time.time() - T0) / 60, 1))
            print(fam, s, rep[s], flush=True)
        json.dump(dict(rep, off=frn_rules.OFF, aff_limit=a.aff_limit), open(OUT / "logs" / f"rec_run_frn_{fam}{'_' + a.out_sub if a.out_sub else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
