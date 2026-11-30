"""Copy of leak_check.py for the defence version (train_points_def.py): checks that shuffling the test-season targets (team points · 5 player attacking · 5 player defensive targets) leaves the predictions, weights, selection and frozen pre-season ratings (attack ratings and the 10 auxiliary cells) unchanged (maximum difference 0). If the ratings cannot be compared, the test does not count as passed.
Leakage test: checks that the predictions and ratings stay the same (maximum difference 0) when the test targets are shuffled.
Method: run train_points.py twice with the same settings and the same seeds on
  (1) the original data  (2) a copy in which the test-season team points (P_* columns of labels/points_clear.parquet) and the test-season player points file (point columns of <stage-0 folder>/<test season>.parquet) are randomly shuffled
The test-season targets do not enter training, so the seed weights, predictions (model_pre · model_pitch · stage1_pre · per seed) and player ratings (frozen before the season) of the two runs must all be equal (maximum difference 0).
It also checks that the targets were really shuffled (that the test target columns changed), i.e. the power of the test.
It takes the same arguments as train_points.py (after --, below); --out is set by this script. It is only meaningful with the deterministic setting (--deterministic).
  bash gpu_run.sh leak_check.py --test A --work <folder> --stage0 <stage-0 folder> --unit v -- <train_points arguments (--root · --tensor-dir · … --deterministic --force-set --seeds 1 …)>
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")                       # rating inference is deterministic too (use_deterministic_algorithms below)
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import labels
from mcommon import SPLITS
from train_points_def import DEFC

PY = os.environ.get("PY", sys.executable); HERE = Path(__file__).resolve().parent


def shuffled_root(root, dst, season, seed=20261123):
    """New folder that mirrors root/labels with links. Only points_clear.parquet is replaced by a copy whose point columns are shuffled within the test-season rows."""
    (dst / "labels").mkdir(parents=True, exist_ok=True); src = Path(root) / "labels"
    for f in src.iterdir():
        t = dst / "labels" / f.name
        if t.exists() or t.is_symlink(): continue
        if f.name != "points_clear.parquet": os.symlink(f.resolve(), t)
    P = pd.read_parquet(src / "points_clear.parquet"); cols = [c for c in P.columns if c.startswith("P_")]; rng = np.random.default_rng(seed); m = (P.season == season).to_numpy(); idx = np.flatnonzero(m)
    for c in cols: P.loc[P.index[idx], c] = P[c].to_numpy()[idx[rng.permutation(len(idx))]]
    P.to_parquet(dst / "labels" / "points_clear.parquet", index=False); return int(len(idx)), cols


def shuffled_stage0(src, dst, season, unit, seed=20261123):
    """Copy of the stage-0 folder: the player point columns (unit_*) of the test-season file are randomly shuffled; the other seasons are links."""
    dst.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(seed)
    for f in Path(src).glob("*.parquet"):
        if f.stem == str(season): continue
        if not (dst / f.name).exists(): os.symlink(f.resolve(), dst / f.name)
    f = Path(src) / f"{season}.parquet"
    if f.exists():
        P = pd.read_parquet(f); cols = [f"{unit}_{p}" for p in labels.PHS if f"{unit}_{p}" in P.columns] + DEFC; assert all(c in P.columns for c in cols), f"열이 없다: {cols}"
        hd = P.has_def.to_numpy(bool)                                                                                # missing values (matches without DEFCON) stay in place; shuffle only among the rows with values
        for c in cols[:5]: P[c] = P[c].to_numpy()[rng.permutation(len(P))]
        i_ = np.flatnonzero(hd)
        for c in cols[5:]: v_ = P[c].to_numpy().copy(); v_[i_] = v_[i_[rng.permutation(len(i_))]]; P[c] = v_
        P.to_parquet(dst / f.name, index=False); return len(P)
    return 0


def run(args, out, env, log):
    """One run of train_points_def.py. → exit code."""
    cmd = [PY, str(HERE / "train_points_def.py"), *args, "--out", str(out)]; log.write(" ".join(cmd) + "\n"); log.flush(); return subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode


def main():
    p = argparse.ArgumentParser(); p.add_argument("--test", choices=["A", "B"], required=True); p.add_argument("--work", required=True); p.add_argument("--stage0", required=True, help="0단계 폴더(<시즌>.parquet, 시험 시즌 파일도 있어야 섞는다)"); p.add_argument("--unit", default="v"); p.add_argument("--skip-ratings", action="store_true", help="선수 평점 비교를 건너뜀(작은 자료로 시험할 때; 가중치가 같으면 평점도 같다)"); p.add_argument("rest", nargs=argparse.REMAINDER, help="train_points.py 인자(-- 뒤). --player-aux, --root는 덮어쓴다")
    a = p.parse_args(); rest = [x for x in a.rest if x != "--"]; work = Path(a.work); work.mkdir(parents=True, exist_ok=True); tr_s, te_s = SPLITS[a.test]; log = open(work / "leak_check.log", "a")
    def opt(flag):                                                                                                  # find a value in the arguments
        return rest[rest.index(flag) + 1] if flag in rest else None
    root = opt("--root"); n, cols = shuffled_root(root, work / "root_shuf", te_s); m = shuffled_stage0(a.stage0, work / "stage0_shuf", te_s, a.unit); print(f"섞은 시험 시즌({te_s}) 팀 점수 행 {n}개(열 {cols}), 선수 점수 행 {m}개"); env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
    def args(r, st):                                                                                                # replace arguments
        x = list(rest)
        for flag, val in (("--root", r), ("--player-aux", st)):
            if flag in x: x[x.index(flag) + 1] = val
            else: x += [flag, val]
        return x
    o1, o2 = work / "base", work / "shuf"; rc1 = run(args(root, a.stage0), o1, env, log); rc2 = run(args(str(work / "root_shuf"), str(work / "stage0_shuf")), o2, env, log); assert rc1 == 0 and rc2 == 0, f"학습이 실패했다: {rc1}, {rc2} (로그 {work / 'leak_check.log'})"
    P1, P2 = pd.read_parquet(o1 / "pred_test.parquet"), pd.read_parquet(o2 / "pred_test.parquet"); K = ["match_id", "team_id", "ph"]; P1, P2 = P1.sort_values(K).reset_index(drop=True), P2.sort_values(K).reset_index(drop=True)
    assert (P1[K] == P2[K]).all().all(), "표본 순서가 다르다"; mdl = [c for c in P1.columns if c.startswith("model_") or c == "stage1_pre" or c.startswith("B")]
    out = dict(test=a.test, n=len(P1), y_changed=int((P1.y.to_numpy() != P2.y.to_numpy()).sum()), max_diff_pred={c: float(np.abs(P1[c].to_numpy() - P2[c].to_numpy()).max()) for c in mdl})
    out["max_weight_diff"] = {}
    for s in range(len(list(o1.glob("seed*.pt")))):
        w1, w2 = torch.load(o1 / f"seed{s}.pt", map_location="cpu"), torch.load(o2 / f"seed{s}.pt", map_location="cpu"); out["max_weight_diff"][f"seed{s}"] = float(max((w1[k] - w2[k]).abs().max() for k in w1)); assert set(w1) == set(w2)
    r1, r2 = json.load(open(o1 / "result.json")), json.load(open(o2 / "result.json")); out["same_selection"] = bool(r1["lr"] == r2["lr"] and r1["ep1"] == r2["ep1"] and r1["ep2"] == r2["ep2"] and r1.get("aux_lam") == r2.get("aux_lam"))
    # ratings (frozen before the season): computed from the same seed files, so they are equal if the weights are equal; computed and compared anyway as a check
    out["selection"] = dict(lr=r1["lr"], ep1=r1["ep1"], ep2=r1["ep2"], aux_lam=r1.get("aux_lam"))
    try:
        if a.skip_ratings: raise RuntimeError("--skip-ratings")
        import aux_report as AR, train_points_def as TPD
        AR.TP = TPD                                                                                                  # 10 auxiliary heads (5 attack + 5 defence)
        FR1 = AR.frozen_ratings(a.test, {"base": o1}, a.stage0, a.unit); FR2 = AR.frozen_ratings(a.test, {"shuf": o2}, a.stage0, a.unit)
        for rn in ("att", "aux"):
            A, B_ = FR1["R"]["base"][rn], FR2["R"]["shuf"][rn]
            if A is not None and B_ is not None: out[f"max_diff_rating_{rn}"] = float(np.abs(A - B_).max())
    except Exception as e: out["rating_check"] = f"평점 비교를 건너뜀({type(e).__name__}: {e})"
    O_, Q_ = pd.read_parquet(Path(a.stage0) / f"{te_s}.parquet"), pd.read_parquet(work / "stage0_shuf" / f"{te_s}.parquet"); out["stage0_rows_changed"] = {k: int((np.nan_to_num(O_[c].to_numpy(float)) != np.nan_to_num(Q_[c].to_numpy(float))).any(1).sum()) for k, c in (("attack", [f"{a.unit}_{p}" for p in labels.PHS]), ("defence", DEFC))}
    out["pass"] = bool(out["y_changed"] > 0 and "rating_check" not in out and out["stage0_rows_changed"]["defence"] > 0 and out["stage0_rows_changed"]["attack"] > 0 and "max_diff_rating_att" in out and "max_diff_rating_aux" in out and all(v == 0.0 for v in out["max_diff_pred"].values()) and all(v == 0.0 for v in out["max_weight_diff"].values()) and out["same_selection"] and all(out.get(f"max_diff_rating_{rn}", 0.0) == 0.0 for rn in ("att", "aux")))
    (work / "leak_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1)); print("통과" if out["pass"] else "통과 못 함")


if __name__ == "__main__":
    main()
