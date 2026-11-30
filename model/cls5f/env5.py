"""Step 4: run environment that retrains the detectors (run, passing option, engagement) and the attribute classifiers with 5-fold cross-fitting.

The tracking modules of the earlier pipeline (tracking/) and cls2425/ssac_env.py are not modified. At run time the original source is read,
and only the lines that hard-code 2 folds are replaced as strings before it runs. The number of replaced lines is checked per script, and scripts not in the list are not run.
Only the number of folds changes. Training procedure, features, settings and alignment-quality criteria are the same as in the earlier pipeline.

  SSAC5_SPLIT=y24    A = labelled matches of 2024 (training, 5 folds), B = labelled matches of 2025 and 2026 (check only, not used for training)
  SSAC5_SPLIT=y2425  A = labelled matches of 2024 and 2025 (training, 5 folds), B = labelled matches of 2026 (check only)
  SSAC5_K            number of folds (default 5)
  SSAC_OUT           output root (separate per split)

Folds: sort the A matches, draw a default_rng(1) permutation and cut it in order into K equal parts (same method as the 2 folds of the earlier pipeline).
Values of the matches in fold k come from the model trained without fold k (f{k}). B matches and unlabelled matches use the model trained on all of A (full).
"""
import repo_paths as RP
import os, sys, types
assert os.environ.get("SSAC_OUT", "").startswith(f"{RP.DATA}/cls5f/"), "SSAC_OUT 을 분할마다 cls5f 아래로 지정"
os.environ["SSAC_SPLIT"] = "new"          # keep the alignment-quality criteria of ssac_env (labelled matches 2024-26); only the A/B split changes below
sys.path.insert(0, f"{RP.REPO}/model/cls2425")
import ssac_env  # noqa: E402  (paths, output root, process cap 20)
import numpy as np  # noqa: E402
import sc_truth as st  # noqa: E402

SPLIT5 = os.environ["SSAC5_SPLIT"]; K = int(os.environ.get("SSAC5_K", 5))
A_SEASONS = {"y24": (2024,), "y2425": (2024, 2025)}[SPLIT5]
SC = f"{RP.REPO}/tracking/phase_v2/sc_rep"


def good_games_5():
    A, half = ssac_env.good_games_new()
    seas = A.groupby("gid").season.first()
    return A, {g: ("A" if int(seas[g]) in A_SEASONS else "B") for g in half}


_FOLD5 = {}


def fold_of_5(gid, half=None):
    if not _FOLD5:
        _, H = st.good_games(); A = sorted(g for g, h in H.items() if h == "A")
        perm = np.random.default_rng(1).permutation(A)
        _FOLD5.update({int(g): 1 + i * K // len(A) for i, g in enumerate(perm)})
    return _FOLD5.get(int(gid))


st.good_games = good_games_5; st.fold_of = fold_of_5

# ---- lines to replace in the original source (old string, new string, required count) ----
LAM = ("lambda g: 0 if st.fold_of(g) == 1 else 1", "lambda g: st.fold_of(g) - 1")
K01 = ("for k in (0, 1):", "for k in range(K):")
K12 = ("for k in (1, 2):", "for k in range(1, K + 1):")
PO_OLD = '''    rng = np.random.default_rng(1); perm = rng.permutation(A); A1, A2 = sorted(perm[: len(A) // 2]), sorted(perm[len(A) // 2:])
    c1, b1 = fit(A1); joblib.dump(c1, f"{VAL}/_po_c1.joblib"); c2, b2 = fit(A2); joblib.dump(c2, f"{VAL}/_po_c2.joblib")
    print("2겹 학습 완료 · 양성 비율", round(b1, 3), round(b2, 3), flush=True)
    tasks = [(g, f"{VAL}/_po_c2.joblib") for g in A1] + [(g, f"{VAL}/_po_c1.joblib") for g in A2]
'''
PO_NEW = '''    for k in range(1, K + 1):     # 폴드 k 경기용 프레임 모델 = 폴드 k 를 뺀 A 로 학습
        ck, bk = fit(sorted(g for g in A if st.fold_of(g) != k)); joblib.dump(ck, f"{VAL}/_po_cv{k}.joblib")
        print(f"폴드 {k} 학습 완료 · 양성 비율", round(bk, 3), flush=True)
    tasks = [(g, f"{VAL}/_po_cv{st.fold_of(g)}.joblib") for g in A]
'''
VR_FOLD = ("_perm = np.random.default_rng(1).permutation(_AA); FOLD = {int(g): (1 if i < len(_AA) // 2 else 2) for i, g in enumerate(_perm)}",
           "FOLD = {int(g): st.fold_of(g) for g in _AA}")
VR_PO = ('if fold is not None: clf = joblib.load(f"{st.VAL}/_po_c{2 if fold == 1 else 1}.joblib")',
         'if fold is not None: clf = joblib.load(f"{st.VAL}/_po_cv{fold}.joblib")')
PL2_POF = ('_M["pof_f1"] = joblib.load(f"{VAL}/_po_c2.joblib"); _M["pof_f2"] = joblib.load(f"{VAL}/_po_c1.joblib")',
           '_M.update({f"pof_f{k}": joblib.load(f"{VAL}/_po_cv{k}.joblib") for k in range(1, K + 1)})')

SCRIPTS = {
    "val_run2425.py": [VR_FOLD + (1,), VR_PO + (1,)],
    "po_train.py": [(PO_OLD, PO_NEW, 1)],
    "po_event_train_v2.py": [LAM + (1,), K01 + (2,)],
    "obr_train_v2.py": [LAM + (1,), K01 + (1,)],
    "obe_train_v2.py": [LAM + (1,), K01 + (2,)],
    "final_eval_v2.py": [],
    "final_eval_v5.py": [K12 + (1,)],
    "attr_train_v5.py": [K12 + (4,)],
    "attr_merge_v5.py": [],
}


def patched(path, reps):
    src = open(path).read()
    for old, new, n in reps:
        c = src.count(old)
        assert c == n, f"{os.path.basename(path)}: 바꿀 줄이 {c}개 (기대 {n}): {old[:60]}"
        src = src.replace(old, new)
    for bad in ("fold_of(g) == 1 else", "for k in (0, 1)", "for k in (1, 2)", "_po_c1", "_po_c2"):
        assert bad not in src, f"{os.path.basename(path)}: 2폴드 흔적이 남음: {bad}"
    return src


def load_module(name, path, reps):
    """Import the original module from the patched source and register it in sys.modules. Later imports by other modules get this module."""
    mod = types.ModuleType(name); mod.__file__ = path; mod.K = K
    sys.modules[name] = mod
    exec(compile(patched(path, reps), path, "exec"), mod.__dict__)
    return mod


def run_script(path, argv):
    """Run the script the same way as runpy.run_path(run_name='__main__') (so that forked worker processes can find the functions of __main__)."""
    reps = SCRIPTS[os.path.basename(path)]
    src = patched(path, reps)
    mod = types.ModuleType("__main__"); mod.__file__ = path; mod.K = K
    sys.modules["__main__"] = mod; sys.argv = [path] + list(argv)
    exec(compile(src, path, "exec"), mod.__dict__)


load_module("pipeline_v2", f"{SC}/pipeline_v2.py", [PL2_POF + (1,)])
