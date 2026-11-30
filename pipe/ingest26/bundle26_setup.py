#!/usr/bin/env python
"""Set-up of the step that bundles the two leagues (ingest26). The code of the other steps is not changed; only the path strings in copies
are replaced.

  code      two copies of the label code (labels_main = main version, labels_ctrl = control version) and a copy of the tensor code (tensor_copy).
            Only path strings change (REPL below). The changed lines are written to code_diff.txt.
  root      labels26 folder: the per-match labels (phase, frames, prob, pp, phase_smooth, phase_merge, phase_clear) are links to the existing
            folders for 2024 and 2025; for 2026, links to the existing match files + links to the new matches (ingest26/labels).
            phase_status.csv = existing rows + new rows; the 4 existing matches with shifted coordinates get status excluded_shift (they are
            dropped at the tracking step). check/lambda.json and exclude_lineup.csv are copied.
            An xT grid link (values/xt -> the existing values/xt) is added to the tensor value folder (ingest26/values).
  control   input of the control version (labels26/control_add_new): the existing outputs (attempts, points and match table, with the
            shifted-coordinate matches) + the rows of the new matches. This input serves only to check that the team terms of earlier
            matches stay the same when new matches are added.
Run: python bundle26_setup.py code | root | control
"""
import repo_paths as RP
import json, os, shutil, subprocess, sys
from pathlib import Path
import pandas as pd

ING = Path(f"{RP.REPO}/pipe/ingest26")
I = Path(f"{RP.DATA}/pipe/ingest26")
MERGED = I / "a26_merged"
LAB = Path(f"{RP.DATA}/pipe/labels")
L26 = Path(f"{RP.DATA}/pipe/labels26")
CTRL = L26 / "control_add_new"
LABCODE = Path(f"{RP.REPO}/pipe/labels")
TENCODE = Path(f"{RP.REPO}/pipe/tensor")
SCRIPTS = ["lablib.py", "lineups.py", "attempts.py", "team_terms.py", "exp_share.py", "points.py", "points_eval.py", "select_merge.py", "select_lambda.py"]
KINDS = ["phase", "frames", "prob", "pp", "phase_smooth", "phase_merge", "phase_clear"]
SHIFT_OLD = [219267, 219268, 219376, 219380]


def labels_repl(out_root, code_dir):
    return [(f'"{RP.REPO}/pipe/labels"', f'"{code_dir}"'),
            (f'"{RP.DATA}/pipe/labels"', f'"{out_root}"'),
            (f'"{RP.UPSTREAM}/t2425_2026/vaep_all/players.csv"', f'"{MERGED}/vaep_all/players.csv"'),
            (f'"{RP.DATA}/xg/team_npxg.parquet"', f'"{MERGED}/ssac27_xg/team_npxg.parquet"')]


TENSOR_REPL = [('OUT = MD / "pipe" / "tensor" ', 'OUT = MD / "pipe" / "tensor26" '),
               ('LABELS = MD / "pipe" / "labels" ', 'LABELS = MD / "pipe" / "labels26" '),
               ('VALUES = MD / "pipe" / "values" ', 'VALUES = MD / "pipe" / "ingest26" / "values" '),
               (f'A26 = Path("{RP.UPSTREAM}/t2425_2026")', f'A26 = Path("{MERGED}")'),
               ('2026: MD / "det26_m2425" / "sc_rep" / "events_v5"}', '2026: MD / "pipe" / "ingest26" / "det26_m2425" / "sc_rep" / "events_v5"}')]


def copy_patch(src_dir, files, dst_dir, repl, log):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        s = open(src_dir / f).read(); t = s
        for a, b in repl:
            t = t.replace(a, b)
        open(dst_dir / f, "w").write(t)
        r = subprocess.run(["diff", str(src_dir / f), str(dst_dir / f)], capture_output=True, text=True)
        log.write(f"### {src_dir / f} → {dst_dir / f}\n{r.stdout}\n")


def cmd_code():
    with open(ING / "code_diff.txt", "w") as log:
        for name, root in (("labels_main", L26), ("labels_ctrl", CTRL)):
            copy_patch(LABCODE, SCRIPTS, ING / name, labels_repl(root, ING / name), log)
        td = ING / "tensor_copy"
        if td.exists(): shutil.rmtree(td)
        shutil.copytree(TENCODE, td, ignore=shutil.ignore_patterns("__pycache__"))
        s = open(TENCODE / "config.py").read(); t = s
        for a, b in TENSOR_REPL:
            assert t.count(a) == 1, a
            t = t.replace(a, b)
        open(td / "config.py", "w").write(t)
        r = subprocess.run(["diff", str(TENCODE / "config.py"), str(td / "config.py")], capture_output=True, text=True)
        log.write(f"### {TENCODE / 'config.py'} → {td / 'config.py'}\n{r.stdout}\n")
    print(open(ING / "code_diff.txt").read())


def cmd_root():
    newlab = I / "labels"
    st_new = pd.read_csv(newlab / "phase_status.csv")
    new_ids = {int(x) for x in open(I / "new_ids.txt").read().split()}
    st_new = st_new[st_new.match_id.isin(new_ids)]
    for k in KINDS:
        for s in (2024, 2025):
            d = L26 / k / str(s); d.parent.mkdir(parents=True, exist_ok=True)
            if not d.exists(): d.symlink_to(LAB / k / str(s))
        d = L26 / k / "2026"; d.mkdir(parents=True, exist_ok=True)
        n_old = n_new = 0
        for f in os.listdir(LAB / k / "2026"):
            if not (d / f).exists(): (d / f).symlink_to(LAB / k / "2026" / f)
            n_old += 1
        for f in os.listdir(newlab / k / "2026"):
            g = int(f.split(".")[0])
            if g in new_ids:
                assert not (d / f).exists() or (d / f).resolve() == (newlab / k / "2026" / f).resolve(), f
                if not (d / f).exists(): (d / f).symlink_to(newlab / k / "2026" / f)
                n_new += 1
        print(f"{k}/2026: 기존 {n_old} + 신규 {n_new}")
    st = pd.read_csv(LAB / "phase_status.csv")
    assert not set(st.match_id) & set(st_new.match_id)
    st = pd.concat([st, st_new[[c for c in st.columns if c in st_new.columns]]], ignore_index=True)
    hit = st.match_id.isin(SHIFT_OLD); st.loc[hit, "status"] = "excluded_shift"
    st.to_csv(L26 / "phase_status.csv", index=False)
    (L26 / "check").mkdir(exist_ok=True)
    shutil.copy2(LAB / "check" / "lambda.json", L26 / "check" / "lambda.json")
    shutil.copy2(LAB / "exclude_lineup.csv", L26 / "exclude_lineup.csv")
    xt = I / "values" / "xt"
    if not xt.exists(): xt.symlink_to(Path(f"{RP.DATA}/pipe/values/xt"))
    print(f"phase_status: {len(st)}행 · 상태 {st.status.value_counts().to_dict()} · excluded_shift {sorted(st[hit].match_id)}")


def cmd_control():
    """Input of the control version: the existing outputs (with the shifted-coordinate matches, made by the existing code) + the new-match rows of the main version."""
    new_ids = {int(x) for x in open(I / "new_ids.txt").read().split()}
    CTRL.mkdir(parents=True, exist_ok=True); (CTRL / "check").mkdir(exist_ok=True)
    for f in ("games.parquet", "attempts_clear.parquet", "points_clear.parquet", "points_clear_seg.parquet", "points_clear_poss.parquet"):
        A = pd.read_parquet(LAB / f); B = pd.read_parquet(L26 / f)
        B = B[B.match_id.isin(new_ids)][[c for c in A.columns if c in B.columns]]
        assert not set(A.match_id) & set(B.match_id), f
        C = pd.concat([A, B.astype({c: A[c].dtype for c in B.columns if str(A[c].dtype) != str(B[c].dtype) and not B[c].isna().all()})], ignore_index=True)
        C.to_parquet(CTRL / f, index=False)
        print(f"{f}: 기존 {len(A)} + 신규 {len(B)}")
    shutil.copy2(LAB / "exclude_lineup.csv", CTRL / "exclude_lineup.csv")
    shutil.copy2(LAB / "check" / "lambda.json", CTRL / "check" / "lambda.json")


if __name__ == "__main__":
    {"code": cmd_code, "root": cmd_root, "control": cmd_control}[sys.argv[1]]()
