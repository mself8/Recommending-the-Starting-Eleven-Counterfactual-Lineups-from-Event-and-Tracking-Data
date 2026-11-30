"""Copy the read-only inputs into the output root (copies, not links, so the outputs of the earlier pipeline can never be overwritten). python setup_root.py <root> [copy_orig_models]"""
import repo_paths as RP
import os, shutil, sys
import pandas as pd
root = sys.argv[1]; W = f"{RP.UPSTREAM}/t2425_phase"; A26 = f"{RP.UPSTREAM}/t2425_2026"
for d in ("event", "tracking/sc_rep/val", "tracking/phase_v3", "tracking/phase_v4"): os.makedirs(f"{root}/{d}", exist_ok=True)
def cp(src, dst):
    if not os.path.exists(dst): shutil.copy2(src, dst)
cp(f"{RP.UPSTREAM}/t2425/xt_grid_12x8.npy", f"{root}/event/xt_grid_12x8.npy")
for f in ("align.parquet", "players.parquet"): cp(f"{W}/sc_rep/val/{f}", f"{root}/tracking/sc_rep/val/{f}")
cp(f"{W}/phase_v3/params_v3.json", f"{root}/tracking/phase_v3/params_v3.json")
ag = f"{root}/tracking/align_games.parquet"
if not os.path.exists(ag): pd.concat([pd.read_parquet(f"{W}/align_games.parquet"), pd.read_parquet(f"{A26}/phase/align_games.parquet")], ignore_index=True).to_parquet(ag, index=False)
if len(sys.argv) > 2:      # for the reproduction check: copy the trained models of the earlier pipeline
    for f in ("po_model.joblib", "_po_c1.joblib", "_po_c2.joblib"): cp(f"{W}/sc_rep/val/{f}", f"{root}/tracking/sc_rep/val/{f}")
print("준비", root, sorted(os.listdir(f"{root}/tracking/sc_rep/val")))
