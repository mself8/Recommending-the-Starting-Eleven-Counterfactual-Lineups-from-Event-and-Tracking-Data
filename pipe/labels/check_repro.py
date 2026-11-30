"""Check whether the phase_all outputs are the same as the existing classifier outputs.
- 2024 aligned matches: stored probabilities = y24/cv predictions (fold number = the fold of train5)
- 2025 and 2026 aligned matches: labels of the new probabilities = labels of the stored y24/test and y2425/test predictions (same model, so they must agree)
- number of frames = existing frame cache
python check_repro.py [--out DIR] [--games ...]
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/labels")
import argparse
import numpy as np, pandas as pd
import lablib as LB
L = LB.L

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=LB.OUT); ap.add_argument("--games", default=""); a = ap.parse_args()
    st = pd.read_csv(f"{a.out}/phase_status{'_test' if a.games else ''}.csv"); st = st[st.status == "ok"]
    al = set(L.G24) | set(L.G25) | set(L.G26); rows = []
    for r in st[st.match_id.isin(al)].itertuples():
        g, s = int(r.match_id), int(r.season)
        pr = np.load(f"{a.out}/prob/{s}/{g}.npy"); FR = pd.read_parquet(f"{a.out}/frames/{s}/{g}.parquet")
        F, P, S = L.pe.load_game(g); X0 = pd.read_parquet(f"{L.l4.CACHE}/{g}_feat.parquet", columns=["team"])
        ref_dir = {2024: f"{L.ROOT}/y24/cv", 2025: f"{L.ROOT}/y24/test", 2026: f"{L.ROOT}/y2425/test"}[s]
        ref = np.load(f"{ref_dir}/{g}.npy"); tag = r.label_model
        lab_ref, _ = LB.labels_from_probs(ref, tag, P, X0.team.to_numpy())
        m = FR.team.to_numpy() > 0
        rows.append(dict(match_id=g, season=s, model=tag, fold=r.label_fold, frames_same=len(FR) == len(F), team_same=bool((FR.team.to_numpy() == X0.team.to_numpy()).all()),
                         prob_maxdiff=float(np.abs(pr.astype(np.float32) - ref.astype(np.float32)).max()), label_agree=float((FR.lab.to_numpy()[m] == lab_ref[m]).mean()),
                         fold_ok=(r.label_fold == LB.FOLD24.get(g, -1)) if s == 2024 else (r.label_fold == -1)))
    D = pd.DataFrame(rows); print(D.groupby("season").agg(n=("match_id", "size"), frames_same=("frames_same", "mean"), team_same=("team_same", "mean"),
                                                         prob_maxdiff=("prob_maxdiff", "max"), label_agree_min=("label_agree", "min"), fold_ok=("fold_ok", "mean")).to_string())
    if not a.games: D.to_csv(f"{a.out}/check/repro.csv", index=False)
