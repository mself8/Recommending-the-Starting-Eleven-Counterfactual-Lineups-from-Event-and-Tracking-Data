"""Precomputes the match vectors e_k of the four main-model runs (A_full, A_notrk, B_full, B_notrk) for every player-match row of the input tensor.

Same computation as train_points.py: input standardization = mean and standard deviation over the player-match rows of that run's fit matches (splits.json fit), clipped at ±5, zero row = 0;
for --zero-family T runs (without tracking), the cells of the 21 tracking rows are set to 0 before standardization (as in train_points); match vector = net.enc.menc(row).
Per seed [number of rows + 1, 16] (last = zero row for players without history). Player vectors (history pooling) and heads are computed by scorer.py with the seed weights.
Output: <OUT>/tokens/tokens_<run>.npy [5, N + 1, 16] float32, <OUT>/tokens/meta.parquet (row order: player_id, match_id, day, season)
flock $REPO_ROOT/.heavy.lock nice -n 19 python encode_tokens.py
"""
import json
import sys
import time

import numpy as np
import torch

from rcommon import PV3, ROOT_LAB, TENSOR, OUT, log
import inputs
import train_points as TP

RUNS = sys.argv[1:] or ["A_full", "A_notrk", "B_full", "B_notrk"]   # run names given as arguments: only those runs (for the diagnosis: A_home B_home)


def main():
    T0 = time.time(); od = OUT / "tokens"; od.mkdir(parents=True, exist_ok=True); fh = open(OUT / "logs" / "encode_tokens.log", "a")
    torch.set_num_threads(8)
    log(f"=== {time.strftime('%F %T')} 경기 벡터 미리 계산 · 텐서 {TENSOR}", fh)
    PI = inputs.load_input("tensor", str(ROOT_LAB), str(TENSOR)); N, C = PI.X.shape
    PI.meta.to_parquet(od / "meta.parquet", index=False)
    log(f"텐서 {N:,}행 × {C:,}열 · 계열 {PI.fam_names}", fh)
    for run in RUNS:
        d = PV3 / run; res = json.load(open(d / "result.json")); sp = json.load(open(d / "splits.json")); zf = res.get("zero_family", "")
        assert res["tensor_dir"].endswith("tensor_v3"), res["tensor_dir"]       # tensor_v3 at run time = the current tensor_v3_prov1119
        zc = np.zeros(0, int)
        if zf:
            fi = [j for j, nm in enumerate(PI.fam_names) if str(nm).startswith(zf)]; assert len(fi) == 1
            f0, f1 = PI.fam[fi[0]]; zc = np.unique(PI.tidx[:, f0:f1].ravel())
        rows_fit = np.flatnonzero(PI.meta.match_id.isin(sp["fit"]).to_numpy()); s1 = np.zeros(C); s2 = np.zeros(C)
        for c0 in range(0, len(rows_fit), 4096):
            B_ = PI.X[rows_fit[c0:c0 + 4096]].astype(np.float64)
            if len(zc): B_[:, zc] = 0.0
            s1 += B_.sum(0); s2 += (B_ ** 2).sum(0)
        mu = s1 / len(rows_fit); sd = np.sqrt(np.maximum(s2 / len(rows_fit) - mu ** 2, 0.0)).clip(1e-6); mu[PI.rawcols] = 0.0; sd[PI.rawcols] = 1.0
        mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32)
        nets = []
        for s in range(5):
            sd = torch.load(d / f"seed{s}.pt", map_location="cpu")                   # number of team-term columns from the checkpoint (full 4, home 1)
            net = TP.PointsNet(PI, 16, 0.2, nf=int(sd["tw"].shape[1])); net.load_state_dict(sd); net.eval(); nets.append(net)
        TOK = np.zeros((5, N + 1, 16), np.float32)
        with torch.no_grad():
            for c0 in range(0, N + 1, 2048):
                c1 = min(c0 + 2048, N); Xc = PI.X[c0:c1].copy() if c0 < N else np.zeros((0, C), np.float32)
                if len(zc) and len(Xc): Xc[:, zc] = 0.0
                Xs = np.clip((Xc - mu32) / sd32, -5, 5) if len(Xc) else Xc
                if c1 == N: Xs = np.vstack([Xs, np.zeros((1, C), np.float32)])     # zero row (Xs[-1] = 0, as in train_points)
                xt = torch.as_tensor(Xs)
                for s, net in enumerate(nets): TOK[s, c0:c0 + len(Xs)] = net.enc.menc(xt).numpy()
                if c1 == N: break
        np.save(od / f"tokens_{run}.npy", TOK)
        log(f"[{run}] zero_family={zf or '-'}(0으로 둔 열 {len(zc):,}) · 적합 행 {len(rows_fit):,} · 2단계(집합 블록) {res['ep2'] > 0} · 저장 {(time.time() - T0) / 60:.1f}분", fh)
    log(f"끝 {(time.time() - T0) / 60:.1f}분", fh)


if __name__ == "__main__":
    main()
