"""Recompute the match vectors e_k of A_aux and B_aux (the same computation as pipe/recommend/encode_tokens.py; the auxiliary model was
trained together with its encoder, so the old tokens cannot be used).
Input tensor, standardization and zero-row rule are the same. Output: model_data/pipe/recommend_aux/tokens/tokens_{A,B}_aux.npy [5, N + 1, 16]
"""
import aux_env                                                                 # noqa: F401  (switches the rcommon paths first)
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from rcommon import PV3, ROOT_LAB, TENSOR, OUT
import inputs
import train_points as TP

RUNS = sys.argv[1:] or ["A_aux", "B_aux"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    T0 = time.time(); od = OUT / "tokens"; torch.set_num_threads(8)
    PI = inputs.load_input("tensor", str(ROOT_LAB), str(TENSOR)); N, C = PI.X.shape
    m0 = pd.read_parquet(od / "meta.parquet"); assert m0.equals(PI.meta.reset_index(drop=True)[m0.columns]), "행 순서(meta.parquet)가 옛 토큰과 다르다"
    print(f"텐서 {N:,}행 × {C:,}열 · 장치 {DEV} · {time.time() - T0:.0f}초", flush=True)
    for run in RUNS:
        d = PV3 / run; res = json.load(open(d / "result.json")); sp = json.load(open(d / "splits.json")); zf = res.get("zero_family", ""); assert res["tensor_dir"].endswith("tensor_v3_prov1119"), res["tensor_dir"]
        zc = np.zeros(0, int)
        if zf:                                                                                 # version without the tracking rows: set the columns of that family to 0, then standardize (as in encode_tokens.py)
            fi = [j for j, nm in enumerate(PI.fam_names) if str(nm).startswith(zf)]; assert len(fi) == 1, (zf, PI.fam_names)
            f0, f1 = PI.fam[fi[0]]; zc = np.unique(PI.tidx[:, f0:f1].ravel())
        rows_fit = np.flatnonzero(PI.meta.match_id.isin(sp["fit"]).to_numpy()); s1 = np.zeros(C); s2 = np.zeros(C)
        for c0 in range(0, len(rows_fit), 4096):
            B_ = PI.X[rows_fit[c0:c0 + 4096]].astype(np.float64)
            if len(zc): B_[:, zc] = 0.0
            s1 += B_.sum(0); s2 += (B_ ** 2).sum(0)
        mu = s1 / len(rows_fit); sd = np.sqrt(np.maximum(s2 / len(rows_fit) - mu ** 2, 0.0)).clip(1e-6); mu[PI.rawcols] = 0.0; sd[PI.rawcols] = 1.0
        mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32); nets = []
        for s in range(5):
            st = torch.load((aux_env.aux_tag.SRC if run.endswith("_aux") else aux_env.aux_tag.ABL) / run.replace("_auxnotrk", "_notrk") / f"seed{s}.pt", map_location="cpu")     # read the original and load it strictly without the auxiliary-head keys
            ax = sorted(k for k in st if k.startswith("ax_")); assert ax == ["ax_c", "ax_g", "ax_w"], ax                  # the number of auxiliary-head columns (VAEP version 5, defence version 10) does not affect the tokens
            net = TP.PointsNet(PI, 16, 0.2, nf=int(st["tw"].shape[1]), aux=False); net.load_state_dict({k: v for k, v in st.items() if not k.startswith("ax_")}, strict=True); net.eval().to(DEV); nets.append(net)
        TOK = np.zeros((5, N + 1, 16), np.float32)
        with torch.no_grad():
            for c0 in range(0, N + 1, 2048):
                c1 = min(c0 + 2048, N); Xc = PI.X[c0:c1].copy() if c0 < N else np.zeros((0, C), np.float32)
                if len(zc) and len(Xc): Xc[:, zc] = 0.0
                Xs = np.clip((Xc - mu32) / sd32, -5, 5) if len(Xc) else Xc
                if c1 == N: Xs = np.vstack([Xs, np.zeros((1, C), np.float32)])
                xt = torch.as_tensor(Xs).to(DEV)
                for s, net in enumerate(nets): TOK[s, c0:c0 + len(Xs)] = net.enc.menc(xt).cpu().numpy()
                if c1 == N: break
        np.save(od / f"tokens_{run}.npy", TOK); print(f"[{run}] zero_family={zf or '-'}(0으로 둔 열 {len(zc):,}) · 적합 행 {len(rows_fit):,} · 저장 {TOK.shape} · {(time.time() - T0) / 60:.1f}분", flush=True)


if __name__ == "__main__":
    main()
