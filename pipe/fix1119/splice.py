#!/usr/bin/env python
"""tensor_v2_26_fix1119: in tensor_v2_26, reassemble only the two matches (126358, 165462) from the corrected inputs and swap them in.

Assembly is the unchanged _tensor_one of the code that built tensor_v2_26 (ingest26/tensor_copy, tensor_v2 settings: 3 s recovery window + xT in the opponent's direction for defensive duels, first-stage values).
  repro  assemble the two matches from the original inputs (tensor26/units, labels26) and check that their cells, scalars and index are bit-identical to those in tensor_v2_26 (reproduction check of the procedure)
  build  assemble the two matches from the corrected inputs (tensor26_fix1119/units, labels26_fix1119) and swap them in → <DATA_ROOT>/pipe/tensor_v2_26_fix1119/<season>/
         T09–T10 values: the rows of the two matches in the passing-option table of the value step are based on the old detections, so they are not used; the values are computed with the same formula instead (xT × σ(a·lane_margin + b), pc_fit.json fitted on 2024).
         (on the other matches the difference between the table values and this formula is at most 2.8e-17)
The cells, scalars and index of all other matches are copied unchanged from the base files.
"""
import repo_paths as RP
import json, os, shutil, sys, time
from pathlib import Path
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
TC = f"{RP.REPO}/pipe/ingest26/tensor_copy"
sys.path.insert(0, TC); sys.path.insert(0, TC + "/vendor")
import numpy as np, pandas as pd
import config as CFG
CFG.PHASE_PREV_MAX_GAP = {"E34": 3.0}; CFG.DUEL_VALUE_BY_SITUATION = True        # build.py tensor --recovery-gap 3 --duel-value-situation
import build as B, assemble as AS
MD = Path(f"{RP.DATA}/pipe")
BASE = MD / "tensor_v2_26"; OUT = MD / "tensor_v2_26_fix1119"
TWO = [(126358, 2024, "K-LEAGUE1"), (165462, 2025, "K-LEAGUE1")]
KEY = ["match_id", "player_id", "row", "zone", "phase"]


def assemble_two(fixed):
    if fixed:
        CFG.LABELS = MD / "labels26_fix1119"; CFG.PHASE_DIR = CFG.LABELS / "phase_clear"; CFG.UNITS_DIR = MD / "tensor26_fix1119" / "units"
        assert (CFG.LABELS / "lineups.parquet").exists(), "labels26_fix1119 묶음(lineups)이 아직 없다"
    out = {}
    for g, s, lg in TWO:
        if fixed:
            O = AS.options_table(s); AS._OPT[s] = O[O.game_id != g] if O is not None else None
        c, sc, I, qa, st = B._tensor_one((s, g, lg, "v1", CFG.PHASE_TOL))
        assert c is not None, qa
        out[g] = (s, c, sc, I, qa, st)
        print(g, s, "칸", len(c), "선수", len(sc), "가치 원천", {k: v for k, v in st.items() if k in ("xt_pc", "xt_end")}, flush=True)
    return out


def same(a, b, sort=None):
    if sort: a = a.sort_values(sort, kind="mergesort").reset_index(drop=True); b = b.sort_values(sort, kind="mergesort").reset_index(drop=True)
    else: a = a.reset_index(drop=True); b = b.reset_index(drop=True)
    return bool(a.shape == b.shape and list(a.columns) == list(b.columns) and all((a[c].to_numpy() == b[c].to_numpy()).all() for c in a.columns))


def repro():
    R = assemble_two(False); res = {}
    for g, (s, c, sc, I, qa, st) in R.items():
        Cb = pd.read_parquet(BASE / str(s) / "cells.parquet"); Sb = pd.read_parquet(BASE / str(s) / "scalars.parquet"); Ib = pd.read_parquet(BASE / str(s) / "index.parquet")
        cb = Cb[Cb.match_id == g]; sb = Sb[Sb.match_id == g]; ib = Ib[Ib.match_id == g]
        c = c.astype(Cb.dtypes.to_dict()); sc = sc.astype(Sb.dtypes.to_dict()); I = I[ib.columns].astype(Ib.dtypes.to_dict())
        res[g] = dict(cells=same(cb, c, KEY), scalars=same(sb, sc, ["player_id"]), index=same(ib, I, ["player_id"]), n_cells=len(c))
    print("재현 확인:", res); json.dump(res, open(MD / "fix1119" / "splice_repro.json", "w"), indent=1)


def build():
    R = assemble_two(True); OUT.mkdir(exist_ok=False); rep = {}
    for s in (2024, 2025, 2026):
        d = OUT / str(s); d.mkdir()
        Cb = pd.read_parquet(BASE / str(s) / "cells.parquet"); Sb = pd.read_parquet(BASE / str(s) / "scalars.parquet"); Ib = pd.read_parquet(BASE / str(s) / "index.parquet")
        C, S, I = Cb, Sb, Ib
        for g, (ss, c, sc, ii, qa, st) in R.items():
            if ss != s: continue
            c = c.astype(Cb.dtypes.to_dict()); sc = sc.astype(Sb.dtypes.to_dict()); ii = ii[Ib.columns].astype(Ib.dtypes.to_dict())
            # keep the match's position (order) and replace only that match's block of rows
            def put(T, new):
                pos = np.flatnonzero((T.match_id == g).to_numpy()); assert len(pos) and (np.diff(pos) == 1).all(), "경기 행이 연속이 아님"
                return pd.concat([T.iloc[:pos[0]], new, T.iloc[pos[-1] + 1:]], ignore_index=True)
            C = put(C, c.sort_values(KEY, kind="mergesort")); S = put(S, sc); I = put(I, ii)
            rep[g] = dict(season=s, cells_old=int((Cb.match_id == g).sum()), cells_new=len(c), players_old=int((Sb.match_id == g).sum()), players_new=len(sc))
        C.to_parquet(d / "cells.parquet", index=False); S.to_parquet(d / "scalars.parquet", index=False); I.to_parquet(d / "index.parquet", index=False)
        shutil.copy2(BASE / str(s) / "rows.json", d / "rows.json")
        bm = json.load(open(BASE / str(s) / "manifest.json"))
        bm["fix1119"] = dict(base=str(BASE), replaced=rep, units=str(MD / "tensor26_fix1119" / "units"), labels=str(MD / "labels26_fix1119"),
                             raw_patch=f"{RP.RAW}/new_raw_patches/ball_flip_1119", built=time.strftime("%F %T"),
                             note="두 경기만 바로잡은 트래킹(공 좌표 점대칭)으로 검출·라벨·단위 표를 다시 내 조립. 나머지 경기는 기준 파일 그대로")
        json.dump(bm, open(d / "manifest.json", "w"), ensure_ascii=False, indent=1, default=str)
    print("완료:", rep)


if __name__ == "__main__":
    {"repro": repro, "build": build}[sys.argv[1]]()
