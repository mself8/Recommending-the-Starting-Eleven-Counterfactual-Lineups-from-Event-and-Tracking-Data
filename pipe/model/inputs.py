"""Two input adapters. The training and evaluation code reads only PlayerInputs.

- load_tensor_input: the new tensor (C rows × 12 zones × 10 phases × 2 values + 3 scalars). C is read from rows.json of the tensor step.
- load_orig_input:   the input of the earlier pipeline as it is. Copied from load_structured of the original implementation (player_encoder_cnn.py),
                     keeping only the code path of the final setting (FULLCH=1 FAMMIX=1 DROPDEF=1, TRKREL·PHSHARE·SCALFILE = m64s16v5).

PlayerInputs.X is the player-match matrix in raw units (counts with log1p); the training code standardizes it on the rows of the training period.
"""
import repo_paths as RP
import json, re
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
from mcommon import PIPE, to_day


@dataclass
class PlayerInputs:
    name: str
    X: np.ndarray            # [rows, columns] float32
    meta: pd.DataFrame       # same row order: player_id, match_id, day (days since 2020-01-01), season
    tidx: np.ndarray         # (face F, channel C, zone B[, phase P]) → column index in X
    sidx: np.ndarray         # scalar column indices
    fam: list                # channel family boundaries [(a, b), ...] (FAMMIX)
    rawcols: np.ndarray      # columns that are not standardized (phase-share faces of the earlier pipeline)
    pid_map: dict = field(default_factory=dict)    # label player_id → input player_id (unchanged if absent)
    match_day: dict = field(default_factory=dict)  # match_id → day
    zone_conv: bool = True                         # zone-axis convolution in the encoder: on for the 6 bands of the earlier pipeline, off for the 12 zones of the new tensor
    fam_names: list = field(default_factory=list)  # family names (for logs)

    def compact(self):
        """Keeps only the columns the encoder reads (GPU memory). The computation does not change."""
        used = np.unique(np.concatenate([self.tidx.ravel(), self.sidx.ravel()]))
        rm = np.full(self.X.shape[1], -1); rm[used] = np.arange(len(used))
        self.X = np.ascontiguousarray(self.X[:, used]); self.tidx = rm[self.tidx]; self.sidx = rm[self.sidx]
        self.rawcols = rm[self.rawcols[np.isin(self.rawcols, used)]]
        return self


# ── New tensor ──────────────────────────────────────────────────────────────────
# Storage format of the tensor step, tensor/<season>/
#   index.parquet  : player_id, match_id, date, team_id, season, league, api_pid, … (one row = player-match)
#   cells.parquet  : match_id, player_id, row(0..C-1), zone(0..11), phase(0..9), count, value  (non-zero cells only)
#   scalars.parquet: match_id, player_id, minutes, started, has_tracking
#   rows.json      : signature, shape [C, 12, 10, 2], rows [{i, id, …}]  → the number of rows C and the row codes are read from here (nothing hard-coded)
# player_id is in the canonical ID space of the earlier pipeline. If the label IDs are in another space, pid_map links them.
def load_tensor_input(root=PIPE, seasons=(2024, 2025, 2026), tensor_dir=None):
    root = Path(tensor_dir) if tensor_dir else Path(root) / "tensor"; I, CL, SC, rj0 = [], [], [], None
    for s in seasons:
        d = root / str(s)
        if not (d / "index.parquet").exists(): continue
        rj = json.load(open(d / "rows.json")); rj0 = rj0 or rj
        assert rj["signature"] == rj0["signature"] and rj["shape"] == rj0["shape"], f"{s} 행 표가 다른 시즌과 다르다"
        I.append(pd.read_parquet(d / "index.parquet", columns=["player_id", "match_id", "date", "season"]))
        CL.append(pd.read_parquet(d / "cells.parquet")); SC.append(pd.read_parquet(d / "scalars.parquet"))
    assert I, f"텐서 없음: {root}"
    C, NZ, NP, NV = rj0["shape"]; codes = [r["id"] for r in rj0["rows"]]; assert len(codes) == C and NV == 2
    I = pd.concat(I, ignore_index=True); key = pd.MultiIndex.from_arrays([I.match_id.astype(np.int64), I.player_id.astype(np.int64)])
    assert key.is_unique, "색인에 같은 선수-경기가 둘 이상"
    nc = C * NZ * NP * NV; X = np.zeros((len(I), nc + 3), np.float32)
    CL = pd.concat(CL, ignore_index=True)
    r = key.get_indexer(pd.MultiIndex.from_arrays([CL.match_id.astype(np.int64), CL.player_id.astype(np.int64)])); assert (r >= 0).all(), "색인에 없는 선수-경기의 칸"
    col = ((CL.row.to_numpy(np.int64) * NZ + CL.zone.to_numpy(np.int64)) * NP + CL.phase.to_numpy(np.int64)) * NV
    assert len(np.unique(r * nc + col)) == len(col), "같은 칸이 두 번"
    X[r, col] = np.log1p(CL["count"].to_numpy(np.float32)); X[r, col + 1] = CL["value"].to_numpy(np.float32)   # count face: log1p (same as the earlier pipeline); value face: raw values
    SC = pd.concat(SC, ignore_index=True).set_index(["match_id", "player_id"])[["minutes", "started", "has_tracking"]].astype(np.float32).reindex(key)
    assert not SC.isna().any().any(), "스칼라가 없는 선수-경기"
    X[:, nc:] = SC.to_numpy(np.float32)
    tidx = np.arange(nc).reshape(C, NZ, NP, NV).transpose(3, 0, 1, 2)    # (2 values, C rows, 12 zones, 10 phases) → phase-axis path of the encoder copied from the earlier pipeline
    sidx = nc + np.arange(3)
    lab = [c[0] for c in codes]; fam, a = [], 0                            # family = first letter of the row code (E event · G goalkeeper · T tracking); the rows of a family must be contiguous
    for b in range(1, C + 1):
        if b == C or lab[b] != lab[a]: fam.append((a, b)); a = b
    assert len({lab[a] for a, _ in fam}) == len(fam), "같은 계열 행이 떨어져 있다"
    meta = pd.DataFrame({"player_id": key.get_level_values(1).to_numpy(), "match_id": key.get_level_values(0).to_numpy(),
                         "day": to_day(I.date), "season": I.season.astype(int).to_numpy()})
    md = meta.drop_duplicates("match_id").set_index("match_id").day.to_dict()
    return PlayerInputs("tensor", X, meta, tidx, sidx, fam, np.array([], int), {}, md, zone_conv=False, fam_names=[f"{lab[a]}{b - a}행" for a, b in fam])


# ── Input of the earlier pipeline ────────────────────────────────────────────
# The paths are those of the final training run of the earlier pipeline. Only 2024–25 is available.
TB = f"{RP.UPSTREAM}"
ORIG_FILES = dict(
    games=f"{TB}/t2425/vaep_view_real/games.csv",                                  # VAEP_OUTPUT_DIR (GRID_VIEW 2024–25)
    onball=f"{TB}/t2425s/onball_gk_resid_merged_defresp_ref_gkfix.parquet",        # ONBALL_FILE
    trkrel=[f"{TB}/t2425_phase/m64v5/trk8_p1_b6.parquet"],                          # TRKREL
    phshare=[f"{TB}/t2425_phase/phshare/onball_phshare4_b6_v4.parquet", f"{TB}/t2425_phase/m64v5/trk8_phshare4_b6.parquet"],   # PHSHARE
    scal=f"{TB}/t2425_phase/m64v5/scal16.parquet",                                 # SCALFILE (no SCALDROP → all 16)
    pid_merge=f"{TB}/t2425s/pid_merge.json",                                       # raw player ID → merged ID of the earlier pipeline
)


def load_orig_input(files=ORIG_FILES):
    g = pd.read_csv(files["games"]); g["game_date"] = pd.to_datetime(g.game_date)
    g = g.sort_values("game_date").reset_index(drop=True)
    gpos = {int(r.game_id): i for i, r in g.iterrows()}
    P = pd.read_parquet(files["onball"]); P = P[P.game_id.isin(gpos)].copy(); P["t"] = P.game_id.map(gpos)
    P = P.sort_values(["player_id", "t"]).reset_index(drop=True)
    MI = pd.MultiIndex.from_arrays([P.game_id.to_numpy(), P.player_id.to_numpy()])
    cols = [c for c in P.columns if c not in ("game_id", "player_id", "t")]
    slots, NB = [], 0
    for c in cols:
        if c.startswith("tv_"):
            m = re.match(r"tv_(.+)_(\d+)$", c); slots.append(m.group(1)); NB = max(NB, int(m.group(2)) + 1)
    SL = sorted(set(slots), key=slots.index)
    ci = {c: i for i, c in enumerate(cols)}
    X = P[cols].to_numpy(np.float32)
    # FULLCH: base 39 (type × result, faces v·o·d·n) + 12 detailed pass + 1 receive + detailed shot channels. Missing faces and bands point to a zero column (_zero)
    X = np.hstack([X, np.zeros((len(X), 1), np.float32)]); Z = len(cols); cols = cols + ["_zero"]; ci["_zero"] = Z
    def idx(c): return ci.get(c, Z)
    rows4 = [[[ci[f"{k}_{s}_{b}"] for b in range(NB)] for s in SL] for k in ("tv", "to", "td", "tn")]
    chn = [(("tv", "to", "td", "tn"), s) for s in SL]
    def add(chs, vfam, nfam):
        for ch in chs:
            chn.append(((vfam, None, None, nfam), ch))
            rows4[0].append([idx(f"{vfam}_{ch}_{b}") if ch else idx(f"{vfam}_{b}") for b in range(NB)])
            rows4[1].append([Z] * NB); rows4[2].append([Z] * NB)
            rows4[3].append([idx(f"{nfam}_{ch}_{b}") if ch else idx(f"{nfam}_{b}") for b in range(NB)])
    pch = sorted({re.match(r"pv_(.+)_\d+$", c).group(1) for c in cols if c.startswith("pv_")})
    sch = sorted({re.match(r"sv_(.+)_\d+$", c).group(1) for c in cols if c.startswith("sv_")})
    add(pch, "pv", "pn"); add([""], "rx", "rn"); add(sch, "sv", "sn")          # DROPDEF=1: the 6 detailed defensive channels are left out
    fs = [len(SL), len(pch), 1, len(sch)]
    # TRKREL (structure A): 8 tracking channels, the same 6 bands, faces v·o·d·n. Adds the tracking-availability column trk_has (the scalars are replaced by SCALFILE)
    has = None
    for f in files["trkrel"]:
        TR = pd.read_parquet(f); tcols = [c for c in TR.columns if c.startswith("trk_")]
        q = [c.split("_") for c in tcols]; assert all(len(x) >= 4 for x in q) and 1 + max(int(x[-1]) for x in q) == NB
        TRv = np.nan_to_num(TR.set_index(["game_id", "player_id"])[tcols].reindex(MI).to_numpy(np.float32), nan=0.0)
        base = len(cols); X = np.hstack([X, TRv]); cols = cols + tcols
        for i, c in enumerate(tcols): ci[c] = base + i
        tch = list(dict.fromkeys("_".join(x[2:-1]) for x in q))
        for ch in tch:
            for r, face in zip(rows4, ("v", "o", "d", "n")): r.append([ci.get(f"trk_{face}_{ch}_{b}", Z) for b in range(NB)])
            chn.append((("trk_v", "trk_o", "trk_d", "trk_n"), ch))
        fs.append(len(tch))
        if has is None and "ph_trk" in TR.columns:
            has = TR.set_index(["game_id", "player_id"]).ph_trk.reindex(MI).fillna(0.0).to_numpy(np.float32)
    X = np.hstack([X, has[:, None]]); cols = cols + ["trk_has"]; ci["trk_has"] = len(cols) - 1
    # PHSHARE: appends 4 phase-share faces after the faces v·o·d·n → tidx (8, C, NB). Shares are not standardized (RAWCOLS)
    PSD = pd.concat([pd.read_parquet(f).set_index(["game_id", "player_id"]) for f in files["phshare"]], axis=1)
    pscols = [c for c in PSD.columns if "_ps" in c]; PS = sorted({c.rsplit("_ps", 1)[1] for c in pscols})
    PSv = np.nan_to_num(PSD[pscols].reindex(MI).to_numpy(np.float32), nan=0.0)
    base = len(cols); X = np.hstack([X, PSv]); cols = cols + pscols
    for i, c in enumerate(pscols): ci[c] = base + i
    rawcols = np.arange(base, base + len(pscols))
    def psidx(fams, ch, b, k):
        cands = [f_ for f_ in fams if f_] + [f_[:-1] for f_ in fams if f_ and len(f_) > 1 and not f_.startswith("trk")] + (["trk"] if fams[0].startswith("trk") else [])
        for fam in cands:
            c = f"{fam}_{ch}_{b}_ps{k}" if ch else f"{fam}_{b}_ps{k}"
            if c in ci: return ci[c]
        return Z
    for k in PS:
        rows4.append([[psidx(fams, ch, b, k) for b in range(NB)] for fams, ch in chn])
    tidx = np.array(rows4)
    e = np.cumsum([0] + fs); fam = [(int(a), int(b)) for a, b in zip(e[:-1], e[1:]) if b > a]; assert fam[-1][1] == tidx.shape[1]
    # SCALFILE: the 16 match-level scalars sx_* replace all scalars
    SX = pd.read_parquet(files["scal"]); sxc = [c for c in SX.columns if c.startswith("sx_")]
    SXv = np.nan_to_num(SX.set_index(["game_id", "player_id"])[sxc].reindex(MI).to_numpy(np.float32), nan=0.0)
    base = len(cols); X = np.hstack([X, SXv]); cols = cols + sxc
    for i, c in enumerate(sxc): ci[c] = base + i
    sidx = np.array([ci[c] for c in sxc], dtype=int)
    # log1p on the count families (same column list as the earlier pipeline, including phase-share faces whose names have the same prefix)
    cnt = [ci[c] for c in cols if c.startswith(("tn_", "zn_", "pn_", "rn_", "sn_", "dn_", "bn_", "trk_n_")) or re.match(r"trk_o_press[@_]", c)]
    X[:, cnt] = np.log1p(X[:, cnt])
    gd = g.set_index("game_id")
    meta = pd.DataFrame({"player_id": P.player_id.astype(np.int64).to_numpy(), "match_id": P.game_id.astype(np.int64).to_numpy()})
    meta["day"] = to_day(gd.game_date.reindex(meta.match_id)); meta["season"] = gd.season.reindex(meta.match_id).astype(int).to_numpy()
    pid_map = {int(k): int(v) for k, v in json.load(open(files["pid_merge"])).items()}
    md = dict(zip(g.game_id.astype(np.int64), to_day(g.game_date)))
    names = ["기본", "패스", "받기", "슈팅", "트래킹"] if len(fam) == 5 else [f"계열{j}" for j in range(len(fam))]
    return PlayerInputs("orig", X, meta, tidx, sidx, fam, rawcols, pid_map, md, fam_names=[f"{n}{b - a}" for n, (a, b) in zip(names, fam)]).compact()


def load_input(kind, root=PIPE, tensor_dir=None):
    return load_orig_input() if kind == "orig" else load_tensor_input(root, tensor_dir=tensor_dir)
