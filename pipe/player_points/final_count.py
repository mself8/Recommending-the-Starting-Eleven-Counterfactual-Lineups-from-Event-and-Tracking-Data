"""Final definition (action counts, goalkeepers excluded): choice of the unit (2024), check (2025, 2026), and data for comparisons within position groups.
Input: player_phase_points/final/{season}.parquet (seg_* = segment unit, final timing rule / mat_* = match unit). Both are counts with goalkeepers excluded.
Position: the same rule as the player map of the paper (Figure 7; fig6_7.py): the most frequent position over the matches played (minutes > 0) in that season. The groups DF, MF, FW are the same as well (MF = CDM, CM, CAM, LM, RM). Detailed groups: CB, FB (LB, RB, LWB, RWB), CDM, CM, CAM, WM (LM, RM), W (LW, RW, LF, RF), ST (CF).
Output: final/count_metrics.csv, final/selection_2024_count.json, final/fig6_players_{season}.csv, final/count_group_stability.csv, final/count_summary.json
"""
import repo_paths as RP
import json
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import build as B
import final_defs as FD

PH = B.PH; KO = dict(zip(PH, ["빌드업", "창출", "마무리", "전환", "세트피스"])); FIN = FD.FIN; KSB = 78025; UNITS = {"구간(S7)": "seg", "경기(M2)": "mat"}
PG = {"CB": "DF", "LB": "DF", "RB": "DF", "LWB": "DF", "RWB": "DF", "CM": "MF", "CDM": "MF", "CAM": "MF", "LM": "MF", "RM": "MF", "CF": "FW", "LW": "FW", "RW": "FW", "LF": "FW", "RF": "FW"}
DET = {"CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB", "CDM": "CDM", "CM": "CM", "CAM": "CAM", "LM": "WM", "RM": "WM", "LW": "W", "RW": "W", "LF": "W", "RF": "W", "CF": "ST"}
L = pd.read_parquet(B.LAB / "lineups.parquet", columns=["match_id", "team_id", "player_id", "position", "minutes", "is_gk"]); GM = pd.read_parquet(B.LAB / "games.parquet").set_index("match_id"); dates = GM.date.astype(str).str[:10].to_dict()
names = pd.read_csv(B.PIPE / "ingest26" / "a26_merged" / "vaep_all" / "players.csv", usecols=["player_id", "nickname"]).drop_duplicates("player_id", keep="last").set_index("player_id").nickname.to_dict()
TEAMS = pd.read_csv(B.PIPE / "ingest26" / "a26_merged" / "vaep_all" / "teams.csv").set_index("team_id")
FIG = {2025: pd.read_csv(f"{RP.REPO}/figures/data/fig6_player_phase_scores_morning.csv").set_index("player_id"), 2026: pd.read_csv(f"{RP.REPO}/figures/data/fig6_player_phase_scores_2026_morning.csv").set_index("player_id")}


def load(season):
    X = pd.read_parquet(FIN / f"{season}.parquet"); X = X[~X.match_excluded].copy(); assert X.has_mat.all(); X["date"] = X.match_id.map(dates)
    Lx = L[L.match_id.isin(X.match_id.unique()) & (L.minutes > 0)]; pos = Lx.dropna(subset=["position"]).groupby("player_id").position.agg(lambda s: Counter(s).most_common(1)[0][0]); gk = Lx.groupby("player_id").is_gk.mean()
    cols = [f"{u}_{p}" for u in ("seg", "mat") for p in PH]; a = X.groupby("player_id").agg(minutes=("minutes", "sum"), n_matches=("match_id", "nunique"), n_teams=("team_id", "nunique"), **{c: (c, "sum") for c in cols})
    c = X.groupby(["player_id", "team_id"]).agg(n=("match_id", "nunique"), mi=("minutes", "sum"), last=("date", "max")).reset_index()      # team shown: the team with more matches; if equal, more minutes; if still equal, the later team
    a["team_main"] = c.sort_values(["n", "mi", "last"], ascending=False).drop_duplicates("player_id").set_index("player_id").team_id
    a["pos"] = a.index.map(lambda p: pos.get(p, "")); a["gk"] = a.index.map(lambda p: gk.get(p, 0.0)); F = a[(a.minutes >= 900) & (a.gk < 0.5) & (a.pos != "GK")].copy()
    F["grp"] = F.pos.map(PG); F["det"] = F.pos.map(DET); assert F.grp.notna().all(), F[F.grp.isna()].pos.unique()
    for u in ("seg", "mat"):
        for p in PH: F[f"{u}90_{p}"] = 90 * F[f"{u}_{p}"] / F.minutes
        F[f"{u}90_cf"] = F[f"{u}90_cr"] + F[f"{u}90_fin"]
    return X, F


def halves(X, F, u, drop=()):
    Z = X[X.player_id.isin(F.index.difference(list(drop)))].sort_values(["player_id", "date", "match_id"]).copy(); Z["k"] = Z.groupby("player_id").cumcount() % 2
    h = Z.groupby(["player_id", "k"]).agg(minutes=("minutes", "sum"), **{p: (f"{u}_{p}", "sum") for p in PH}).reset_index(); mi = h.pivot(index="player_id", columns="k", values="minutes"); ok = mi.index[(mi[0] >= 300) & (mi[1] >= 300)]; out = {}
    for p in PH: h[p] = 90 * h[p] / h.minutes; out[p] = h.pivot(index="player_id", columns="k", values=p).loc[ok].dropna()
    return out


def sp(q): return float(spearmanr(q[0], q[1]).correlation)


rows, grows, SUM = [], [], {}
for season in (2024, 2025, 2026):
    X, F = load(season); info = dict(n_rows=int(len(pd.read_parquet(FIN / f"{season}.parquet"))), n_matches_used=int(X.match_id.nunique()), n_players=int(len(F)), grp=F.grp.value_counts().to_dict(), det=F.det.value_counts().to_dict(), two_teams=int((F.n_teams > 1).sum()), same_as_fig6=None)
    if season in FIG:
        G = FIG[season]; info["same_as_fig6"] = dict(n_fig6=int(len(G)), same_players=bool(set(G.index) == set(F.index)), same_position=int((G.reindex(F.index).position == F.pos).sum()), same_group=int((G.reindex(F.index).group == F.grp).sum()))
    for nm, u in UNITS.items():
        hv = halves(X, F, u); rho = {p: sp(hv[p]) for p in PH}; hk = halves(X, F, u, (KSB,)); rho_nk = float(np.mean([sp(hk[p]) for p in PH])); q10 = F.sort_values(f"{u}90_cr", ascending=False).head(10); comp = Counter(q10.det); mean = {g: float(F[F.det == g][f"{u}90_cr"].mean()) for g in ("CB", "FB", "CDM", "CM", "CAM", "WM", "W", "ST")}
        viol = max(0.0, mean["CDM"] - mean["CM"]) + max(0.0, mean["CM"] - mean["CAM"]); npair = int(mean["CDM"] > mean["CM"]) + int(mean["CM"] > mean["CAM"])
        gs = {}
        for tag, col, groups in (("grp", "grp", ("DF", "MF", "FW")), ("det", "det", ("CB", "FB", "CM", "W", "ST"))):
            tot = {p: 0.0 for p in PH}; n_all = 0
            for g in groups:
                ids = F.index[F[col] == g]; r = {p: sp(hv[p].loc[hv[p].index.intersection(ids)]) for p in PH}; n = int(len(hv["bu"].index.intersection(ids))); grows.append(dict(season=season, unit=nm, level=tag, group=g, n=n, **{KO[p]: round(r[p], 3) for p in PH}, mean5=round(float(np.mean(list(r.values()))), 3))); n_all += n
                for p in PH: tot[p] += n * r[p]
            gs[tag] = float(np.mean([tot[p] / n_all for p in PH]))
        rows.append(dict(season=season, unit=nm, n=int(len(F)), **{f"stab_{KO[p]}": round(rho[p], 3) for p in PH}, stab_mean=round(float(np.mean(list(rho.values()))), 4), stab_mean_no_ko=round(rho_nk, 4), stab_within_DFMFFW=round(gs["grp"], 4), stab_within_det=round(gs["det"], 4), nCB_create10=int(comp.get("CB", 0)), comp_create10="/".join(f"{k}{v}" for k, v in sorted(comp.items(), key=lambda x: -x[1])), n_CDM=int((F.det == "CDM").sum()), n_CM=int((F.det == "CM").sum()), n_CAM=int((F.det == "CAM").sum()),
                         mean_CDM=mean["CDM"], mean_CM=mean["CM"], mean_CAM=mean["CAM"], order_viol=viol, order_viol_pairs=npair))
        # Ko Seung-beom (display only)
        if KSB in F.index:
            MF = F[F.grp == "MF"]; info[f"ko_{u}"] = {(KO.get(p, "창출+마무리")): [round(float(F.loc[KSB, f"{u}90_{p}"]), 2), round(float((MF[f"{u}90_{p}"] < F.loc[KSB, f"{u}90_{p}"]).mean() * 100), 0)] for p in PH + ["cf"]}
    # percentile within the group (average rank / group size × 100; higher = larger)
    T = F.copy()
    for tag, col in (("grp", "grp"), ("det", "det")):
        T[f"n_{tag}"] = T.groupby(col).minutes.transform("size")
        for u in ("seg", "mat"):
            for p in PH + ["cf"]: T[f"pct_{tag}_{u}_{p}"] = T.groupby(col)[f"{u}90_{p}"].rank(method="average", pct=True).mul(100).round(1)
    T["name_ko"] = T.index.map(names); T["team"] = T.team_main.map(TEAMS.team_name); T["team_ko"] = T.team_main.map(TEAMS.team_name_ko)
    if season in FIG: T["name"] = T.index.map(FIG[season].name)
    keep = ["name_ko"] + (["name"] if season in FIG else []) + ["team", "team_ko", "n_teams", "pos", "det", "grp", "n_det", "n_grp", "n_matches", "minutes"] + [c for c in T.columns if c.startswith(("seg90_", "mat90_", "pct_"))]
    T[keep].round(3).rename_axis("player_id").reset_index().to_csv(FIN / f"fig6_players_{season}.csv", index=False); SUM[str(season)] = info
M = pd.DataFrame(rows); M.to_csv(FIN / "count_metrics.csv", index=False); pd.DataFrame(grows).to_csv(FIN / "count_group_stability.csv", index=False); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
print(M[["season", "unit", "n", "stab_mean", "stab_mean_no_ko", "stab_within_DFMFFW", "stab_within_det", "nCB_create10", "comp_create10", "n_CDM", "n_CM", "n_CAM", "mean_CDM", "mean_CM", "mean_CAM", "order_viol", "order_viol_pairs"]].round(3).to_string(index=False))
A = M[M.season == 2024].set_index("unit"); ids = list(UNITS); r1 = rankdata(-A.loc[ids].stab_mean.to_numpy()); r2 = rankdata(A.loc[ids].nCB_create10.to_numpy()); r3 = rankdata(A.loc[ids].order_viol.to_numpy()); s = r1 + r2 + r3
SEL = dict(rule="2024 순위 합: 홀짝 안정성 평균(클수록) + 창출 상위 10명 중앙 수비수 수(작을수록) + 창출 평균 CDM≤CM≤CAM 위반 크기(작을수록); 동률이면 안정성", table=[dict(unit=u, r_stab=float(r1[i]), r_CB=float(r2[i]), r_order=float(r3[i]), rank_sum=float(s[i])) for i, u in enumerate(ids)], chosen=ids[int(np.argmin(s))], by_stability_only=A.stab_mean.idxmax(), by_within_group_stability_only=A.stab_within_DFMFFW.idxmax())
print(json.dumps(SEL, ensure_ascii=False)); json.dump(SEL, open(FIN / "selection_2024_count.json", "w"), ensure_ascii=False, indent=1); json.dump(SUM, open(FIN / "count_summary.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(SUM, ensure_ascii=False))
