"""Per-match player predictions of the defence version (points_v3_auxd/A_aux, B_aux, seeds 0–4), inference only. A copy of pred_vaep/make_pred.py; the only difference is the auxiliary head with 10 outputs:
  attack m_bu…m_sp = exp(ax_c[:5] + F_{player's team}·ax_g[:5] + v·ax_w[:5]), defence m_hb…m_ds = exp(ax_c[5:] + F_{opponent}·ax_g[5:] + v·ax_w[5:]) (the same formula as train_points_def.aux_logmu, no minutes offset = per 90 minutes).
  mp_* = the value without the team terms (F = 0). The seeds are averaged on the points scale (exp). CPU only: CUDA_VISIBLE_DEVICES="" nice -n 19 python make_pred.py
"""
import repo_paths as RP
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, f"{RP.REPO}/pipe/model")
from mcommon import OUT
import inputs, data, labels
import train_points_def as TP
from nets import seg_sum, seg_softmax

ROOT = f"{RP.DATA}/pipe/model/points_v3/root"; TEN = f"{RP.DATA}/pipe/tensor_v3_prov1119"; HERE = Path(f"{RP.DATA}/pipe/player_phase_points/pred_auxd"); HERE.mkdir(parents=True, exist_ok=True); PHS = labels.PHS; SEAS = {"A": 2025, "B": 2026}; SEEDS = range(5); PH10 = list(PHS) + ["hb", "mb", "lb", "dt", "ds"]


def tokens(net, Xg):
    """Match tokens e = menc(X) [N + 1, h] of all player-match rows (the last one = the zero row for players without history). Chunks of 4096 rows (eval mode, so the values do not depend on the chunk size)."""
    out = []
    for c0 in range(0, len(Xg), 4096): out.append(net.enc.menc(Xg[c0:c0 + 4096]))
    return torch.cat(out)


def pool(enc, E, b):
    """History pooling as in Encoder.forward (train_npxg.Encoder), with the tokens taken from E. → player vectors [targets, h]"""
    tok = E[b["rows"]]; dt, seg, n = b["dt"], b["seg"], b["n_tgt"]; w = torch.exp(-enc.lam * dt); w = w / seg_sum(w, seg, n).clamp(min=1e-6)[seg]
    sc = seg_softmax(enc.att(tok + enc.dt(torch.log1p(dt).unsqueeze(-1))).squeeze(-1), seg, n); return seg_sum((w + sc).unsqueeze(-1) * tok, seg, n)


def build(te):
    """The same data as train_points.main (same split, standardization, samples and team terms). The target Y is set to 0 (not used for inference)."""
    run = OUT / "points_v3_auxd" / f"{te}_aux"; sp = json.load(open(run / "splits.json")); PI = inputs.load_input("tensor", ROOT, TEN); Pts = TP.load_points(ROOT, "points_clear"); excl = labels.read_match_list(f"{ROOT}/exclude_v3.csv"); G, L, fit_m, val_m, te_m, _ = TP.team_matches(ROOT, te, excl, PI, Pts)
    assert [int(x) for x in fit_m] == sp["fit"] and [int(x) for x in val_m] == sp["val"] and [int(x) for x in te_m] == sp["test"], "경기 분할이 실행과 다르다"; ms = fit_m + val_m + te_m; mi = {x: i for i, x in enumerate(ms)}; ix = lambda v: np.array([mi[x] for x in v])  # noqa: E731
    keys = [(x, int(G.loc[x, t])) for x in ms for t in ("home_team_id", "away_team_id")]; T = TP.load_team_terms(ROOT, "team_terms_points_clear", "pp_", "pc_", True); Fr = TP.team_feats(T, keys).reshape(len(ms), 2, 5, 4); sc = TP.Scaler(Fr[ix(fit_m)].reshape(-1, 5, 4)); Fz = sc(Fr.reshape(-1, 5, 4)).reshape(len(ms), 2, 5, 4)
    rows_fit = np.flatnonzero(PI.meta.match_id.isin(fit_m).to_numpy()); s1 = np.zeros(PI.X.shape[1]); s2 = np.zeros(PI.X.shape[1])
    for c0 in range(0, len(rows_fit), 4096): B_ = PI.X[rows_fit[c0:c0 + 4096]].astype(np.float64); s1 += B_.sum(0); s2 += (B_ ** 2).sum(0)
    mu = s1 / len(rows_fit); sd = np.sqrt(np.maximum(s2 / len(rows_fit) - mu ** 2, 0.0)).clip(1e-6); mu[PI.rawcols] = 0.0; sd[PI.rawcols] = 1.0; mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32); Xs = np.empty((len(PI.X) + 1, PI.X.shape[1]), np.float32); Xs[-1] = 0.0
    for c0 in range(0, len(PI.X), 4096): c1 = min(c0 + 4096, len(PI.X)); Xs[c0:c1] = np.clip((PI.X[c0:c1] - mu32) / sd32, -5, 5)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); Xg = torch.as_tensor(Xs).to(dev); del Xs; S = TP.build(ms, G, L, PI, data.player_rows(PI)); D = TP.Data(S, np.zeros((len(ms), 2, 5)), np.ascontiguousarray(Fz[..., [0, 1, 2, 3]]), len(PI.X), dev)
    return run, PI, G, Xg, D, ix(te_m), ms, te_m, dev, S


def main():
    torch.set_num_threads(4); checks = {}
    for te in ("A", "B"):
        run, PI, G, Xg, D, I_te, ms, te_m, dev, S = build(te); n_hist = TP.assert_history(S, ms, PI)                                      # (1) history row date < match date, 0 violations (stops otherwise); every match, test matches included
        LG = pd.read_parquet(f"{ROOT}/labels/lineups.parquet", columns=["match_id", "player_id", "is_gk"]); LG = LG[LG.match_id.isin(set(te_m))]; GK = set(zip(LG.match_id[LG.is_gk.astype(bool)].astype(int), LG.player_id[LG.is_gk.astype(bool)].astype(int))); date = pd.read_parquet(f"{ROOT}/labels/games.parquet", columns=["match_id", "date"]).set_index("match_id").date
        rows_meta = []                                                                                                   # (match, player, team, minutes) in sample order (the same for every seed)
        for i in I_te:
            e = S[i]; m = ms[i]
            for j in range(len(e["pid"])): rows_meta.append((int(m), int(e["pid"][j]), int(G.loc[m, "home_team_id"]) if e["side"][j] == 0 else int(G.loc[m, "away_team_id"]), float(e["mins"][j])))
        Mt = pd.DataFrame(rows_meta, columns=["match_id", "player_id", "team_id", "minutes"]); Ml = {s: [] for s in SEEDS}; Mp = {s: [] for s in SEEDS}
        for s in SEEDS:
            sd = torch.load(run / f"seed{s}.pt", map_location=dev); net = TP.PointsNet(PI, 16, 0.2, nf=4, aux=True).to(dev); net.load_state_dict(sd, strict=True); net.eval()
            with torch.no_grad():
                E = tokens(net, Xg); chk = 0.0
                for k in range(0, len(I_te), 16):
                    bb, _ = D.batch(I_te[k:k + 16]); v = pool(net.enc, E, bb)
                    if k == 0: net.scores(Xg, bb); chk = float((v - net._v).abs().max())                                  # difference from the direct computation (scores), first batch
                    ga, gd = bb["F"][bb["gi"]], bb["F"][bb["gi"] ^ 1]; lr = torch.cat([net.ax_c[:5] + (ga * net.ax_g[:5]).sum(-1) + v @ net.ax_w[:5].t(), net.ax_c[5:] + (gd * net.ax_g[5:]).sum(-1) + v @ net.ax_w[5:].t()], 1); lp = net.ax_c + v @ net.ax_w.t(); Ml[s].append(torch.exp(lr).cpu().numpy())
                    if k == 0: z = net.aux_logmu({**bb, "ax_off": torch.zeros(len(v), device=v.device)}); checks.setdefault(f"auxlogmu_check_{SEAS[te]}", []).append(float((z - lr).abs().max()))   # same as the formula of the training code? (first batch)
                    Mp[s].append(torch.exp(lp).cpu().numpy())
                checks.setdefault(f"token_check_{SEAS[te]}", []).append(chk)
            Ml[s] = np.concatenate(Ml[s]).astype(np.float64); Mp[s] = np.concatenate(Mp[s]).astype(np.float64); assert len(Ml[s]) == len(Mt)
        m_sc = np.mean([Ml[s] for s in SEEDS], 0); mp_sc = np.mean([Mp[s] for s in SEEDS], 0)                                # seed mean = mean on the points scale (exp)
        keep = (Mt.minutes > 0) & ~pd.Series([(a, b) in GK for a, b in zip(Mt.match_id, Mt.player_id)], index=Mt.index)
        out = Mt[keep].copy(); out["date"] = out.match_id.map(date); out["season"] = SEAS[te]
        for k, p in enumerate(PH10): out[f"m_{p}"] = m_sc[keep.to_numpy(), k]
        for k, p in enumerate(PH10): out[f"mp_{p}"] = mp_sc[keep.to_numpy(), k]
        out = out[["match_id", "player_id", "team_id", "season", "date", "minutes"] + [f"m_{p}" for p in PH10] + [f"mp_{p}" for p in PH10]]; out.to_parquet(HERE / f"{SEAS[te]}.parquet", index=False)
        # player-season summary: minutes-weighted season mean (per-90 values), minutes played, number of matches; outfield players with at least 900 minutes
        def season_tab(val):                                                                                              # val: (rows, columns of the 10 phases) → table of minutes-weighted means
            d = out[["player_id", "minutes"]].copy(); cols = [f"m_{p}" for p in PH10] + [f"mp_{p}" for p in PH10]; d[cols] = val; w = d.minutes.to_numpy()[:, None]; g = pd.DataFrame({"player_id": d.player_id, **{c: d[c].to_numpy() * w[:, 0] for c in cols}, "w": w[:, 0], "n": 1}).groupby("player_id").sum(); t = g[cols].div(g.w, axis=0); t["minutes"] = g.w; t["n_matches"] = g.n; return t
        tab = season_tab(out[[f"m_{p}" for p in PH10] + [f"mp_{p}" for p in PH10]].to_numpy()); tab = tab[tab.minutes >= 900].reset_index(); tab = tab[["player_id", "minutes", "n_matches"] + [f"m_{p}" for p in PH10] + [f"mp_{p}" for p in PH10]].sort_values("player_id"); tab.to_csv(HERE / f"season_{SEAS[te]}.csv", index=False)
        # check (3): correlation of the sum of the players' expected points in a team-match (times minutes/90, outfield players) with the team's expected points (model_pre, the pre-match prediction of Table 3), for reference
        Pm = pd.read_parquet(run / "pred_test.parquet", columns=["match_id", "team_id", "ph", "model_pre"]); o2 = out.copy(); o2["E"] = o2.minutes / 90.0; tot = {}
        for k, p in enumerate(PHS): tot[p] = o2.assign(v=o2[f"m_{p}"] * o2.E).groupby(["match_id", "team_id"]).v.sum()
        tt = pd.DataFrame(tot); pv = Pm.pivot_table(index=["match_id", "team_id"], columns="ph", values="model_pre"); pv.columns = PHS; jj = tt.join(pv, lsuffix="_sum", rsuffix="_team"); cor = {p: float(np.corrcoef(jj[f"{p}_sum"], jj[f"{p}_team"])[0, 1]) for p in PHS}; ratio = {p: float(jj[f"{p}_sum"].sum() / jj[f"{p}_team"].sum()) for p in PHS}
        # variation across seeds: mean Spearman correlation over seed pairs of the player-season values (team terms included, at least 900 minutes)
        from scipy.stats import spearmanr
        per_s = []
        for s in SEEDS:
            t_s = season_tab(np.concatenate([Ml[s][keep.to_numpy()], Mp[s][keep.to_numpy()]], 1)); t_s = t_s[t_s.minutes >= 900]; per_s.append(t_s[[f"m_{p}" for p in PH10]])
        idx = per_s[0].index; sp_ = [[spearmanr(per_s[a].loc[idx, f"m_{p}"], per_s[b].loc[idx, f"m_{p}"]).statistic for p in PH10] for a in range(5) for b in range(a + 1, 5)]; stab = np.mean(sp_, 0)
        checks[SEAS[te]] = dict(n_rows=int(len(out)), n_matches=int(out.match_id.nunique()), n_players_summary=int(len(tab)), history_rows_checked=int(n_hist), history_violations=0, test_truth_used=False, corr_sum_vs_team={p: round(c, 3) for p, c in cor.items()}, ratio_sum_vs_team={p: round(c, 3) for p, c in ratio.items()}, seed_spearman_mean={p: round(float(x), 3) for p, x in zip(PH10, stab)}, seed_spearman_overall=round(float(np.mean(stab)), 3), m_mean={p: round(float(out[f'm_{p}'].mean()), 3) for p in PH10})
        print(f"{SEAS[te]}: 행 {len(out):,} · 선수-시즌 {len(tab)}명 · 이력 날짜 위반 0건({n_hist:,}행) · 합 대 팀 점수 상관 {checks[SEAS[te]]['corr_sum_vs_team']} · 시드 스피어만 평균 {checks[SEAS[te]]['seed_spearman_mean']}", flush=True)
        del Xg, D, PI; torch.cuda.empty_cache()
    (HERE / "pred_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1)); print("→", HERE / "pred_checks.json")


if __name__ == "__main__":
    main()
