"""Summary of a tensor_v3 run -> Markdown report (--doc; by default named after the run folder). The last step of run_v3.sh.
python report_v3.py [--dir <run dir>] [--doc <document>]
  --dir defaults to <DATA_ROOT>/pipe/model/points_v3 (the provisional run); the final run is points_final
Report format
  · names: 2025 season (= test A, trained on the 2024 season) · 2026 season (= test B, trained on the 2024–25 seasons). The training range is stated only in the settings.
    Run folder names (A_full etc.) are internal
  · every R² table has the simple two-season mean. Tables with phase columns get a mean table of the same form as the two season tables
  · differences and 95% intervals are also based on the mean: per season, match clusters are resampled separately, and the two season values are averaged
    in each replicate (B = 1000, seed 0)
  · the summary at the top is based on the mean
Run folder: <dir>/{A,B}_{full,home,notrk}/, table2/, root/, notes.md
"""
import repo_paths as RP_
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcommon import OUT, PH5
import report_points as RP
from subset_eval import changed_starters
import labels

O = OUT / "points_v3"; RP.D0 = O; B = 1000; HIG = O / "table2"; TACT = EXTRA = NOTES = TITLE = REMAKE = HIG_GRID = ""
ST = ("A", "B"); SE = {"A": "2025 시즌", "B": "2026 시즌"}; TRN = {"A": "2024 시즌", "B": "2024–25 시즌"}
SUBS = ("전체", "바뀐 선발 ≥ 3", "바뀐 선발 ≥ 5")
T2 = (("home", "홈 절편만"), ("vaepsum", "과거 VAEP 합"), ("mins", "과거 출전 시간 합"), ("rapm", "RAPM"), ("linear_notrk", "선형 모형(트래킹 행 21개 제외, 페이즈 구분은 유지)"), ("linear", "선형 모형"))
PM, PMN = "제안 모형", "제안 모형(트래킹 행 21개 제외, 페이즈 구분은 유지)"
REF_B2, REF_PITCH = "참고: 경기 조건 + 팀 기록(B2, 선수 없음)", "참고: 제안 모형, 사후(실제 출전 선수·출전 시간 가중)"
ABL = (("제안 모형(경기 조건 + 팀 기록 + 선수)", "full", "model_pre"), ("선수 항 제외(경기 조건 + 팀 기록) = B2", "full", "B2"), ("팀 기록·Elo 제외(홈 + 선수)", "home", "model_pre"),
       ("상호작용 제외(집합 블록 없음 = 1단계 모형)", "full", "stage1_pre"), ("트래킹 행 21개 제외(페이즈 구분은 유지)", "notrk", "model_pre"))
PCOLS = [f"R² {p}" for p in PH5] + ["R² 팀 총점 T", "R² 점수 차 D"]


def load(tag):
    f = O / tag / "pred_test.parquet"
    if not f.exists(): return None
    P = pd.read_parquet(f); cols = [c for c in RP.BASES + RP.MODELS if c in P]; mid, tid, y, preds = RP.wide(P, cols)
    return dict(mid=mid, tid=tid, y=y, preds=preds, R=json.load(open(O / tag / "result.json")), root=(O / tag / "root.txt").read_text().strip())


def same(a, b): return a is not None and b is not None and (a["mid"] == b["mid"]).all() and (a["tid"] == b["tid"]).all() and np.allclose(a["y"], b["y"])


def r2D(yD, p, rs): return RP.r2(yD[rs], p[rs])


def f3(v): return "–" if v is None or not np.isfinite(v) else f"{v:.3f}"


def season(te):
    """Data of one season: target D, D predictions per model (table-2 baselines, HIGFormer, proposed model, reference rows), subset rows, runs."""
    F, N, H = load(f"{te}_full"), load(f"{te}_notrk"), load(f"{te}_home")
    if F is None: return None
    n = len(F["mid"]); rows = np.arange(n); yT = F["y"].sum(1); yD = yT - yT[rows ^ 1]; key = pd.MultiIndex.from_arrays([F["mid"], F["tid"]])
    Dof = lambda d, c: d["preds"][c].sum(1) - d["preds"][c].sum(1)[rows ^ 1]  # noqa: E731
    P, note = {}, []
    f2 = O / "table2" / f"{te}_pred.parquet"
    if f2.exists():
        t2 = pd.read_parquet(f2).set_index(["match_id", "team_id"]).reindex(key); assert not t2.isna().any().any() and np.allclose(t2.y.to_numpy(), yD), "표 2 기준선 표본·정답이 본 모델과 다르다"
        for c, nm in T2: P[nm] = t2[c].to_numpy()
    else: note.append(f"{SE[te]}: 표 2 기준선(릿지·RAPM) 대기.")
    fh = HIG / f"{te}_higformer.parquet"
    if fh.exists():
        h = pd.read_parquet(fh).set_index(["match_id", "team_id"]).reindex(key); assert not h.isna().any().any() and np.allclose(h.y.to_numpy(), yD), "HIGFormer 표본·정답이 본 모델과 다르다"
        P["HIGFormer"] = h.higformer.to_numpy()
    else: note.append(f"{SE[te]}: HIGFormer 대기.")
    if same(N, F): P[PMN] = Dof(N, "model_pre")
    elif N is not None: note.append(f"{SE[te]}: 트래킹 행 21개 제외 실행의 표본이 본 모델과 달라 넣지 않았다.")
    P[PM] = Dof(F, "model_pre"); P[REF_B2] = Dof(F, "B2"); P[REF_PITCH] = Dof(F, "model_pitch")
    k = changed_starters(F["root"]).reindex(key).to_numpy()
    subs = {"전체": rows, "바뀐 선발 ≥ 3": np.flatnonzero(np.nan_to_num(k, nan=-1) >= 3), "바뀐 선발 ≥ 5": np.flatnonzero(np.nan_to_num(k, nan=-1) >= 5)}
    runs = {"full": F, "home": H if same(H, F) else None, "notrk": N if same(N, F) else None}
    return dict(te=te, F=F, N=N, H=H, runs=runs, n=n, yD=yD, P=P, subs=subs, note=note)


def boot_D(SS, a, b, sub, rng):
    """95% interval of the two-season mean ΔR²_D = mean_s[R²_D(a) − R²_D(b)]. Per season, the subset rows are resampled by match cluster separately,
    and the two season values are averaged in each replicate."""
    prep = []
    for d in SS:
        rs = d["subs"][sub]; ms = np.unique(rs // 2); pos = {j: rs[(rs // 2) == j] for j in ms}; prep.append((d["yD"], d["P"][a], d["P"][b], ms, pos))
    out = np.empty(B)
    for i in range(B):
        v = []
        for yD, pa, pb, ms, pos in prep:
            r = np.concatenate([pos[j] for j in ms[rng.integers(0, len(ms), len(ms))]]); v.append(r2D(yD, pa, r) - r2D(yD, pb, r))
        out[i] = np.mean(v)
    return np.percentile(out, [2.5, 97.5])


def boot_scores(SS, PR, a, b, rng):
    """95% interval of the two-season mean Δ (8 metrics: R² of the 5 phases, T and D; deviance reduction). Per season, matches are resampled separately
    (both perspectives together), and the two season values are averaged in each replicate."""
    prep = [(d["F"]["y"], PR[d["te"]][a], PR[d["te"]][b], d["n"] // 2) for d in SS]; out = np.empty((B, 8))
    for i in range(B):
        v = []
        for y, pa, pb, nm in prep:
            ms = rng.integers(0, nm, nm); rows = np.stack([2 * ms, 2 * ms + 1], 1).ravel()
            sa, sb = RP.scores(y, pa, rows), RP.scores(y, pb, rows); dd = sa - sb; dd[7] = (sb[7] - sa[7]) / sb[7]; v.append(dd)
        out[i] = np.mean(v, 0)
    return np.percentile(out, [2.5, 97.5], 0).T


def dtable(SS, sub, rng, keep):
    """Table with D only (table 2 and the subsets): two season columns + two-season mean + proposed model − this model (mean) [95% interval]."""
    names = [nm for nm in SS[0]["P"] if all(nm in d["P"] for d in SS)]
    o = ["| 모형 | " + " | ".join(SE[d["te"]] for d in SS) + " | 두 시즌 평균 | 제안 모형 − 이 모형, 두 시즌 평균 [95% 구간] |", "|---|" + "---|" * (len(SS) + 2)]
    for nm in names:
        v = [r2D(d["yD"], d["P"][nm], d["subs"][sub]) for d in SS]; keep[(sub, nm)] = dict(v=v, avg=float(np.mean(v)))
        if nm == PM: dd = "–"
        else:
            dv = float(np.mean([r2D(d["yD"], d["P"][PM], d["subs"][sub]) - r2D(d["yD"], d["P"][nm], d["subs"][sub]) for d in SS])); lo, hi = boot_D(SS, PM, nm, sub, rng)
            keep[(sub, nm)].update(d=dv, lo=float(lo), hi=float(hi)); dd = f"{dv:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        o.append(f"| {nm} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {np.mean(v):.3f} | {dd} |")
    return o


def ptable(rows_by, names):
    """One table with phase columns: rows_by[name] = 7 values (5 phases, T, D; '–' for nan)."""
    o = ["| 모형 | " + " | ".join(PCOLS) + " |", "|---|" + "---|" * len(PCOLS)]
    for nm in names:
        if nm in rows_by: o.append(f"| {nm} | " + " | ".join(f3(x) for x in rows_by[nm]) + " |")
    return o


def phase_rows(d):
    """Form of manuscript tables D1 and D4: the table-2 baselines and HIGFormer have '–' for the phases and D only;
    the proposed model (without tracking) and the proposed model have per-phase values."""
    rows = np.arange(d["n"]); out = {}
    for nm in d["P"]:
        if nm in (PM, PMN) or nm.startswith("참고"): continue
        out[nm] = [np.nan] * 6 + [r2D(d["yD"], d["P"][nm], rows)]
    for nm, x in ((PMN, d["runs"]["notrk"]), (PM, d["F"])):
        if x is not None: out[nm] = list(RP.scores(x["y"], x["preds"]["model_pre"], rows)[:7])
    return out


def flags(SS):
    """Runs that barely trained: best stage-1 epoch ≤ 2 at the chosen learning rate; HIGFormer stages whose validation MSE fell by less than 3%
    or that have seeds with best epoch ≤ 2."""
    out = []
    for d in SS:
        for tag, x in d["runs"].items():
            if x is not None and x["R"]["ep1"] <= 2:
                g = " · ".join(f"{q['lr']:g}: ep {q['ep1']}" for q in x["R"]["lr_grid"])
                out.append(f"{SE[d['te']]} `{d['te']}_{tag}`: 1단계 최선 에폭 {x['R']['ep1']}(학습률별 최선 에폭 {g}), 시작점({x['R'].get('matched_baseline', 'B2')})에서 거의 움직이지 않았다")
        hj = HIG / f"{d['te']}_higformer.json"
        if hj.exists():
            L = pd.DataFrame(json.load(open(hj))["trainlog"])
            for (st, ex), g in L.groupby(["stage", "expert"], sort=False):
                if g.val_best.mean() > 0.97 * g.val_first.mean() or (g.ep_best <= 2).any():
                    out.append(f"{SE[d['te']]} HIGFormer {st}단계 {ex}: 검증 MSE {g.val_first.mean():.3f} → {g.val_best.mean():.3f}, 최선 에폭 2 이하 시드 {int((g.ep_best <= 2).sum())}개")
    return out


def details(d):
    """Baseline choices, HIGFormer settings and training logs of one season."""
    te = d["te"]; o = [f"### {SE[te]}", ""]
    ch = O / "table2" / f"{te}_choice.json"
    if ch.exists():
        c = json.load(open(ch)); o += ["기준선 선택값(검증 = 학습 경기 날짜순 마지막 20%, 정해진 값으로 학습 경기 전체에 다시 적합):", ""]
        for nm, kk in (("과거 VAEP 합", "vaepsum"), ("과거 출전 시간 합", "mins"), ("선형 모형(트래킹 행 21개 제외, 페이즈 구분은 유지)", "linear_notrk"), ("선형 모형", "linear")):
            if kk in c: o.append(f"- {nm}: 릿지 α = {c[kk]['alpha']:g}, 검증 R² {c[kk]['val_r2']:+.4f}" + (f", 입력 {c[kk]['n_inputs']:,}열 → PCA 20" if "n_inputs" in c[kk] else ""))
        if "rapm" in c: o.append(f"- RAPM: λ = {c['rapm']['lam']}, 감쇠 {'없음' if c['rapm']['hl'] in (None, 'None') else str(c['rapm']['hl']) + '일 반감기'}, 검증 R² {c['rapm']['val_r2']:+.4f}(날짜마다 다시 적합), 평점 선수 {c['rapm']['n_players']:,}명, 평가 동안 고정")
    hj = HIG / f"{te}_higformer.json"
    if hj.exists():
        J = json.load(open(hj)); L = pd.DataFrame(J["trainlog"]); hp = J.get("hp")
        if hp:                                                             # values chosen on our validation segment with the same procedure and grid as the earlier pipeline
            gsrc = hj                                                         # for a version retrained with the chosen values without the grid, read the grid from the run that chose them (--hig-grid-dir)
            if not J.get("grid") and HIG_GRID: gsrc = Path(HIG_GRID) / f"{te}_higformer.json"; J["grid"] = json.load(open(gsrc))["grid"]
            g = pd.DataFrame(J["grid"]).sort_values("val_r2", ascending=False)
            o += ["", f"HIGFormer 설정: ORIG와 같은 절차·같은 격자(PAT1 {{8, 12, 16}} × LR2 {{3e-4, 1e-3, 3e-3}} × WD2 {{1e-3, 1e-2, 1e-1}} × DROP2 {{0.1, 0.3, 0.5}}, {len(g)}개, 시드 2개 평균 검증 R², 홈 관점)를 "
                  f"이 시즌의 검증 구간(학습 경기 날짜순 뒤 20%)에서 돌려 고른 값은 PAT1 {hp['PAT1']} · LR2 {hp['LR2']:g} · WD2 {hp['WD2']:g} · DROP2 {hp['DROP2']:g}(검증 R² {J['hp_val_r2']:+.4f})다. "
                  f"ORIG 논문 실행값은 PAT1 8 · LR2 3e-4 · WD2 1e-3 · DROP2 0.3이다. 격자 전체는 `{gsrc}`의 grid에 있다. 검증 R² 상위 5개:", "",
                  "| PAT1 | LR2 | WD2 | DROP2 | 검증 R² |", "|---|---|---|---|---|", *[f"| {r.PAT1} | {r.LR2:g} | {r.WD2:g} | {r.DROP2:g} | {r.val_r2:+.4f} |" for r in g.head(5).itertuples()]]
            setting = f"1단계 학습률 1e-3·인내 {hp['PAT1']}·최대 60에폭, 2단계 학습률 {hp['LR2']:g}·가중치 감쇠 {hp['WD2']:g}·드롭아웃 {hp['DROP2']:g}·인내 10·최대 100에폭"
        else: setting = "격자 없이 ORIG 코드 기본값: 1단계 학습률 1e-3·인내 12·최대 60에폭, 2단계 학습률 1e-3·가중치 감쇠 1e-2·드롭아웃 0.3·인내 10·최대 100에폭(ORIG 논문 실행값과 다름)"
        o += ["", f"HIGFormer 학습 기록({setting}; 검증 MSE는 표준화한 D 단위):", "",
              "| 단계 | 전문가 | 최선 에폭(돈 에폭), 시드 0–4 | 검증 MSE 첫 에폭 → 최선, 시드 평균 |", "|---|---|---|---|"]
        for (st, ex), g in L.groupby(["stage", "expert"], sort=False):
            o.append(f"| {st} | {ex} | " + ", ".join(f"{a}({b})" for a, b in zip(g.ep_best, g.ep_run)) + f" | {g.val_first.mean():.4f} → {g.val_best.mean():.4f} |")
    o.append(""); return o


def main(DOC):
    SS = [d for d in (season(te) for te in ST) if d is not None]
    mf = Path(SS[0]["F"]["R"]["tensor_dir"]) / "2025" / "manifest.json" if SS else None; M = json.load(open(mf)) if mf and mf.exists() else {}
    stale = bool(SS) and mf.exists() and mf.stat().st_mtime > (O / "A_full" / "result.json").stat().st_mtime      # was the tensor rewritten at the same path after the run?
    ex = set(pd.read_csv(O / "root" / "exclude_v3.csv").match_id.astype(int)) if (O / "root" / "exclude_v3.csv").exists() else set()
    lab = os.path.realpath(O / "root" / "labels"); lab_ex = labels.read_match_list(f"{lab}/exclude_lineup.csv") if os.path.exists(f"{lab}/exclude_lineup.csv") else set()
    shift = {219454, 219267, 219376, 219268, 219380} & ex; bad = sorted(ex - set(lab_ex) - shift)            # faulty matches = third argument of run_v3.sh
    tts = {json.load(open(O / t / "result.json"))["team_terms"] for t in (f"{x}_{y}" for x in ST for y in ("full", "home", "notrk")) if (O / t / "result.json").exists()}
    tt_drop = bool(tts) and all("team_terms_drop" in t for t in tts)                                          # did the runs use team records without the faulty matches?
    both = len(SS) == 2; keep = {}
    lg = O / "table2" / "A.log"; txt = lg.read_text() if lg.exists() else ""                                     # history definition of the last run that built the table-2 baselines (from its log)
    if txt.rfind("VAEP·출전 시간 이력:") > txt.rfind("VAEP 이력:"):
        T2NOTE = "과거 VAEP 합의 VAEP 값만 ORIG의 on-ball 파일 대신 `vaep_oof` 행동 VAEP 합이다(선수-경기 상관 1.000). 이력 행은 ORIG와 같다(행동이 있는 선수-경기)."
    else:
        T2NOTE = ("다만 과거 VAEP 합·출전 시간 합은 이력 행(명단의 모든 선수-경기, 출전 0분 벤치 행 포함)과 VAEP 출처(`vaep_oof` 행동 VAEP 합, ORIG는 on-ball 파일)가 ORIG와 다르다"
                  "(ORIG 정의로 바꿔도 R² 차는 ±0.003 안).")
    # ── table 2 (D) and subsets ──
    t2 = ["## 표 2: 점수 차 D의 표본 외 R²(전체 · 바뀐 선발 부분집합)", "",
          "기준선은 ORIG 코드를 복사해 정답을 D로 바꿨다(`table2_points.py`, `higformer_points.py`). " + T2NOTE + " 선형 모형은 원고의 정의(11명 입력 합, 팀 기록 없음)다. "
          "기준선 이력은 본 모델과 같은 범위(입력 텐서의 경기, 대상 경기 전날까지)다. 바뀐 선발 = 같은 시즌 직전 경기 대비 새 선발 수(D는 그 팀 관점).", ""]
    if both:
        for sub in SUBS:
            t2 += [f"### {sub}", "", "- 팀-경기: " + " · ".join(f"{SE[d['te']]} {len(d['subs'][sub])}개" for d in SS), ""] + dtable(SS, sub, np.random.default_rng(0), keep) + [""]
    else: t2 += ["두 시즌이 모두 있어야 평균을 낸다(대기).", ""]
    # ── per-phase R² (manuscript tables D1 and D4) ──
    ph = ["## 페이즈별 R²(원고 표 D1·D4)", "", "기준선 행의 페이즈 열은 '–'다. 시즌 표 둘과 같은 꼴의 두 시즌 평균 표를 낸다.", ""]
    PRW = {d["te"]: phase_rows(d) for d in SS}; order = list(dict.fromkeys(nm for d in SS for nm in PRW[d["te"]]))
    for d in SS: ph += [f"### {SE[d['te']]}", ""] + ptable(PRW[d["te"]], order) + [""]
    if both:
        avg = {nm: list(np.mean([PRW[d["te"]][nm] for d in SS], 0)) for nm in order if all(nm in PRW[d["te"]] for d in SS)}
        ph += ["### 두 시즌 평균", ""] + ptable(avg, order) + [""]
    # ── ablation (manuscript tables D2 and D5) ──
    ab = ["## 절제(원고 표 D2·D5)", "", "'팀 기록·Elo 제외(홈 + 선수)'는 선수 + 홈 판이다(Elo 차도 뺌).", ""]
    PR = {d["te"]: {nm: d["runs"][r]["preds"][c] for nm, r, c in ABL if d["runs"][r] is not None} for d in SS}
    anames = [nm for nm, _, _ in ABL if all(nm in PR[d["te"]] for d in SS)]; base = ABL[0][0]
    SC = {d["te"]: {nm: RP.scores(d["F"]["y"], PR[d["te"]][nm], np.arange(d["n"])) for nm in PR[d["te"]]} for d in SS}
    for d in SS:
        ab += [f"### {SE[d['te']]}", "", "| 모형 | " + " | ".join(PCOLS) + " | 이탈도 |", "|---|" + "---|" * (len(PCOLS) + 1)]
        ab += [f"| {nm} | " + " | ".join(f"{v:.3f}" for v in SC[d["te"]][nm][:7]) + f" | {SC[d['te']][nm][7]:.4f} |" for nm, _, _ in ABL if nm in SC[d["te"]]]
        if not d["F"]["R"]["set_block_used"]: ab.append(f"\n- 이 시즌에서는 2단계(집합 블록)가 검증 이탈도를 낮추지 못해 쓰지 않았다(2단계 에폭 0). 그래서 '상호작용 제외'는 제안 모형과 같다.")
        ab.append("")
    if both:
        ab += ["### 두 시즌 평균", "", "| 모형 | " + " | ".join(PCOLS) + " | 이탈도 |", "|---|" + "---|" * (len(PCOLS) + 1)]
        ab += [f"| {nm} | " + " | ".join(f"{v:.3f}" for v in np.mean([SC[d['te']][nm] for d in SS], 0)[:7]) + f" | {np.mean([SC[d['te']][nm][7] for d in SS]):.4f} |" for nm in anames]
        ab += ["", "이 모형 − 제안 모형, 두 시즌 평균(음수 = 빼면 나빠짐)과 95% 구간. 이탈도 열은 시즌별 감소율의 평균(양수 = 이 모형의 이탈도가 더 낮음).", "",
               "| 모형 | " + " | ".join(f"Δ{c}" for c in PCOLS) + " | 이탈도 감소율 |", "|---|" + "---|" * (len(PCOLS) + 1)]
        rng = np.random.default_rng(0)
        for nm in [x for x in anames if x != base]:
            ci = boot_scores(SS, PR, nm, base, rng); dd = []
            for d in SS:
                sa, sb = SC[d["te"]][nm], SC[d["te"]][base]; x = sa - sb; x[7] = (sb[7] - sa[7]) / sb[7]; dd.append(x)
            dd = np.mean(dd, 0); keep[("abl", nm)] = dict(d=float(dd[6]), lo=float(ci[6][0]), hi=float(ci[6][1]), dev=float(dd[7]), dlo=float(ci[7][0]), dhi=float(ci[7][1]))
            ab.append(f"| {nm} | " + " | ".join((f"{dd[i] * 100:+.2f}% [{ci[i][0] * 100:+.2f}, {ci[i][1] * 100:+.2f}]" if i == 7 else f"{dd[i]:+.3f} [{ci[i][0]:+.3f}, {ci[i][1]:+.3f}]") for i in range(8)) + " |")
        ab.append("")
    # ── summary (two-season mean) ──
    fl = flags(SS); sm = ["## 요약(두 시즌 평균)", ""]
    if both and ("전체", PM) in keep:
        k = lambda s, nm: keep.get((s, nm))  # noqa: E731
        pm = k("전체", PM); sm.append(f"- 제안 모형의 점수 차 D R²는 두 시즌 평균 {pm['avg']:.3f}이다(2025 시즌 {pm['v'][0]:.3f}, 2026 시즌 {pm['v'][1]:.3f}).")
        orig = [nm for nm in [x for _, x in T2] + ["HIGFormer"] if k("전체", nm)]
        if orig:
            bb = max(orig, key=lambda nm: k("전체", nm)["avg"]); x = k("전체", bb)
            sm.append(f"- ORIG 표 1 기준선 가운데 평균이 가장 높은 것은 {bb}({x['avg']:.3f})이다. 제안 모형 − {bb} = {x['d']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}].")
            sm.append("- 기준선별 평균: " + " · ".join(f"{nm} {k('전체', nm)['avg']:.3f}" for nm in orig) + ".")
        if k("전체", REF_B2):
            x = k("전체", REF_B2); sm.append(f"- 선수 없이 경기 조건 + 팀 기록만 쓴 B2는 {x['avg']:.3f}이다. 제안 모형 − B2 = {x['d']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}](선수 항이 더하는 몫).")
        if k("전체", PMN):
            x = k("전체", PMN); sm.append(f"- 트래킹 행 21개를 뺀 제안 모형(페이즈 구분은 유지)은 {x['avg']:.3f}이다. 제안 모형 − 이 모형 = {x['d']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}].")
        ab_s = [f"{nm.split('(')[0]} {keep[('abl', nm)]['d']:+.3f} [{keep[('abl', nm)]['lo']:+.3f}, {keep[('abl', nm)]['hi']:+.3f}]" for nm, _, _ in ABL[2:] if ("abl", nm) in keep]
        if ab_s: sm.append("- 절제(이 모형 − 제안 모형, D의 R²): " + " · ".join(ab_s) + ".")
        if k("바뀐 선발 ≥ 5", PM) and k("바뀐 선발 ≥ 5", "선형 모형"):
            x, y5 = k("바뀐 선발 ≥ 5", "선형 모형"), k("바뀐 선발 ≥ 5", PM)
            sm.append(f"- 새 선발이 다섯 명 이상인 팀-경기: 제안 모형 {y5['avg']:.3f}, 선형 모형 {x['avg']:.3f}, 차 {x['d']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}].")
        if k("전체", REF_PITCH): sm.append(f"- 참고: 실제 출전 선수를 출전 시간으로 가중한 사후 모드의 D R²는 {k('전체', REF_PITCH)['avg']:.3f}이다.")
    else: sm.append("- 두 시즌이 모두 있어야 평균 요약을 낸다(대기).")
    if fl: sm += ["- 학습이 거의 안 된 판:", *[f"  - {x}" for x in fl]]
    sm += [f"- 구간은 모두 95%이고, 시즌마다 경기 군집으로 따로 재표집해 반복마다 두 시즌 값을 평균했다(B = {B}).", ""]
    # ── settings ──
    se = ["## 설정", ""] + (Path(EXTRA).read_text().strip().splitlines() if EXTRA else [])
    for d in SS:
        R = d["F"]["R"]; se.append(f"- {SE[d['te']]}: {TRN[d['te']]}으로 학습(적합 {R['n_fit']}경기 · 검증 {R['n_val']}경기, 검증 = 학습 경기 날짜순 뒤 20%)하고 {SE[d['te']]} {R['n_test']}경기(팀-경기 {2 * R['n_test']}개, 경기마다 두 팀 관점)로 평가한다.")
    if TACT:                                                               # folder where the run's tensor is now (if the original path was later overwritten by another version)
        Ma = json.load(open(Path(TACT) / "2025" / "manifest.json")); tpath = TACT
        tdesc = f"(실행 당시 경로 `{SS[0]['F']['R']['tensor_dir']}`, 행 표 서명 {Ma.get('rows_signature', '?')}, 상태: {Ma.get('status', '?')}, 만든 시각 {Ma.get('built', '?')})"
    else:
        tpath = SS[0]['F']['R']['tensor_dir'] if SS else '?'
        tdesc = (f"(이 경로는 실행 뒤에 다른 판으로 다시 쓰였다. 실행 당시 판은 메모 참고)" if stale else f"(행 표 서명 {M.get('rows_signature', '?')}, 상태: {M.get('status', '?')}, 만든 시각 {M.get('built', '?')})")
    se += [f"- 입력 텐서 `{tpath}`{tdesc}. 라벨 묶음 `{lab}`, 점수 `points_clear`, 팀 항 = 점수 기반 팀 기록(log) + Elo 차 + 홈.",
           "- 팀 기록 파일: " + ", ".join(f"`{t}`" for t in sorted(tts)) + ". 라벨 묶음 파일(`team_terms_points_clear`)은 결함 경기의 점수도 이후 경기 계산에 쓴 판이고, `team_terms_drop/`은 결함 경기를 이력에서 뺀 판이다(`team_terms_x.py`).",
           f"- 제외 {len(ex)}경기: 라벨 묶음 명단 이상 {len(lab_ex)}(정답에서만 뺌, 입력·팀 기록 이력에는 남음) + 결함 {len(bad)}({'·'.join(map(str, bad)) or '없음'}, {'이력과 정답에서 통째로 뺌' if tt_drop else '정답·입력에서 뺌, 팀 기록 이력에는 남음'}) + 좌표 밀림 K리그2 {len(shift)}(텐서에 원래 없음). 두 시즌 모두 같은 목록.",
           "- 학습 규칙: 학습률 {1e-4, 3e-4, 1e-3}를 검증 이탈도(경기 전 모드)로 고름, 인내 10·최대 60에폭, 2단계(집합 블록)는 검증 개선이 있을 때만, 시드 5개 평균. 선수 입력 표준화는 학습 경기 앞 80%.",
           "- 경기 전 모드 = 선발 11명(가중치 1), 사후 모드 = 실제 출전 선수(출전 시간 가중). 표의 '제안 모형'은 모두 경기 전 모드다.",
           "- 두 시즌 평균은 단순 평균이다. 차이의 95% 구간은 시즌마다 경기 군집으로 따로 재표집하고 반복마다 두 시즌 값을 평균해 구했다.",
           *[f"- {x}" for d in SS for x in d["note"]], ""]
    # ── per-season details (baseline choices, HIGFormer) and full tables per run ──
    de = ["## 기준선 선택값과 HIGFormer 설정·학습 기록", ""] + [x for d in SS for x in details(d)]
    ru = ["## 실행별 전체 표(시즌별: 학습률·에폭·검증 이탈도, B0·B0h·B1·B2 대비 구간, 바뀐 선발 부분집합)", ""]
    for te in ST:
        for tag, nm in (("full", "제안 모형"), ("home", "선수 + 홈"), ("notrk", "트래킹 행 21개 제외")):
            ru += [("#" + l) if l.startswith("## ") else l.replace("- 시험 ", "- 평가 ", 1) for l in RP.table(f"{te}_{tag}", f"{SE[te]} · {nm} (`{te}_{tag}`)")]
    if TACT:                                                               # if the run's tensor path now points to another version, annotate each line
        ru = [l.replace(f"텐서 `{t}`", f"텐서 `{t}`(실행 당시 경로, 지금은 {Path(TACT).name})") if l.startswith("- 평가 ") else l for l in ru for t in [l.split("텐서 `")[-1].split("`")[0] if "텐서 `" in l else ""]]
    nf = Path(NOTES) if NOTES else O / "notes.md"; no = ["## 메모와 결정", "", nf.read_text().strip(), ""] if nf.exists() else []
    head = [TITLE or (f"# 페이즈 점수 실행 결과: `{O.name}`" + (" (06시 잠정판)" if O.name == "points_v3" else "")), "",
            REMAKE or f"다시 만들기: `bash {RP_.REPO}/pipe/model/run_v3.sh [텐서] [라벨 묶음] [결함 경기] [출력 폴더]` → `{DOC.name}`. 실행 폴더 `{O}/`.", ""]
    DOC.write_text("\n".join(head + sm + se + t2 + ph + ab + de + ru + no) + "\n"); print(f"→ {DOC}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(O), help="실행 폴더(run_v3.sh 넷째 인자)"); ap.add_argument("--doc", default="", help="문서 경로(기본 plan/results_<폴더 이름>.md)")
    ap.add_argument("--hig-dir", default="", help="HIGFormer 예측·기록 폴더(기본 <dir>/table2)"); ap.add_argument("--tensor-actual", default="", help="실행 당시 텐서가 지금 있는 폴더")
    ap.add_argument("--settings-extra", default="", help="설정 절 맨 앞에 넣을 줄(마크다운 파일)"); ap.add_argument("--notes", default="", help="메모 파일(기본 <dir>/notes.md)"); ap.add_argument("--title", default=""); ap.add_argument("--remake", default="", help="'다시 만들기' 줄을 바꿔 쓸 문장"); ap.add_argument("--hig-grid-dir", default="", help="HIGFormer 격자 결과 폴더(--hig-dir 판에 격자가 없을 때)")
    aa = ap.parse_args(); O = Path(aa.dir); RP.D0 = O; HIG = Path(aa.hig_dir) if aa.hig_dir else O / "table2"; TACT, EXTRA, NOTES, TITLE, REMAKE, HIG_GRID = aa.tensor_actual, aa.settings_extra, aa.notes, aa.title, aa.remake, aa.hig_grid_dir
    DOC = Path(aa.doc) if aa.doc else (Path(f"{RP_.REPO}/plan") / f"results_{O.name}.md" if O.resolve().parent == OUT.resolve() else O / "results.md")
    main(DOC)
