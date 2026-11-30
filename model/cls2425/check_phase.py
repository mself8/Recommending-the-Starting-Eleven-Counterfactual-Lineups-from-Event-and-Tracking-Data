"""Check the retrained phase classifier. (1) 22 check matches of 2026 (not used for training): new model and the original model. (2) Training matches: cross-fitted predictions of the new model. (3) 139 labelled matches of 2025: new model (cross-fitted) vs the original model (trained on the 2024 labels only).
python check_phase.py"""
import repo_paths as RP
import json
import ssac_env  # noqa: F401
import pandas as pd
import eval_v4 as ev, label_v4 as lv, learn_v4 as l4, phase_eval as pe, sc_truth as st

WMD = f"{RP.UPSTREAM}/t2425_phase/phase_v4/model"; O = ssac_env.OUT + "/tracking"
PRM = json.load(open(f"{O}/phase_v3/params_v3.json")); bias = json.load(open(f"{O}/phase_v4/cv/f3h/bias_ppavg.json"))["bias"]
A_, H = st.good_games(); seas = A_.groupby("gid").season.first().to_dict(); g25 = sorted(g for g, h in H.items() if h == "A" and seas[g] == 2025); g24 = sorted(g for g, h in H.items() if h == "A" and seas[g] == 2024)
rows = []; rows8 = []


class Raw:
    """Evaluation function that returns the raw labels (including chaotic, direct, set play and quick break), not only the 4 classes."""
    def __init__(self, md=None): self.md = md; self._lb = None
    def __call__(self, gid, F, P, S):
        if self._lb is None: self._lb = lv.Labeler(self.md) if self.md else lv.Labeler()
        r = self._lb.label(F, P, pd.read_parquet(f"{O}/phase_v4/cache/{gid}_org.parquet")); return r["lab_raw"], r["team"], r["inplay"]


def add8(name, fn, half, gids=None, allow_b=False):
    r = ev.evaluate(fn, half, True, workers=20, allow_b=allow_b, note=name + " (8종)", gids=gids); rows8.append(dict(평가=name, **{k: round(float(v), 3) for k, v in r["8"].items()})); print(name, {k: round(float(v), 3) for k, v in r["8"].items()}, flush=True)
def add(name, fn, half, gids=None, allow_b=False):
    r = ev.evaluate(fn, half, True, workers=20, allow_b=allow_b, note=name, gids=gids); a = r["A"]; print(ev.fmt(r, name), flush=True)
    rows.append(dict(평가=name, 경기=len(gids) if gids is not None else sum(1 for h in H.values() if h == half), build_up=round(a["build_up"], 3), create=round(a["create"], 3), finish=round(a["finish"], 3), transition=round(a["transition"], 3), macro=round(a["macro"], 3), 팀일치=round(r["same_team"], 3)))
add("2026 확인 · 새 모델(2024+2025 라벨)", lv.EvalFn(), "B", allow_b=True)
add("2026 확인 · ORIG 모델(2024 라벨)", lv.EvalFn(md=WMD), "B", allow_b=True)
oof = l4.Pred("f3h", "ppavg", bias, prm=PRM)
add("학습 경기 교차 적합 · 새 모델", oof, "A")
add("2025 라벨 경기 · 새 모델 교차 적합", oof, "A", gids=g25)
add("2025 라벨 경기 · ORIG 모델", lv.EvalFn(md=WMD), "A", gids=g25)
add("2024 라벨 경기 · 새 모델 교차 적합", oof, "A", gids=g24)
add8("2026 확인 · 새 모델", Raw(), "B", allow_b=True); add8("2026 확인 · ORIG 모델", Raw(WMD), "B", allow_b=True); add8("2025 라벨 경기 · ORIG 모델", Raw(WMD), "A", gids=g25)
pd.DataFrame(rows8).to_csv(f"{RP.DATA}/cls2425/check_phase8.csv", index=False)
D = pd.DataFrame(rows); D.to_csv(f"{RP.DATA}/cls2425/check_phase.csv", index=False); pd.set_option("display.width", 220); print(D.to_string(index=False))
