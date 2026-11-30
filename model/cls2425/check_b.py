"""Compare the detected events with the SkillCorner labels (same matching as the evaluation table of the earlier pipeline: same player, our time shifted by +0.25 s, segment overlap ±0.5 s, greedy 1:1).
python check_b.py <events_v5 folder> <name> [B|A2025]   B = 2026 check matches (not used for training), A2025 = 2025 labelled matches"""
import repo_paths as RP
import sys
import ssac_env  # noqa: F401
import numpy as np, pandas as pd
import sc_truth as st, val_eval as ve, obr_train
from multiprocessing import Pool

RG = ["direct_regain", "indirect_regain", "direct_disruption", "indirect_disruption"]


def T(x): return x.astype(str).str.lower() == "true"
def sc_one(g): return st.sc_events(g).assign(gid=g)


def main(ev_dir, name, which="B"):
    A_, H = st.good_games(); seas = A_.groupby("gid").season.first().to_dict()
    gids = sorted(g for g, h in H.items() if (h == "B" if which == "B" else (h == "A" and seas[g] == 2025)))
    with Pool(20) as p: SC = pd.concat(p.map(sc_one, gids), ignore_index=True)
    E = pd.concat([pd.read_parquet(f"{ev_dir}/{g}.parquet") for g in gids], ignore_index=True).rename(columns={"game_id": "gid"})
    so = SC[SC.event_type == "on_ball_engagement"].copy(); so["regain"] = so.end_type.isin(RG)
    sp = SC[SC.event_type == "passing_option"].copy(); sr = SC[SC.event_type == "off_ball_run"].copy(); sr["grp"] = sr.event_subtype.map(obr_train.GRP)
    ob, pe, rn = (E[E.kind == k].reset_index(drop=True) for k in ("obe", "po", "obr")); rows = []
    def ind(label, o, s):
        oo, ss = ve.matched(o, s, shift=0.25); r = ve.event_f1(oo, ss); rows.append(dict(지표=label, F1=round(r["f1"], 3), 정밀도=round(r["prec"], 3), 재현율=round(r["rec"], 3), 경기당_재현=round(len(o) / len(gids), 1), 경기당_SC=round(len(s) / len(gids), 1)))
    B_ = lambda c: c.fillna(False).astype(str).str.lower().eq("true")
    ind("접촉 검출", ob, so)
    for t in ("pressing", "pressure", "counter_press", "recovery_press", "other"): ind(f"접촉 유형 {t}", ob[ob.subtype == t], so[so.event_subtype == t])
    ind("접촉 regain", ob[B_(ob.regain)], so[so.regain]); ind("접촉 force_backward", ob[B_(ob.force_backward)], so[T(so.force_backward)])
    ind("선택지 검출", pe, sp)
    for a, c in (("dangerous", "dangerous"), ("difficult", "difficult_pass_target"), ("line_last", "last_line_break"), ("line_second", "second_last_line_break"), ("line_first", "first_line_break"), ("targeted", "targeted"), ("received", "received"), ("ahead", "pass_ahead")):
        ind(f"선택지 {a}", pe[B_(pe[a])], sp[T(sp[c])])
    ind("선택지 line_any", pe[B_(pe.line_any)], sp[T(sp.last_line_break) | T(sp.second_last_line_break) | T(sp.first_line_break)])
    ind("런 검출", rn, sr)
    for g_ in ("dep", "wid", "sho", "box"): ind(f"런 묶음 {g_}", rn[rn.group == g_], sr[sr.grp == g_])
    for a in ("dangerous", "targeted", "received"): ind(f"런 {a}", rn[B_(rn[a])], sr[T(sr[a])])
    D = pd.DataFrame(rows); D.insert(0, "판", name); pd.set_option("display.width", 200); print(f"[{name}] {which} 경기 {len(gids)}"); print(D.to_string(index=False))
    D.to_csv(f"{RP.DATA}/cls2425/check_det_{which}_{name}.csv", index=False)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "B")
