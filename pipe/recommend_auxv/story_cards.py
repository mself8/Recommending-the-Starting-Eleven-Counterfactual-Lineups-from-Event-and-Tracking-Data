"""Recompute the second card of Figure 1, the card of Figure 4, Figure 5 and Table D7 with the player auxiliary model and write them next to
the current manuscript values. Output: figures/data_aux/story_cards.json"""
import repo_paths as RP
import auxfc                                                                   # noqa: F401
import fc, json
import pandas as pd

OLD = auxfc.FIGD_OLD; res = {}
# second card of Figure 1 and card of Figure 4 (Ulsan 2354)
f1 = pd.read_csv(OLD / "fig1_cards_morning.csv")
for row in f1.itertuples():
    att, dfn, dD = fc.swap("A", int(row.match_id), 2354, int(row.out_id), int(row.in_id)); new = fc.card_row("", att, dfn, dD); old = {k: float(getattr(row, k)) for k in new}
    res[row.card] = dict(match_id=int(row.match_id), date=row.date, out=row.out_name, inn=row.in_name, old=old, new={k: round(float(v), 4) for k, v in new.items()}, new_sD=round(dD / fc.sD("A"), 3), old_sD=float(row.dD_sD))
    print(f"[{row.card}] {row.out_name} → {row.in_name} ({row.date}) 원고(총 {old['total']:+.2f}) → 새(총 {new['total']:+.2f})"); print("   원고", " ".join(f"{k}{old[k]:+.2f}" for k in fc.PC + fc.DC)); print("   새  ", " ".join(f"{k}{new[k]:+.2f}" for k in fc.PC + fc.DC))
# Figure 5 and Table D7 (Jeonbuk 4640, 165334, 2025-03-30)
cs = pd.read_csv(f"{RP.REPO}/figures/data/absence_cases_recent.csv"); row = cs[(cs.match_id == 165334) & (cs.team_id == 4640)].iloc[0]; m, t = 165334, 4640; pick, absent = int(row.pick_id), int(row.absent_id); r = fc.crow("A")[(m, t)]
oc = fc.crow("A").get((m, int(r.opp_id))); exp = list(oc.prev) if oc is not None and oc.prev is not None and len(oc.prev) == 11 else None
gp = fc.GROUP.get(fc.pos_of(m, pick, 2025), ""); sq = fc.squads(); P = sq[(sq.game_id == m) & (sq.team_id == t)]; bench = [int(q) for q in P[~P.is_starter.astype(bool)].player_id if fc.GROUP.get(fc.pos_of(m, int(q), 2025), "") == gp]
name = dict(zip(P.player_id.astype(int), P.nickname)); name[pick] = name.get(pick, str(pick)); out = []
att, dfn, dD = fc.swap("A", m, t, pick, absent, opp_xi=exp); out.append(dict(who="한국영(결장)", id=absent, **fc.card_row("", att, dfn, dD)))
for q in bench: att, dfn, dD = fc.swap("A", m, t, pick, q, opp_xi=exp); out.append(dict(who=name.get(q, str(q)), id=q, **fc.card_row("", att, dfn, dD)))
print("감독 선택(pick)", name.get(pick), pick, "같은 무리(", gp, ") 벤치", [name.get(q) for q in bench])
for x in out: print(f"   {x['who']}: {x['total']:+.2f}", " ".join(f"{k}{x[k]:+.2f}" for k in fc.PC + fc.DC))
first = all(x["total"] <= 0 for x in out[1:]); print("감독 선택이 모델 1순위인가:", first, "| 2순위(벤치 최고):", max(out[1:], key=lambda x: x["total"])["who"] if len(out) > 1 else None, f"{max(x['total'] for x in out[1:]):+.2f}" if len(out) > 1 else "")
res["fig5"] = dict(pick=name.get(pick), bench=[name.get(q) for q in bench], rows=[{k: (round(float(v), 3) if isinstance(v, float) else v) for k, v in x.items()} for x in out], coach_first=first)
json.dump(res, open(fc.FIGD / "story_cards.json", "w"), ensure_ascii=False, indent=1)
