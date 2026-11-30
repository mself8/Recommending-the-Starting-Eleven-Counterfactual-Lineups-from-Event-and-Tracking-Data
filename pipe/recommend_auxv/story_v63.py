"""Recompute the Figure 4 example of manuscript v6.3 (Gangwon v Jeonbuk, 2026-09-09, 219228: Kim Dong-hyun -> Abdallah Hleihil, a real
substitution) with the model of this version. Same definitions as in v6.3: the card for changing only that one player of the starting eleven
(opponent = its confirmed eleven), the attack sum, the defence sum (positive = gain) and the total. Output: story_v63.json (figure data folder)"""
import auxfc                                                                   # noqa: F401
import json

import fc

M, T, OUT_, IN_ = 219228, 4643, 187253, 692380
att, dfn, dD = fc.swap("B", M, T, OUT_, IN_); d = fc.card_row("", att, dfn, dD); d.update(att=round(float(att.sum()), 4), dfn=round(float(dfn.sum()), 4), dD_sD=round(dD / fc.sD("B"), 3))
print("그림 4(v6.3) 카드:", {k: round(v, 2) for k, v in d.items()}); json.dump(d, open(fc.FIGD / "story_v63.json", "w"), ensure_ascii=False, indent=1)
