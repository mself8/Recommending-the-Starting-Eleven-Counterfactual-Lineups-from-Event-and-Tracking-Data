"""Player display names for the v5 figures. Same rule as names.py / style.display_name, one format everywhere:
Korean players 'Family Given-name' (hyphen between the two given-name syllables), others the provider's spelling.

Differences from player_names.csv (which is left untouched):
  - provider name for 2026 matches from the Bepro v2 lineup.json (figcand/fc.official_v2);
  - Korean name for 2026 newcomers from the K League official site (nationality/player_bio_aug_20261119_v2.parquet,
    or the official player page when the player is missing there), so they get the Korean format too;
  - three fixes checked against the official K League English name (OVERRIDE below).
Build:                 python names_v5.py
Use:                   from names_v5 import get; get(78025) -> 'Ko Seung-beom'
"""
import repo_paths as RP
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "player_names_v5.csv")
DATA = os.path.join(HERE, "data")

# official K League English name (kleague.com player page) -> display; the rule split these wrongly or could not parse them
OVERRIDE = {
    77844: ("Lee Soo-bin", "Soobin LEE (kl 20190124); rule gave 'Lee So-obin'"),
    188206: ("Hong Sung-wook", "Sungwook HONG (kl 20210174); rule gave 'Hong Sungw-ook'"),
    187258: ("Rim Chang-woo", "Changwoo RIM (kl 20100101); provider 'Chang Woo Rim' has three words, rule kept it as is"),
}
# Korean names missing from both the player table of the earlier pipeline and the bio table
KO_EXTRA = {695628: ("유승재", "kleague.com playerDetail 20260269: 유승재, SEUNG JAE YOO, 제주 #77")}


def load():
    with open(CACHE, encoding="utf-8") as f:
        return {int(r["player_id"]): r for r in csv.DictReader(f)}


_C = None


def get(pid):
    global _C
    if _C is None:
        _C = load()
    return _C[int(pid)]["display"]


def needed_ids():
    import pandas as pd
    ids = {181862, 78025,                                                   # figure 4
           500549, 608337, 600221, 354815, 600202,                          # figure 5
           78025, 500549, 345446, 62112, 77545, 500124, 77415, 62405, 250160,   # figure 6 labels
           375700, 500848,                                                  # figure 8 scorers
           77844, 188206}                                                   # flagged in the name check (see OVERRIDE)
    for f, col in (("fig3_v5_xi_positions.csv", "player_id"), ("fig7_jeju_xi_positions.csv", "player_id"), ("fig8_anyang_daejeon_xi.csv", "player_id"),
                   ("fig3a_v5_xi_positions.csv", "player_id")):
        ids |= set(pd.read_csv(os.path.join(DATA, f))[col].astype(int))
    for f, mcol in (("fig6_player_phase_scores_morning.csv", "minutes_2025"), ("fig6_player_phase_scores_2026_morning.csv", "minutes_2026")):
        d = pd.read_csv(os.path.join(DATA, f))                                # figure 6 draft: two most-played per group
        d = d[d.position != "GK"]
        ids |= set(d.sort_values(mcol, ascending=False).groupby("group").head(2).player_id.astype(int))
        m = d[(d.group == "MF") & (d[mcol] >= 900)].copy()                    # figure 6 draft B: midfielders by sub-position
        m["sub"] = m.position.map({"CM": "CM", "CDM": "CM", "LM": "Wide", "RM": "Wide", "CAM": "AM"})
        for sub, n in (("CM", 4), ("Wide", 2), ("AM", 2)):
            ids |= set(m[m["sub"] == sub].sort_values(mcol, ascending=False).head(n).player_id.astype(int))
    return sorted(ids)


def build():
    sys.path.insert(0, f"{RP.REPO}/pipe/recommend/figcand")
    import pandas as pd
    import fc
    import names as N
    from style import display_name
    bio = pd.read_parquet(f"{RP.DATA}/pipe/recommend/nationality/player_bio_aug_20261119_v2.parquet")
    bko = dict(zip(bio.pid.astype(int), bio.ko)); ben = dict(zip(bio.pid.astype(int), bio.en)); bkl = dict(zip(bio.pid.astype(int), bio.kl_id))
    L = fc.lineups()
    rows = []
    for pid in needed_ids():
        prov, gid = None, None
        for g in list(dict.fromkeys(int(x) for x in L[L.player_id == pid].match_id.unique()))[::-1]:
            prov = fc.official_v2(g, pid)
            if prov:
                gid = g
                break
        ex = N.korean_name(pid)
        ex = ex if isinstance(ex, str) and ex and all(0xAC00 <= ord(ch) < 0xAC00 + 11172 for ch in ex) else ""   # 2026 newcomers carry an English nickname there
        ko = ex or bko.get(pid) or KO_EXTRA.get(pid, ("", ""))[0]
        src_ko = "orig" if ex else ("kl_bio" if bko.get(pid) else ("kl_page" if pid in KO_EXTRA else ""))
        rule = display_name(prov, ko) if prov else f"?{pid}"
        disp, note = OVERRIDE.get(pid, (rule, ""))
        rows.append(dict(player_id=pid, name_ko=ko or "", ko_source=src_ko, provider_en=prov or "", match_id=gid or "", official_kl_en=ben.get(pid, ""),
                         kl_id=bkl.get(pid, ""), rule=rule, display=disp, note=note))
    with open(CACHE, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        flag = " <- fixed" if r["display"] != r["rule"] else ""
        print(f'{r["player_id"]:>7} {r["name_ko"]:<6} {r["provider_en"]:<32} {r["official_kl_en"]:<32} {r["display"]}{flag}')


if __name__ == "__main__":
    build()
