"""Player display names for the figures: the league provider's English name (Bepro v2 lineup, player_full_name)
formatted by style.display_name, cached in player_names.csv so every figure writes a name the same way.

Run with the Python environment of the pipeline (it imports pipe/tensor/events.py):
    python names.py 165320:78025 0:62405 ...
Each argument is <match_id>:<player_id> (canonical player id of the earlier pipeline); match 0 means 'find a 2025 match of this player'.
"""
import repo_paths as RP
import csv
import json
import os
import sys

sys.path.insert(0, f"{RP.REPO}/pipe/tensor")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "player_names.csv")


def official(gid, cid):
    import pandas as pd
    import events as EV
    R = EV.roster(gid)
    r = R[R.player_id == cid]
    if r.empty or pd.isna(r.api_pid.iloc[0]):
        return None
    api = int(r.api_pid.iloc[0])
    for p in json.load(open(EV.v2_dir(gid) / "lineup.json"))["data"][0]["lineup"]:
        if int(p["player_id"]) == api:
            return p["player_full_name"]
    return None


def korean_name(cid):
    import pandas as pd
    P = pd.read_csv(f"{RP.UPSTREAM}/t2425_2026/vaep_all/players.csv", usecols=["player_id", "nickname"])
    s = P[P.player_id == cid].nickname.dropna()
    return s.iloc[0] if len(s) else ""


def matches_of(cid, season=2025):
    import events as EV
    G, P = EV.games(), EV.players_cid()
    return [int(g) for g in P[P.player_id == cid].game_id.unique() if int(G.loc[g].season) == season]


def load():
    if not os.path.exists(CACHE):
        return {}
    with open(CACHE, encoding="utf-8") as f:
        return {int(r["player_id"]): r for r in csv.DictReader(f)}


def save(rows):
    with open(CACHE, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["player_id", "name_ko", "official_en", "display", "match_id"])
        w.writeheader()
        for k in sorted(rows):
            w.writerow(rows[k])


def get(cid):
    """Display name from the cache (KeyError if the player was never looked up)."""
    return load()[int(cid)]["display"]


if __name__ == "__main__":
    from style import display_name
    rows = load()
    for arg in sys.argv[1:]:
        gid, cid = map(int, arg.split(":"))
        gids = [gid] if gid else matches_of(cid)
        name = None
        for g in gids:
            name = official(g, cid)
            if name:
                gid = g
                break
        ko = korean_name(cid)
        if not name:
            print(f"no provider name for {cid} ({ko})")
            continue
        rows[cid] = dict(player_id=cid, name_ko=ko, official_en=name, display=display_name(name, ko), match_id=gid)
        print(cid, ko, name, "->", rows[cid]["display"])
    save(rows)
