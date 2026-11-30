"""Player display names for the v5.0 figures. Same as names_v5 (one format everywhere: Korean players 'Family Given-name',
others the provider's spelling); this file only adds the players who are new in the v5.0 figures and were not in player_names_v5.csv.
names_v5.py and player_names_v5.csv are left untouched.

Source of each new Korean name: the 'English name' field on the player's page of kleague.com, /record/playerDetail.do?playerId=<kl_id>,
identity checked by Korean name, club and birth date against player_bio_aug_20261119_v2.parquet. The last field of NEW says which copy
of the page was read: the one saved by the crawl of 2026-11-19 (kleague_web/20261119_kleague_players/detail) or the one fetched again on 2026-11-24.
"""
import repo_paths as RP
import pandas as pd

from names_v5 import get as _get

# player_id: (display, official English name, kl_id, page read)
NEW = {
    187256: ("Shin Chang-moo", "CHANGMOO SHIN", 20140134, "11-19"),
    213565: ("Park Tae-jun", "Taejun PARK", 20180096, "11-19"),
    250124: ("Jeon Jin-woo", "Jinwoo JEON", 20180006, "11-24"),        # provider rule gave 'Jeon Jin-u'
    529466: ("Jung Woo-young", "wooyoung JUNG", 20240306, "11-24"),     # Ulsan HD FC; the provider rule gave 'Jeong U-yeong'
    62069: ("Han Kook-young", "KOOKYOUNG HAN", 20170283, "11-19"),
    411440: ("Bismark Adjei-Boateng", "Bismark ADJEI BOATENG", 20230323, "11-24"),
    187253: ("Kim Dong-hyun", "DONGHYUN KIM", None, "11-26"),        # provider rule gives a different order; check on the league page before use in print
    692380: ("Abdallah Hleihil", "ABDALLAH HLEIHIL", None, "11-26"),
}
_BIO = None


def bio(pid):
    """Official English name in the crawled K League table (used to check the display names)."""
    global _BIO
    if _BIO is None:
        b = pd.read_parquet(f"{RP.DATA}/pipe/recommend/nationality/player_bio_aug_20261119_v2.parquet")
        _BIO = {int(p): (e, int(k) if pd.notna(k) else None) for p, e, k in zip(b.pid, b.en, b.kl_id)}
    return _BIO.get(int(pid), ("", None))


_FB = None


def get(pid):
    """names_v6 additions, then names_v5, then the name column of the player tables (same provider rule)."""
    pid = int(pid)
    if pid in NEW:
        return NEW[pid][0]
    try:
        return _get(pid)
    except KeyError:
        global _FB
        if _FB is None:
            _FB = {}
            for s in (2025, 2026):
                d = pd.read_csv(f"{RP.DATA}/pipe/player_phase_points/final/fig6_players_{s}.csv")
                _FB.update({int(p): n for p, n in zip(d.player_id, d.name)})
        return _FB[pid]
