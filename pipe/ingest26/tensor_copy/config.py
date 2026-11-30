"""Settings of the input tensor.

This module holds the row table of the tensor in the form the code reads.
To merge or drop rows, edit only ROWS. No row count is hard-coded anywhere in the code (C = len(ROWS)).

Fields of ROWS
  id      row name (E01 ...). Row order of the tensor = order of this list
  name    definition in Korean (for reports and checks)
  keys    detail keys that go into this row. events.py and tracking.py attach a detail key to every action. A key can be used in one row only
  v1      first value source (used before the new values are ready). See VALUE_SOURCES
  vf      final value source (outputs of the value step). If it is not available yet, assemble uses v1 and records this in the manifest
  count   if False, the count entry is set to 0 (G01)
"""
from __future__ import annotations
import repo_paths as RP
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────
SSAC = Path(f"{RP.REPO}")
MD = Path(f"{RP.DATA}")
OUT = MD / "pipe" / "tensor26"                    # output root: OUT/<season>/ (tensor), OUT/units/<season>/<match>.parquet (action unit tables)
UNITS_DIR = OUT / "units"                       # action unit tables (independent of the phase rules). Tensor variants read the same unit tables
TENSOR_OUT = OUT                                # tensor output root (variants change it with build.py tensor --out)
LABELS = MD / "pipe" / "labels26"                 # outputs of the label step
VALUES = MD / "pipe" / "ingest26" / "values"                 # outputs of the value step
A26 = Path(f"{RP.DATA}/pipe/ingest26/a26_merged")
V1_TREE = A26 / "raw-data-2026"                 # event tree in v1 format (2021–25 = links to the older raw-data layout, 2026 = converted new_raw). Input of the SPADL converter
VAEP_DIR = A26 / "vaep_all"                     # season-rule VAEP: 2024 = fit on 2021–23, 2025 = 2021–24, 2026 = 2021–25 (past seasons only, simple difference)
NEW_RAW = Path(f"{RP.RAW}/new_raw")       # raw data in v2 format (events, tracking, line-ups)
DET = {2024: Path(f"{RP.UPSTREAM}/t2425_phase/sc_rep/events_v5"),   # v5 detections of the earlier pipeline (aligned matches: 2-fold cross-fitting; other matches: model trained on the 2024 labels)
       2025: Path(f"{RP.UPSTREAM}/t2425_phase/sc_rep/events_v5"),   # model trained on the 2024 labels
       2026: MD / "pipe" / "ingest26" / "det26_m2425" / "sc_rep" / "events_v5"}                                     # model trained on the 2024–25 labels (default chosen for rigour)
XT_ORIG = Path(f"{RP.UPSTREAM}/t2425/xt_grid_12x8.npy")   # fit on 2021–23. Used for all seasons only when no season grid exists
# Detections of 2024–25 come from the single cls5f chain (detect5.py). The 168 aligned matches of 2024 = 5-fold models; the other 2024 and 2025 matches = the cls5f y24 full model.
# If USE_DET5 = True, the detections of the DET5_SEASONS matches come from DET5. Stops if a match file is missing (so that sources are never mixed). 2026 uses DET[2026] (det26_m2425).
DET5 = MD / "pipe" / "detect5" / "events_v5"
DET5_FOLDS = MD / "pipe" / "detect5" / "folds.csv"       # the 168 aligned matches and their folds
DET5_MODELS = MD / "pipe" / "detect5" / "models.csv"     # the 906 matches of 2024–25 and their model (f1–f5 or full)
DET5_SEASONS = (2024, 2025)
USE_DET5 = True   # one detection standard for all seasons; switched on after the files of the 906 matches of 2024–25 were complete
ALIGN = {2024: Path(f"{RP.UPSTREAM}/t2425_phase/align_games.parquet"),   # list of tracking matches (status ok)
         2025: Path(f"{RP.UPSTREAM}/t2425_phase/align_games.parquet"),
         2026: A26 / "phase" / "align_games.parquet"}
LG2 = {"K-LEAGUE1": 587, "K-LEAGUE2": 588}      # v2 league folder -> competition_id
LG1 = {587: "KLEAGUE1", 588: "KLEAGUE2"}        # competition_id -> v1 tree folder
SEASONS = (2024, 2025, 2026)

# ── Time ─────────────────────────────────────────────────────────────
# Convention: every time is a half number (period 1, 2) + seconds elapsed within it (t). Tracking match_time and raw event_time start the second half at 2700 s, so this offset is subtracted.
PERIOD_OFFSET = {1: 0.0, 2: 2700.0, 3: 5400.0, 4: 6300.0}

# ── Zones (the 12-zone grid with adjusted 5-lane boundaries) ───────────────────────────────
# Length in 4 parts × 3, 1, 3, 5 zones across. 5-lane boundaries = 9.16 m and 20.16 m from the centre of the width. 3 lanes = width in 3 equal parts.
ZONE_LANE5 = (9.16, 20.16)
NZ = 12

# ── Phases ───────────────────────────────────────────────────────────
PHASES = ["빌드업", "창출", "마무리", "전환", "세트피스",                  # 0–4 attacking (our ball at that moment)
          "하이 블록", "미드 블록", "로우 블록", "전환 수비", "세트피스 수비"]  # 5–9 defending = mirror of the opponent's attacking phase (+5)
NP = len(PHASES)
PHASE_ALIASES = {  # phase value in the label files -> attacking phase number 0–4
    "빌드업": 0, "build_up": 0, "buildup": 0, 0: 0,
    "창출": 1, "create": 1, "creation": 1, 1: 1,
    "마무리": 2, "finish": 2, "finishing": 2, 2: 2,
    "전환": 3, "transition": 3, 3: 3,
    "세트피스": 4, "set_play": 4, "setpiece": 4, "set_piece": 4, 4: 4,
}
PHASE_TOL = 1.0   # if the action time is outside every label segment, use the nearest segment of the same half within this many seconds. Beyond that: 'phase unknown' (left out of the tensor)
# option to read the phase of a row at 'action time − seconds' (not used, for comparison). Default {}.
PHASE_LOOKBACK: dict = {}
# Defensive actions that win the ball are forced to 'the phase just before the label changes'.
# They get the paired defending phase of the last opponent possession segment that started before the action time (even if the label at that moment already shows our ball).
# If there is no earlier opponent segment in the same half, the normal rule (label at that moment) applies. The gap (action − segment end) is kept in the check table.
PHASE_PREV_OPP_ROWS = ("E31", "E33", "E34", "E35", "G02", "G04", "G05", "E45", "E46")   # blocks are always defensive situations
# Duels (E39–E44) use the rule above only in defensive situations: if the team in possession in the label just before the duel (PHASE_DUEL_DELTA s earlier) is the opponent, the phase of the previous opponent segment; otherwise the normal rule
PHASE_DUEL_ROWS = ("E39", "E40", "E41", "E42", "E43", "E44")
PHASE_DUEL_DELTA = 0.1
PHASE_PREV_GAP_REPORT = 3.0
# maximum gap (s) for the previous-opponent-segment rule. None = always forced (default). A number applies to all target rows, {row: s} only to those rows.
# If the gap is longer, the label at the action time (normal rule) is used. Variants: tensor_gap3/ = 3.0 (all rows), tensor_v2/ = {"E34": 3.0} (recoveries only)
PHASE_PREV_MAX_GAP = None
# Match the duel value to the situation (tensor_v2): duels in defensive situations (opponent ball 0.1 s earlier) use the xT in the opponent's direction, like blocks
# (won: + the threat stopped, lost: − the threat conceded); duels in attacking situations keep the xT in our direction. False = all duels use the xT in our direction (default)
DUEL_VALUE_BY_SITUATION = False
# phase label folders (same format): phase/ base version, phase_smooth/ smoothed, phase_clear/ smoothed + clear possession.
# Default: phase_clear/ (the same version as the targets). After a change, rerun only the tensor step.
PHASE_DIR = LABELS / "phase_clear"

# ── Value sources ───────────────────────────────────────────────────────────
VALUE_SOURCES = {
    "vaep": "그 행동의 VAEP(vaep_all, 시즌 규칙)",
    "xt_loc": "그 위치 xT(가치 단계 xt_<season>.npy)",
    "neg_xt_loc": "−그 위치 xT",
    "opp_xt_loc": "막아 낸 쪽에서 본 상대의 그 위치 xT(상대 공격 방향으로 읽은 xT, 양수)",
    "vaep_save": "연결된 키퍼 선방 행동(keeper_save·keeper_punch)의 VAEP 합",
    "zero": "0(횟수만)",
    "xt_end": "런 끝 위치 xT",
    "xt_pc": "선택지 xT × pc(가치 단계 values/options)",
    "offball_vaep": "ORIG 오프볼 책임: 상대 행동 VAEP V 를 σ 30 m 거리 커널 몫 w 로 나눈 −V·w",
    # final (value step): connect to _final_value in assemble.py once the output format is fixed
    "xgot": "Σ(xGOT − 실점)(values/gk)", "pm_xt_loc": "±그 위치 xT(values/gk)", "obso": "러너 개인 OBSO(values/runs)",
    "express": "exPressV2 몫", "defcon": "DEFCON 막음·허용",
}

_P = lambda d, l, ok: f"pass_{d}{l}_{ok}"
ROWS = [
    dict(id="E01", name="전방 짧은 패스 성공", keys=[_P("f", "s", 1)], v1="vaep", vf="vaep"),
    dict(id="E02", name="전방 짧은 패스 실패", keys=[_P("f", "s", 0)], v1="vaep", vf="vaep"),
    dict(id="E03", name="전방 긴 패스 성공", keys=[_P("f", "L", 1)], v1="vaep", vf="vaep"),
    dict(id="E04", name="전방 긴 패스 실패", keys=[_P("f", "L", 0)], v1="vaep", vf="vaep"),
    dict(id="E05", name="횡 짧은 패스 성공", keys=[_P("l", "s", 1)], v1="vaep", vf="vaep"),
    dict(id="E06", name="횡 짧은 패스 실패", keys=[_P("l", "s", 0)], v1="vaep", vf="vaep"),
    dict(id="E07", name="횡 긴 패스 성공", keys=[_P("l", "L", 1)], v1="vaep", vf="vaep"),
    dict(id="E08", name="횡 긴 패스 실패", keys=[_P("l", "L", 0)], v1="vaep", vf="vaep"),
    dict(id="E09", name="후방 짧은 패스 성공", keys=[_P("b", "s", 1)], v1="vaep", vf="vaep"),
    dict(id="E10", name="후방 짧은 패스 실패", keys=[_P("b", "s", 0)], v1="vaep", vf="vaep"),
    dict(id="E11", name="후방 긴 패스 성공", keys=[_P("b", "L", 1)], v1="vaep", vf="vaep"),
    dict(id="E12", name="후방 긴 패스 실패", keys=[_P("b", "L", 0)], v1="vaep", vf="vaep"),
    dict(id="E13", name="크로스 성공", keys=["cross_1"], v1="vaep", vf="vaep"),
    dict(id="E14", name="크로스 실패", keys=["cross_0"], v1="vaep", vf="vaep"),
    dict(id="E15", name="스로인 성공", keys=["throw_in_1"], v1="vaep", vf="vaep"),
    dict(id="E16", name="스로인 실패", keys=["throw_in_0"], v1="vaep", vf="vaep"),
    dict(id="E17", name="골킥 성공", keys=["goalkick_1"], v1="vaep", vf="vaep"),
    dict(id="E18", name="골킥 실패", keys=["goalkick_0"], v1="vaep", vf="vaep"),
    dict(id="E19", name="짧은 세트피스 킥 성공", keys=["corner_short_1", "freekick_short_1"], v1="vaep", vf="vaep"),
    dict(id="E20", name="짧은 세트피스 킥 실패", keys=["corner_short_0", "freekick_short_0"], v1="vaep", vf="vaep"),
    dict(id="E21", name="크로스 세트피스 킥 성공", keys=["corner_crossed_1", "freekick_crossed_1"], v1="vaep", vf="vaep"),
    dict(id="E22", name="크로스 세트피스 킥 실패", keys=["corner_crossed_0", "freekick_crossed_0"], v1="vaep", vf="vaep"),
    dict(id="E23", name="받기", keys=["receive"], v1="xt_loc", vf="xt_loc"),
    dict(id="E24", name="운반", keys=["carry"], v1="vaep", vf="vaep"),
    dict(id="E25", name="돌파 성공", keys=["take_on_1"], v1="vaep", vf="vaep"),
    dict(id="E26", name="돌파 실패", keys=["take_on_0"], v1="vaep", vf="vaep"),
    dict(id="E27", name="볼 터치 실수(자책골 제외)", keys=["bad_touch"], v1="vaep", vf="vaep"),
    dict(id="E28", name="슈팅(발·기타)", keys=["shot_foot"], v1="vaep", vf="vaep"),
    dict(id="E29", name="슈팅(머리)", keys=["shot_head"], v1="vaep", vf="vaep"),
    dict(id="E30", name="프리킥 슈팅", keys=["shot_freekick"], v1="vaep", vf="vaep"),
    dict(id="E31", name="태클 성공", keys=["tackle_1"], v1="vaep", vf="vaep"),
    dict(id="E32", name="태클 실패", keys=["tackle_0"], v1="vaep", vf="vaep"),
    dict(id="E33", name="인터셉트", keys=["interception_1", "interception_0"], v1="vaep", vf="vaep"),
    dict(id="E34", name="리커버리", keys=["recovery"], v1="xt_loc", vf="xt_loc"),   # takes the place of the failed-interception row, which was always 0
    dict(id="E35", name="걷어내기", keys=["clearance"], v1="vaep", vf="vaep"),
    dict(id="E36", name="파울", keys=["foul"], v1="vaep", vf="vaep"),
    dict(id="E37", name="자책골", keys=["own_goal"], v1="vaep", vf="vaep"),
    dict(id="E38", name="빼앗김(turnoverLost 단독)", keys=["dispossessed"], v1="neg_xt_loc", vf="neg_xt_loc"),
    # 72-row version: 8 duel and block rows from the v2 raw data. Their values match the non-VAEP rows (recovery +xT, dispossessed −xT)
    dict(id="E39", name="공중 경합 이김", keys=["duel_aerial_1"], v1="xt_loc", vf="xt_loc"),
    dict(id="E40", name="공중 경합 짐", keys=["duel_aerial_0"], v1="neg_xt_loc", vf="neg_xt_loc"),
    dict(id="E41", name="지상 경합 이김", keys=["duel_ground_1"], v1="xt_loc", vf="xt_loc"),
    dict(id="E42", name="지상 경합 짐", keys=["duel_ground_0"], v1="neg_xt_loc", vf="neg_xt_loc"),
    dict(id="E43", name="루즈볼 경합 이김", keys=["duel_loose_1"], v1="xt_loc", vf="xt_loc"),
    dict(id="E44", name="루즈볼 경합 짐", keys=["duel_loose_0"], v1="neg_xt_loc", vf="neg_xt_loc"),
    dict(id="E45", name="패스·크로스 블록", keys=["block_pass", "block_cross", "block_others"], v1="opp_xt_loc", vf="opp_xt_loc"),
    dict(id="E46", name="슈팅 블록", keys=["block_shot"], v1="opp_xt_loc", vf="opp_xt_loc"),
    dict(id="G01", name="유효 슈팅 대응(횟수 0, 페널티 제외)", keys=["gk_shot_faced"], v1="vaep_save", vf="xgot", count=False),
    dict(id="G02", name="공중볼 처리 성공", keys=["aerial_1"], v1="vaep", vf="pm_xt_loc"),
    dict(id="G03", name="공중볼 처리 실패", keys=["aerial_0"], v1="zero", vf="pm_xt_loc"),
    dict(id="G04", name="스위핑 성공", keys=["sweep_1"], v1="vaep", vf="pm_xt_loc"),
    dict(id="G05", name="스위핑 실패", keys=["sweep_0"], v1="vaep", vf="pm_xt_loc"),
    dict(id="T01", name="뒤 공간 런 받음", keys=["run_dep_1"], v1="xt_end", vf="obso"),
    dict(id="T02", name="뒤 공간 런 못 받음", keys=["run_dep_0"], v1="xt_end", vf="obso"),
    dict(id="T03", name="측면 런 받음", keys=["run_wid_1"], v1="xt_end", vf="obso"),
    dict(id="T04", name="측면 런 못 받음", keys=["run_wid_0"], v1="xt_end", vf="obso"),
    dict(id="T05", name="공 쪽 런 받음", keys=["run_sho_1"], v1="xt_end", vf="obso"),
    dict(id="T06", name="공 쪽 런 못 받음", keys=["run_sho_0"], v1="xt_end", vf="obso"),
    dict(id="T07", name="크로스 받기 런 받음", keys=["run_box_1"], v1="xt_end", vf="obso"),
    dict(id="T08", name="크로스 받기 런 못 받음", keys=["run_box_0"], v1="xt_end", vf="obso"),
    dict(id="T09", name="라인 돌파 선택지(못 받음, 런 아님)", keys=["po_line"], v1="xt_pc", vf="xt_pc"),
    dict(id="T10", name="그 밖의 선택지(못 받음, 런 아님)", keys=["po_other"], v1="xt_pc", vf="xt_pc"),
]
_PRESS = {"T11": ("pressure", "other"), "T14": ("pressing", "recovery_press"), "T17": ("counter_press",)}
_PRESS_NAME = {"T11": "압박", "T14": "프레싱", "T17": "역압박"}
for _first, _subs in _PRESS.items():
    _n = int(_first[1:])
    for _k, (_res, _rk) in enumerate((("regain", "탈환·끊음"), ("back", "후방 유도"), ("none", "결과 없음"))):
        ROWS.append(dict(id=f"T{_n + _k:02d}", name=f"{_PRESS_NAME[_first]} {_rk}", keys=[f"press_{s}_{_res}" for s in _subs], v1="zero", vf="express"))
ROWS += [
    dict(id="T20", name="오프볼 수비 막음", keys=["offball_block"], v1="offball_vaep", vf="defcon"),
    dict(id="T21", name="오프볼 수비 허용", keys=["offball_allow"], v1="offball_vaep", vf="defcon"),
]
for _r in ROWS:
    _r.setdefault("count", True)

ROW_IDS = [r["id"] for r in ROWS]
C = len(ROWS)
KEY2ROW = {}
for _i, _r in enumerate(ROWS):
    for _k in _r["keys"]:
        assert _k not in KEY2ROW, f"세부 키 {_k} 가 두 행에 있다"
        KEY2ROW[_k] = _i
assert len(set(ROW_IDS)) == C

# Recovery (E34): Recovery records of the v1 raw data (copied from the v2 recovery, same count). When the same record also became another SPADL action:
#   'skip'  = keep it only in that action's row (pass, shot, take-on, interception, aerial claim, ...). A record that became a carry (Step-in) is removed from the carries and kept only as a recovery. (earlier default; one record, one row)
#   'count' = also count such records once more as a recovery (one record goes into two rows)
RECOVERY_WITH_ACTION = "count"   # default changed to counting both
# when a duel or block (E39–E46) is the same record as one in another row (tackle, interception, clearance, ...): same principle as for recoveries ('count' = count both, 'skip' = only in the other row)
DUEL_BLOCK_WITH_ACTION = "count"
# Dispossessed (E38): records that match a SPADL action of another row (same player, half and time) are all counted too, as in the row definition.
# Set True to drop such records. Either way, the number of overlaps is kept in the units check table (e38_overlap).
DISPOSSESSED_DROP_OVERLAP = False

# detail keys that go into no row (counted only in the check table). Penalty kicks are left out.
UNMAPPED_OK = {"shot_penalty", "keeper_save", "keeper_punch", "keeper_pick_up"}

# ── Definitions of the earlier pipeline (used unchanged) ───────────────────────────────────────────────
PASS_DIR_M = 10.0      # build_refined.py: forward dx ≥ 10 m, backward dx ≤ −10 m, otherwise lateral
PASS_LONG_M = 30.0     # long pass: length ≥ 30 m
RECV_FROM = {0, 1, 3, 4, 5, 6}   # build_refined.py reception: the next action by another player of the same team after a successful pass, cross, free kick (2 types) or corner kick (2 types)
OFFB_SIGMA = 30.0      # off-ball responsibility of the earlier pipeline, k30
OFFB_RESTART = {2, 3, 4, 5, 6, 22}   # restarts left out of the allocation (earlier pipeline)
OFFB_GAP = 0.5         # maximum difference between action time and tracking frame (s)
RUN_PO_GAP_F = 8       # if the pass moment of a passing option lies inside a run [f0, f1 + 8 frames], count it only in the run row (0.8 s)
