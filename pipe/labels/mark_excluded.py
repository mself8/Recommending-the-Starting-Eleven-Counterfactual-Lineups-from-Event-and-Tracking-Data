"""After phase_all: remove from the label set the matches that the alignment table of the earlier pipeline (align_games) marks as without tracking (notrk).
One match is not in the incomplete list (excluded_tracking_matches.json) but was removed by the earlier pipeline (219071: only 7–9 players tracked per frame, a second half of 3600 s).
The other steps (tensor and values) use the 'ok' list of the earlier pipeline, so the labels follow the same list. No file is deleted; only the status in phase_status.csv changes.
python mark_excluded.py
"""
import repo_paths as RP
import pandas as pd
OUT = f"{RP.DATA}/pipe/labels"
A = pd.read_parquet(f"{RP.DATA}/cls2425/out/tracking/align_games.parquet")
ok = set(A[A.status == "ok"].game_id.astype(int))
st = pd.read_csv(f"{OUT}/phase_status.csv")
m = (st.status == "ok") & ~st.match_id.isin(ok)
st.loc[m, "status"] = "excluded: ORIG 정렬표 notrk(트래킹 불완전)"
st.to_csv(f"{OUT}/phase_status.csv", index=False)
print("ORIG notrk 로 뺀 경기", st[m].match_id.tolist(), "· 라벨 경기", int((st.status == "ok").sum()))
