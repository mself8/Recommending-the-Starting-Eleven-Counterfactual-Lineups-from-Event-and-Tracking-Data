#!/usr/bin/env python
"""Build the folders of the fix1119 version. Existing folders are only read, never overwritten.

  det     detect5_fix1119/events_v5/  = links to the per-match files of detect5/events_v5; for the two matches only, links to the fix1119 detection files. Copies models.csv and folds.csv
  labels  labels26_fix1119/           = links to the 7 per-match label files (phase, frames, prob, pp, phase_smooth, phase_merge, phase_clear); for the two matches only, the fix1119 labels.
                                        phase_status.csv = rows of labels26 + new rows of the two matches; 165344 and 165543 get status 'excluded_defect' (removed from history and targets).
                                        Copies check/lambda.json and exclude_lineup.csv. The bundle files (attempts, points, team terms) are written by run_bundle.
  units   tensor26_fix1119/units/<season>/ = links to tensor26/units; for the two matches only, the fix1119 unit tables
Usage: python setup_views.py det|labels|units  (never writes into a folder that already exists)
"""
import repo_paths as RP
import json, os, shutil, sys
from pathlib import Path
import pandas as pd

MD = Path(f"{RP.DATA}/pipe")
FIXD = MD / "fix1119"
TWO = {126358: 2024, 165462: 2025}
DEFECT = {165344: "트래킹 선수 좌표가 경기장 밖(DEFCON manifest), 페이즈 라벨 깨짐 — 이력·정답에서 뺌",
          165543: "트래킹에 한 팀 선수가 없음(DEFCON manifest), 공 가진 팀 판정 흔들림 — 이력·정답에서 뺌"}
KINDS = {"phase": ".parquet", "frames": ".parquet", "prob": ".npy", "pp": ".parquet", "phase_smooth": ".parquet", "phase_merge": ".parquet", "phase_clear": ".parquet"}


def link_dir(src_dir, dst_dir, override):
    """Link each file of src_dir to its real path. override = {file name: path to link instead}."""
    dst_dir.mkdir(parents=True, exist_ok=False); n = 0
    for f in sorted(os.listdir(src_dir)):
        tgt = override.get(f, os.path.realpath(src_dir / f))
        os.symlink(tgt, dst_dir / f); n += 1
    missing = [f for f in override if not (src_dir / f).exists()]
    assert not missing, f"기존에 없는 파일을 덮으려 함: {missing}"
    return n


def det():
    src = MD / "detect5" / "events_v5"; dst = MD / "detect5_fix1119" / "events_v5"
    n = link_dir(src, dst, {f"{g}.parquet": str(FIXD / "detect5" / "events_v5" / f"{g}.parquet") for g in TWO})
    for f in ("models.csv", "folds.csv"): shutil.copy2(MD / "detect5" / f, MD / "detect5_fix1119" / f)
    json.dump(dict(base=str(src), files=n, replaced={str(g): str(FIXD / "detect5" / "events_v5" / f"{g}.parquet") for g in TWO},
                   rule="두 경기만 바로잡은 트래킹으로 다시 검출(같은 코드·같은 cls5f y24 전체 모형). 나머지는 기존 파일 링크"),
              open(MD / "detect5_fix1119" / "manifest.json", "w"), ensure_ascii=False, indent=1)
    print("det", n, dst)


def labels():
    src = MD / "labels26"; dst = MD / "labels26_fix1119"; dst.mkdir(exist_ok=False)
    for k, ext in KINDS.items():
        for s in (2024, 2025, 2026):
            ov = {f"{g}{ext}": str(FIXD / "labels" / k / str(s) / f"{g}{ext}") for g, ss in TWO.items() if ss == s}
            n = link_dir(src / k / str(s), dst / k / str(s), ov)
            print(k, s, n, "바꾼 경기", list(ov))
    st = pd.read_csv(src / "phase_status.csv"); new = pd.read_csv(FIXD / "labels" / "phase_status.csv")
    assert list(new.columns) == list(st.columns), (list(new.columns), list(st.columns))
    for r in new.itertuples(index=False):
        i = st.index[st.match_id == r.match_id]; assert len(i) == 1; st.loc[i[0]] = list(r)
    for g, why in DEFECT.items():
        i = st.index[st.match_id == g]; assert len(i) == 1 and st.loc[i[0], "status"] == "ok"; st.loc[i[0], "status"] = "excluded_defect"
    st.to_csv(dst / "phase_status.csv", index=False)
    (dst / "check").mkdir(); shutil.copy2(src / "check" / "lambda.json", dst / "check" / "lambda.json")
    shutil.copy2(src / "exclude_lineup.csv", dst / "exclude_lineup.csv")
    json.dump(dict(base=str(src), replaced_games={str(g): s for g, s in TWO.items()}, excluded_defect={str(g): w for g, w in DEFECT.items()},
                   per_game=str(FIXD / "labels"), note="경기별 라벨 7종은 링크. 묶음 파일은 run_bundle(라벨 단계 코드 복사본, 경로만 바꿈)이 쓴다"),
              open(dst / "fix1119_manifest.json", "w"), ensure_ascii=False, indent=1)


def units():
    for s in (2024, 2025, 2026):
        src = MD / "tensor26" / "units" / str(s); dst = MD / "tensor26_fix1119" / "units" / str(s)
        ov = {f"{g}.parquet": str(FIXD / "units" / str(s) / f"{g}.parquet") for g, ss in TWO.items() if ss == s}
        n = link_dir(src, dst, ov); print("units", s, n, list(ov))


if __name__ == "__main__":
    {"det": det, "labels": labels, "units": units}[sys.argv[1]]()
