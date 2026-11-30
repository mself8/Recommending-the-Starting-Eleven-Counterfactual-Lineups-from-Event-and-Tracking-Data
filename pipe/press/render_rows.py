"""rows_checks.json -> results summary of the situation-based pressing rows (values/press/rows_results.md)."""
from __future__ import annotations
import repo_paths as RP
import json, os, sys
from pathlib import Path

O = Path(os.environ.get("PRESS_ROWS_OUT", f"{RP.DATA}/pipe/values/press"))
KIND = ["압박", "프레싱", "역압박"]
RES = ["탈환·끊음", "후방 유도", "결과 없음"]
ROWS = [f"T{i}" for i in range(11, 20)]
pc = lambda v: "–" if v is None or v != v else f"{100 * v:.1f}%"


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    C = json.load(open(O / f"rows_checks{tag}.json")); d0 = C["defaults"]
    L = ["# 압박 행 결과 (자동 생성)", "",
         f"설정: 참여 문턱 pmax > {d0['tau']}(논문 몫 가중치 문턱), 역압박 = "
         + ("우리 마지막 온볼 이벤트에서 " if d0.get("cp_clock") == "event" else "인플레이로 공을 잃은 뒤(ball_state) ")
         + f"{d0['cp_ms'] / 1000:.0f}초 안" + ("(그사이 상대 세트피스 재개 없음), " if d0.get("cp_clock") == "event" else "(공이 나갔다 시작한 소유 제외), ")
         + f"후방 유도 = 5초 안 상대 패스·크로스 공격 방향 dx ≤ {d0['back_m']:.0f} m", "",
         "## 시즌별 개수와 몫", "",
         "| 시즌 | 경기 | 상황 | 참여 수비수-상황 | 상황당 참여 | 수비수(명) | 전체 몫 Σ xPr | 칸에 들어간 몫 | 페이즈 미상 상황 | 선수 ID 없음 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s, q in C["seasons"].items():
        L.append(f"| {s} | {q['matches_sit']}/{q['matches_listed']} | {q['situations']:,} | {q['participants']:,} | {q['participants_per_sit']:.2f} | "
                 f"{q['defenders_unique']:,} | {q['credit_total']:.0f} | {pc(q['credit_in_cells_share'])} | {q['sit_phase_unknown']} | {q['player_unmapped']} |")
    L += ["", "## 종류·결과 비율 (상황 단위)", "", "| 시즌 | " + " | ".join(KIND + RES) + " | 5초 탈환 |", "|---" * 7 + "|---|"]
    for s, q in C["seasons"].items():
        L.append(f"| {s} | " + " | ".join(pc(q["kind_share"].get(k)) for k in KIND) + " | " + " | ".join(pc(q["result_share"].get(r)) for r in RES) + f" | {pc(q['y5_rate'])} |")
    L += ["", "## 행별 횟수와 평균 몫 (칸 표)", "", "| 시즌 | " + " | ".join(ROWS) + " |", "|---" * 10 + "|"]
    for s, q in C["seasons"].items():
        L.append(f"| {s} 횟수 | " + " | ".join(f"{q['row_count'].get(r, 0):,}" for r in ROWS) + " |")
        L.append(f"| {s} 평균 몫 | " + " | ".join(f"{q['row_value_per_count'].get(r, float('nan')):.3f}" for r in ROWS) + " |")
    L += ["", "## 참여 문턱 민감도 (종류 비율, 참여 수, 참여자 몫)", "", "| 시즌 | 문턱 | 압박 | 프레싱 | 역압박 | 상황당 참여 | 참여자 몫 |", "|---|---|---|---|---|---|---|"]
    for s, q in C["seasons"].items():
        for t in ("0.5", "0.7", "0.9"):
            v = q["sensitivity"][f"tau_{t}"]
            L.append(f"| {s} | {t} | " + " | ".join(pc(v["kind_share"].get(k)) for k in KIND) + f" | {v['participants_per_sit']:.2f} | {pc(v['credit_share_participants'])} |")
    clk_now = d0.get("cp_clock", "ball_state")
    L += ["", f"## 역압박 시계 비교 (상황 단위 종류 비율; 이 판의 시계 = {'이벤트' if clk_now == 'event' else 'ball_state'})", "",
          "| 시즌 | 시계 | 압박 | 프레싱 | 역압박 | 전환 수비로 고친 상황의 역압박 | 나머지 상황의 역압박 |", "|---|---|---|---|---|---|---|"]
    for s, q in C["seasons"].items():
        for clk, nm in (("ball_state", "ball_state"), ("event", "이벤트(우리 마지막 온볼 이벤트)")):
            v = q["sensitivity"].get(f"clock_{clk}")
            if v:
                L.append(f"| {s} | {nm} | " + " | ".join(pc(v["kind_share"].get(k)) for k in KIND) +
                         f" | {pc(v['kind_share_fixed'].get('역압박'))} | {pc(v['kind_share_notfixed'].get('역압박'))} |")
    L += ["", "## 후방 유도 거리 민감도 (결과 비율)", "", "| 시즌 | 거리 | 탈환·끊음 | 후방 유도 | 결과 없음 |", "|---|---|---|---|---|"]
    for s, q in C["seasons"].items():
        for b in ("-5.0", "-8.0", "-12.0"):
            v = q["sensitivity"][f"back_{b}"]["result_share"]
            L.append(f"| {s} | {b} m | " + " | ".join(pc(v.get(r)) for r in RES) + " |")
    L += ["", "## 압박 시작 순간 페이즈 라벨의 공 가진 팀", "", "| 시즌 | 라벨 = 상대 공 | 라벨 = 우리 공 | 라벨 없음 | 우리 공일 때 탈환 | 그 상황의 몫 비율 | 그때 직전 상대 토막까지 간격 중앙값 |", "|---|---|---|---|---|---|---|"]
    for s, q in C["seasons"].items():
        lp = q["lab_poss"]; a, d, n = lp.get("att", {}), lp.get("def", {}), lp.get("none", {})
        L.append(f"| {s} | {pc(a.get('share'))} | {pc(d.get('share'))} | {pc(n.get('share'))} | {pc(d.get('y5'))} | {pc(d.get('credit'))} | "
                 f"{q.get('lab_poss_def_gap_median_s') or float('nan'):.1f}초 |")
    L += ["", "## 페이즈를 '전환 수비'로 고친 상황 (시작 순간 라벨이 우리 공인 상황)", "",
          "| 시즌 | 고친 상황 | 상황 비율 | 몫 비율 | 고친 참여 수비수-상황 |", "|---|---|---|---|---|"]
    for s, q in C["seasons"].items():
        L.append(f"| {s} | {q['phase_fixed_n']:,} | {pc(q['phase_fixed_share'])} | {pc(q['phase_fixed_credit_share'])} | {q['phase_fixed_participants']:,} |")
    (O / f"rows_results{tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
