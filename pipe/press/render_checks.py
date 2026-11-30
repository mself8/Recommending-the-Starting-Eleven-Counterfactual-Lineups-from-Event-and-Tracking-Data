"""checks.json -> results summary in Markdown (values/press/results.md). Runs at the end of the full run."""
from __future__ import annotations
import repo_paths as RP
import json, os, sys
from pathlib import Path

O = Path(os.environ.get("PRESS_OUT", f"{RP.DATA}/pipe/values/press"))
f3 = lambda v: "nan" if v is None or v != v else f"{v:.3f}"


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    C = json.load(open(O / f"checks{tag}.json"))
    p = C["paper"]
    L = ["# exPressV2 전체 실행 결과 (자동 생성)", "",
         f"원 논문: AUC {p['auc']}, Brier {p['brier']}, 로그 손실 {p['logloss']}. 같은 정의로 센 우리 자료 탈환 비율 {p['regain_rate_same_definition_ours']}.", "",
         "## 시즌별 5초 탈환 예측 (값을 낸 모형 = 시즌 규칙, 상황 = 논문 정의 강한 압박)", "",
         "| 시즌 | 경기 | 상황 | 탈환 비율 | AUC | Brier | 로그 손실 | 평균 xPr | 접촉과 맞물린 상황 AUC | 안 맞물린 상황 AUC |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s, d in C["seasons"].items():
        m, a, b = d["metrics"], d["metrics_matched"], d["metrics_unmatched"]
        L.append(f"| {s} | {d['matches']} | {m['n']:,} | {f3(m['pos'])} | {f3(m['auc'])} | {f3(m['brier'])} | {f3(m['logloss'])} | {f3(m['mean_p'])} | {f3(a['auc'])} | {f3(b['auc'])} |")
    L += ["", "## 적합별", "", "| 적합 | 학습 상황 | 검증 상황 | 최저 에폭/돈 에폭 | 검증 AUC | 적용 AUC | 적용 Brier | 학습 시간(분) |", "|---|---|---|---|---|---|---|---|"]
    for f, d in C["fits"].items():
        ap = d.get("apply") or {}
        L.append(f"| {f} | {d['n_train']:,} | {d['n_valid']:,} | {d['best_epoch']}/{d['epochs_run']} | {f3(d['val']['auc'])} | {f3(ap.get('auc'))} | {f3(ap.get('brier'))} | {d['train_min']} |")
    L += ["", "## 보정 (10분위: 평균 예측 → 관측 탈환 비율)", ""]
    for s, d in C["seasons"].items():
        L.append(f"- {s}: " + ", ".join(f"{b['mean_p']:.3f}→{b['obs']:.3f}" for b in d["calib"]))
    L += ["", "## 덮는 범위 (강한 압박 상황 ↔ 접촉)", "",
          "| 시즌 | 상황 | 접촉과 맞물린 상황 | ±1초 완화 | 접촉 | 값 붙은 접촉 | 전체 몫 Σ xPr | 행에 들어간 몫 | 안 맞물린 상황의 몫 | 맞물렸지만 접촉 없는 동료 몫 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s, d in C["coverage"].items():
        L.append(f"| {s} | {d['situations']:,} | {f3(d['sit_matched'])} | {f3(d['sit_matched_relax1s'])} | {d['contacts']:,} | {f3(d['contact_valued'])} | "
                 f"{d['credit_total']:.1f} | {f3(d.get('credit_in_rows_share'))} | {f3(d.get('credit_unmatched_sit_share'))} | {f3(d.get('credit_matched_noncontact_share'))} |")
    L += ["", "## 몫 규칙과 행별 값", ""]
    for s, d in C["credit"].items():
        L.append(f"- {s}: 규칙 맞음 {d['rule_ok']}, 플래그 {d['flags']}, 값 합 {d['value_sum']:.1f}")
        L.append("  - " + ", ".join(f"{r} 값 붙음 {v['valued'] / max(v['n'], 1):.2f}·평균 {v['mean']:.3f}(n {v['n']:,})" for r, v in sorted(d["value_by_row"].items())))
    (O / f"results{tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
