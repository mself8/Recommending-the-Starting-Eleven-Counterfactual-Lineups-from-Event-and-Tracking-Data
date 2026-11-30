"""Numbers of Section 4.2 and Appendix C that no other script prints, computed from saved outputs.
  table4_marked_columns_led_by_ours  Section 4.2, "leads in two of the five marked columns": the Table 4 columns other than
                                     Overlap in which our model has the highest two-season mean among the seven rows of the table
  val_share                          Appendix C, "the last 20% of training matches": share of the validation matches among the
                                     training matches in the split read by the baselines (points_v3/<test>_full/splits.json,
                                     the same split as the final model)
python paper/numbers_A.py   (output: printed and <REPO_ROOT>/plan/numbers_A.json)"""
import json
from pathlib import Path

import pandas as pd

import repo_paths as RP

EVAL = Path(f"{RP.DATA}/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv")
SPLITS = Path(f"{RP.DATA}/pipe/model/points_v3")
ROWS = ["vaepsum", "mins", "teambuilder", "rapm", "linear", "higformer", "prop"]   # the seven rows of Table 4 (prop = our model)
MARKED = ["ppo", "bring_on", "take_off", "net_move", "flow"]                      # the columns marked for the best value


def main():
    E = pd.read_csv(EVAL, dtype={"season": str})
    E = E[(E.season == "avg") & E.family.isin(ROWS) & E.metric.isin(MARKED)]
    best = E.pivot(index="family", columns="metric", values="est").idxmax()
    out = {"table4_best_row_per_marked_column": best.to_dict(), "table4_marked_columns_led_by_ours": int((best == "prop").sum())}
    out["val_share"] = {}
    for te in ("A", "B"):
        s = json.load(open(SPLITS / f"{te}_full" / "splits.json"))
        out["val_share"][te] = len(s["val"]) / (len(s["fit"]) + len(s["val"]))
    print(json.dumps(out, indent=1))
    d = Path(f"{RP.REPO}/plan"); d.mkdir(parents=True, exist_ok=True); json.dump(out, open(d / "numbers_A.json", "w"), indent=1)


if __name__ == "__main__":
    main()
