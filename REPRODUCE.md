# Reproducing the numbers of the paper

Every number printed in the paper (tables, figures, text, footnotes and appendices) is listed in `paper/numbers.csv` with the
step that produces it, the output file and the key of the value, or the code line that sets it. `paper/check_numbers.py`
compares them all. This file lists the steps, says which of them were rerun with the code of this release and how the rerun
outputs compared with the outputs behind the paper, and ends with the full list of numbers. The list follows the final text of
the paper; the check was first run on an earlier draft and repeated for the final text (see "What was rerun").

## How to check

1. Set the roots of `repo_paths.py` (README, section "Data") and `export PYTHONPATH=$REPO_ROOT`.
2. Run the steps below (the README gives the order of the whole pipeline; the steps here start from the saved intermediate tables).
   Printed output that holds numbers of the paper is kept with `python <script> > plan/logs/<name>.out`.
3. `python paper/check_numbers.py` checks every row of `paper/numbers.csv` and prints the totals (`-v` prints every row,
   `--only <id prefix>` a part). A number matches when the output value, rounded as printed, equals it (see the docstring).

## Result of the check

- Numbers listed: **593** (394 results, 185 settings, 14 external facts).
- Results: 394 match (380 against outputs regenerated in this check, 14 against saved outputs of steps not rerun), 0 differ, 0 not checked.
- Settings: 185 match the code, 0 differ.
- External facts (not produced by the code): 14.

"Rerun" means that the step was run again with this release, from the saved inputs of that step, into a separate output
folder, and the number was read from that new output. "Saved output" means that the number was read from the saved output of
a step that was not rerun (listed below with the reason). Settings were read from the code of this release.

### What was rerun and how it compared

Training (from the saved input tensor, labels and targets; run in the first check and not repeated for the final text, whose
changes do not touch the training code):
- Final model, test season 2025 (step M1, `--test A`): the whole run, the grid of the auxiliary weight and learning rate with
  seed 0 and then five seeds. Identical to the saved run: the same choice in `result.json`, `pred_test.parquet` equal to the
  last digit and every tensor of the five saved weights `seed0-4.pt` equal (the run is deterministic on the same GPU type).
- Final model, test season 2026 (`--test B`): the whole run as well; identical in the same three ways.
- Baselines of Table 3 (step M6): refit. Predictions equal to the saved ones and every fitted coefficient (ridge, PCA, RAPM
  ratings) equal.
- HIGFormer (step M7, final models without the grid): retrained with the saved settings and five seeds. Its training does not fix the GPU's
  non-deterministic kernels, so the weights differ slightly (the best epoch of some seeds moves by a few epochs) and so do its
  R²: per team-match 0.085 and 0.026 (mean 0.056; Table 3: 0.051), per team-season 0.112 and 0.056 (mean 0.084; Table 3:
  0.050). Table 3 and Table 5 use the saved models; the rebuilt input graphs are byte-identical and the saved models reproduce
  their saved predictions exactly.

Recommendation (from the saved models and cases):
- The seven rows of our recommender in Table 5 (step R3) were rerun on all 1,832 test team-matches, not only on the team-matches
  that the foreign-player correction can change:
  - Our model and its version without the tracking rows: every recommended eleven, formation and slot identical (918 of 918
    team-matches in 2025 and 914 of 914 in 2026, each). 2026 is bit-identical, shuffle nulls included; in 2025, 11 and 10
    team-matches differ in the last digits of their scores (at most 2e-7, also in the nulls), float32 rounding that depends on
    which cases a worker process scored before.
  - Past VAEP sum, past minutes sum and RAPM: every recommendation identical; numbers equal to 2e-14.
  - Linear and linear without tracking: every recommendation identical except 1 and 2 of the 918 team-matches of 2025. In those
    two elevens tie within float32 precision (their objectives differ by less than 1e-8) and the rerun picks the other one (one
    player, or the slots of two players); these rows were written by an earlier run of the same recommender (the constant
    grid, R1) rather than by R3.
- Team-Builder (R3b): bit-identical on all 1,832 team-matches.
- HIGFormer swap search (R3b) with the saved HIGFormer models: bit-identical on all 1,832 team-matches. (With the retrained
  HIGFormer models of M7 the search keeps the same eleven in 506 of the 918 team-matches of 2025, as expected from models that differ.)
- Table 5 (R4 and R4b) from these recomputed dumps: 41 of the 42 values identical. In the linear-model row net move is
  +0.579 instead of +0.580, because of the one tied team-match of 2025 above; its points per overlapping starter (without
  fixed effects, R4b) is +0.039 from both. From the saved dumps, as for the paper, R4 and R4b give all 42 values exactly
  (`ppo_nofe.json` equals the run behind the paper to the last digit).

Evaluation, examples and figures (from the saved models, predictions and dumps): Tables 3, 4, 5 and E1 (Table 4 from the saved
test predictions of the final model and of its four retrained versions), the data counts (Tables 1 and A1 and Section 3.1,
after the matches the model leaves out),
the examples and figure data of Sections 5 and 6 (`figures/data_auxdfrn/`: all files byte-identical to those behind the
paper), the Figure 4 example, the player phase points of Figure 8 and the check of Section 5.5 were all rerun. All ten figures
(1-9 and B1) were redrawn with their final scripts: the PNG and SVG files are byte-identical to those in the paper.

### Not rerun

- D1-D3 (phase labels, phase points, input tensor, player targets) and the phase classifier (README steps 1-4): data preparation
  from the licensed raw data that runs for hours; their saved outputs are the inputs of every step that was rerun. The
  classifier scores of Section 3.1 were read from its saved check table.
- M2 (training of the four versions of Table 4: without match conditions, team records, tracking data or event data): their saved test predictions
  were used; M1 shows that a training run reproduces.
- R1 grid and M7 grid (the recommender constants and the HIGFormer settings chosen by grid search): their choices
  (`grid/best_const.json`, `select.json`, `hig_tuned/*.json`) were read from the saved outputs.
- The optional ablations of README step 6 are not in the paper and were not checked.


## Steps

Commands run from the release root unless a folder is given; `<DATA>` = `DATA_ROOT`. Every recommender step uses
`AUXTAG=auxdfrn AUXSRC=points_v3_auxd AUXABL=points_v3_auxd_abl` (set by `frn/post_frn.sh`, `frn/run_story_frn.py` and
`runtime_final.py`; set them by hand for the other commands).

| ID | What | Command | Main outputs | Rerun in this check |
|---|---|---|---|---|
| D1 | Phase labels and phase points | `pipe/labels/run_after_phase.sh`, `run_merge.sh`, `run_fix.sh`, `pipe/fix1119/run_bundle.sh` (README step 3) | `<DATA>/pipe/labels26/{points_clear,games,lineups}.parquet`, `check/merge.csv` | no (1) |
| D2 | Input tensor | `pipe/tensor/build_v3.py` (README step 4) | `<DATA>/pipe/tensor_v3_prov1119/` | no (1) |
| D3 | Player auxiliary targets | `pipe/player_points/final_build.py`, `pipe/model/def_targets.py` | `<DATA>/pipe/player_phase_points/final_vaep_def/` | no (1) |
| M1 | Final model: grid of the auxiliary weight and learning rate (seed 0), then five seeds, test seasons 2025 (A) and 2026 (B) | `cd pipe/model && bash auxd_run.sh` | `<DATA>/pipe/model/points_v3_auxd/{A,B}_aux/` (`result.json`, `pred_test.parquet`, `seed*.pt`) | yes, both seasons: bit-identical |
| M2 | Versions of Table 4: w/o match conditions, w/o team records, w/o tracking data, w/o event data | `cd pipe/model && bash auxd_abl.sh && bash auxd_abl2.sh && bash auxd_abl3.sh && bash auxd_abl5d.sh` (`train_points_def_abl5.py --abl5 events`) | `<DATA>/pipe/model/points_v3_auxd_abl/` (`{A,B}_nomc`, `_notr`, `_notrkall`), `<DATA>/pipe/model/points_v3_auxd_abl5/` (`{A,B}_events`) | no (2) |
| M3 | Table 3 | `cd pipe/model && python table3_teamseason.py` | `plan/results_table3_teamseason.md` | yes |
| M4 | Table E1 (our model by phase, per team-match and per team-season, attacking and defending side) | `cd pipe/model && python notrkall_report.py` | `plan/notrkall_result.{md,json}` | yes |
| M4b | Table 4 (R² of D of our model and its four versions) | `cd pipe/model && python abl5_report.py` | `plan/abl5_result.{md,json}` | yes |
| M6 | Baselines of Table 3 and their constants for the recommender | `cd pipe/recommend/baselines && python table2_morning.py --test A --root <DATA>/pipe/model/points_v3/root --tensor-dir <DATA>/pipe/tensor_v3_prov1119 --splits <DATA>/pipe/model/points_v3/A_full/splits.json --out <DATA>/pipe/recommend/baselines` (and `--test B` with `B_full`) | `<DATA>/pipe/recommend/baselines/{A,B}_pred.parquet` (= `points_v3/table2/`), `{A,B}_fit.pkl` | yes: identical |
| M7 | HIGFormer: validation grid, final models | `cd pipe/model && bash hig_morning.sh` (grid); `cd pipe/recommend/higformer && bash run_train.sh` | `<DATA>/pipe/model/points_v3/hig_tuned/`, `<DATA>/pipe/recommend/higformer/{A,B}_higformer.parquet`, `model_{A,B}.pt` | final models only (not the grid): not bit-identical, see above |
| R1 | Recommender constants (grid on the training seasons) | `pipe/recommend/run_grid.sh`, `run_grid_best.sh`, `run_grid_nat2.sh` | `<DATA>/pipe/recommend/grid/best_const.json` | no (2) |
| R2 | Recommendations before the foreign-player correction | `pipe/recommend_auxv/run_rec.sh` (`AUXTAG=auxd`) | `<DATA>/pipe/recommend_auxd/rec_grid_auxd/` | replaced by R3 on every team-match (3) |
| R3 | Final recommendations (league foreign-player rule) | `cd pipe/recommend_auxv/frn && python rec_run_frn.py --families <f> --check 12` for prop, prop_notrk, vaepsum, mins, rapm, linear, linear_notrk | `<DATA>/pipe/recommend_auxdfrn/rec_grid_auxdfrn/` | yes, on every test team-match |
| R3b | Team-Builder and HIGFormer rows of Table 5 | `cd pipe/recommend && python rec_run.py --part test --const conv --families teambuilder`; `cd pipe/recommend/higformer && bash run_t2.sh` | `<DATA>/pipe/recommend/rec/{teambuilder,higformer}_{2025,2026}.pkl` | yes: bit-identical (HIGFormer search with the saved models) |
| R4 | Table 5 | `python pipe/recommend/evalc/evalc.py --rec-dir <DATA>/pipe/recommend_auxdfrn/rec_grid_auxdfrn --out <DATA>/pipe/recommend_auxdfrn/evalc --tag table3_auxdfrn --nboot 2000 --nperm 200` | `<DATA>/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.{csv,json}` | yes: from the saved and from the recomputed dumps |
| R4b | Table 5, points per overlapping starter (without team-season fixed effects) | `python pipe/recommend/evalc/ppo_nofe.py --rec-dir <DATA>/pipe/recommend_auxdfrn/rec_grid_auxdfrn --out <DATA>/pipe/recommend_auxdfrn/evalc` | `<DATA>/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | yes: from the saved and from the recomputed dumps |
| R5 | Examples, figure data and absences of Sections 5 and 6 | `cd pipe/recommend_auxv && python frn/run_story_frn.py <s>.py > ../../plan/logs/<s>.out` for story_anyang35, story_fig3, story_fig8, story_cards, story_v63, fig_data_aux, run_absence, absence_summary_aux, fig5_data_aux (the rest of `frn/post_frn.sh`) and story_fig4_levels (Section 5.2) | `figures/data_auxdfrn/`, `plan/logs/` | yes |
| R7 | Figure 4 (Ulsan, three rounds) | `cd pipe/recommend_auxv/frn && python opp_examples_triple_detail.py 2025:2354:165326:165386:206638` | `<DATA>/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | yes |
| P1 | Data counts (Tables 1 and A1 and Section 3.1 after the matches the model leaves out, `exclude_v3.csv`) | `python paper/data_numbers.py` | `plan/data_numbers.json` | yes |
| P2 | Player phase points (Figure 8, Section 5.5) | `cd pipe/player_points/pred_auxd && python make_pred.py`; `python pipe/player_points/final_count.py`; `AUXTAG=auxd python pipe/recommend_auxv/fig6_data_tag.py` | `<DATA>/pipe/player_phase_points/pred_auxd/`, `final/fig6_players_*.csv`, `figures/data_auxd/fig6_players_all.csv` | yes |
| P3 | Check of the sentence on strong and weak teams in Section 5.5 | `python paper/fig6_strong_weak_halves.py` (`fig6_strong_weak_thirds.py`: the same with thirds) | printed (`plan/logs/`) | yes |
| PA, PB, PC | Text numbers that no other script prints | `python paper/numbers_A.py`, `numbers_B.py`, `numbers_C.py` (`numbers_B.py` also reads the player phase points of P2 and the input tensor of D2) | `plan/numbers_{A,B,C}.json` | yes |
| F1 | Figure 1 | `cd figures/overview && bash build_v19.sh` | `figures/fig1_v19.{png,svg,pdf}` | yes: PNG and SVG byte-identical |
| F2 | Figure 2 | `cd pipe/labels && python fig2_possessions.py --pick 165428:4640:195,165320:2354:292,165350:316:218`; `cd figures && python fig2.py` | `figures/data/fig2_possessions.csv`, `figures/fig2.*` | yes |
| F3-F9, FB1 | Figures 3-9 and B1 | `cd figures && python <script> > ../plan/logs/<script>.out`: 3 `fig3a_v20.py`, 4 `fig4_ulsan_v11.py`, 5 `fig4_v13.py`, 6 `fig5_v13.py`, 7 `fig7_v12.py`, 8 `fig6_v25.py`, 9 `fig8_v18.py`, B1 `figE1_zones_v2.py`; Figures 3-6, 8 and 9 also read the photos and emblems in `figures/photos/` and `figures/logos/` (not included) | `figures/<script>.{svg,png,pdf}`, `plan/logs/` | yes: PNG and SVG byte-identical |

(1) Data preparation from the licensed raw event and tracking data (hours of computation); its saved outputs are the inputs of
the steps that were rerun. (2) Not rerun for time; the numbers that come from them were read from their saved outputs.
(3) R3 was rerun on every test team-match instead of only on those the foreign-player correction can change, so the rows that
R3 copies from R2 were recomputed too.


## Numbers

Ids: A = Sections 1, 4 and 7 and Appendices D and E (Tables 3, 4, 5, E1); B = Sections 5 and 6 and Figures 3-9; C = Sections 2 and 3
and Appendices A, B, C and F (Tables 1, 2, A1, Figures 1, 2 and B1). `data/` = `DATA_ROOT`, `repo/` = `REPO_ROOT`.
Some keys contain the Korean row or column labels that the scripts write into their output tables.

| ID | Where | Paper | Step | Output | Key | Check |
|---|---|---|---|---|---|---|
| A-001 | 1 Introduction: K League data from 2024 to 2026 | 2024 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\((\d+),\), \d+\)` | match (code) |
| A-002 | 1 Introduction: K League data from 2024 to 2026 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-003 | 1 Introduction: on the 2025 and 2026 seasons | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-004 | 1 Introduction: on the 2025 and 2026 seasons | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-005 | 1 Introduction: average out-of-sample R2 of our model | 0.203 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-006 | 1 Introduction: best of six baselines (linear model) | 0.128 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-007 | 1 Introduction: more league points per additional starter in common | 0.052 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `prop/nofe/avg/est` | match (rerun) |
| A-008 | 1 Contributions: evidence from K League 2024 to 2026 | 2024 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\((\d+),\), \d+\)` | match (code) |
| A-009 | 1 Contributions: evidence from K League 2024 to 2026 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-010 | 4.1: the 2025 season with a model trained on 2024 | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-011 | 4.1: the 2025 season with a model trained on 2024 | 2024 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\((\d+),\), \d+\)` | match (code) |
| A-012 | 4.1: the 2026 season with one trained on 2024-25 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-013 | 4.1: the 2026 season with one trained on 2024-25 | 2024 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\((\d+), \d+\), \d+\)` | match (code) |
| A-014 | 4.1: the 2026 season with one trained on 2024-25 | 25 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d\d(\d\d)\), \d+\)` | match (code) |
| A-015 | 4.1: 918 team-matches of 2025 | 918 | P1 | `repo/plan/data_numbers.json` | `test_matches/2025 (x2)` | match (rerun) |
| A-016 | 4.1: team-matches of 2025 | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-017 | 4.1: the 914 of 2026 | 914 | P1 | `repo/plan/data_numbers.json` | `test_matches/2026 (x2)` | match (rerun) |
| A-018 | 4.1: the 914 of 2026 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-019 | 4.1: our model reaches 0.203 for D | 0.203 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-020 | 4.1: 0.128 for the linear model, the best baseline | 0.128 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-021 | 4.1: 0.051 for HIGFormer | 0.051 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| HIGFormer \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-022 | 4.1: R2 of D over team-season averages, our model | 0.671 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-023 | 4.1: team-season averages, linear model | 0.420 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-024 | Table 3 caption: mean of the 2025 and 2026 seasons | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-025 | Table 3 caption: mean of the 2025 and 2026 seasons | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-026 | Table 3: Home intercept only, per team-match | 0.034 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 홈 절편만 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-027 | Table 3: Home intercept only, per team-season | 0.002 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 홈 절편만 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-028 | Table 3: Past VAEP sum, per team-match | 0.067 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 VAEP 합 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-029 | Table 3: Past VAEP sum, per team-season | 0.362 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 VAEP 합 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-030 | Table 3: Past minutes sum, per team-match | 0.037 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 출전 시간 합 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-031 | Table 3: Past minutes sum, per team-season | 0.020 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 출전 시간 합 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-032 | Table 3: RAPM, per team-match | 0.064 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| RAPM \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-033 | Table 3: RAPM, per team-season | 0.148 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| RAPM \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-034 | Table 3: Linear model, per team-match | 0.128 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-035 | Table 3: Linear model, per team-season | 0.420 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-036 | Table 3: HIGFormer, per team-match | 0.051 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| HIGFormer \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-037 | Table 3: HIGFormer, per team-season | 0.050 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| HIGFormer \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-038 | Table 3: Ours, per team-match | 0.203 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-039 | Table 3: Ours, per team-season | 0.671 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-040 | 4.1: the linear model ... reaches | 0.128 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-041 | 4.1: RAPM ... too few matches per player in a season to go beyond | 0.064 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| RAPM \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-042 | 4.1: the baselines that ignore the opponent's players, past VAEP ... reach | 0.067 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 VAEP 합 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-043 | 4.1: ... and past minutes reach | 0.037 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 출전 시간 합 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-044 | 4.1: HIGFormer, which scores a whole roster with one number per match, reaches | 0.051 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| HIGFormer \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-045 | 4.1: without tracking data it loses the 21 tracking rows | 21 | PC | `repo/plan/numbers_C.json` | `tensor/rows_by_family/T` | match (rerun) |
| A-046 | 4.1: without event data the 51 event and goalkeeper rows are left empty | 51 | PC | `repo/plan/numbers_C.json` | `tensor/event_and_goalkeeper_rows` | match (rerun) |
| A-047 | 4.1: removing match conditions lowers R2 of D per team-match to | 0.148 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ match\ conditions \\| [^\|]+ \\| [^\|]+ \\| ([−0-9.-]+) \\|` | match (rerun) |
| A-048 | 4.1: removing team records lowers R2 of D per team-match to | 0.172 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ team\ records \\| [^\|]+ \\| [^\|]+ \\| ([−0-9.-]+) \\|` | match (rerun) |
| A-049 | 4.1: removing tracking data lowers R2 of D per team-match to | 0.163 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ tracking\ data \\| [^\|]+ \\| [^\|]+ \\| ([−0-9.-]+) \\|` | match (rerun) |
| A-050 | 4.1: removing event data lowers R2 of D per team-match to | 0.198 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ event\ data \\| [^\|]+ \\| [^\|]+ \\| ([−0-9.-]+) \\|` | match (rerun) |
| A-051 | 4.1: removing match conditions lowers R2 of D over team-season averages to | 0.656 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ match\ conditions \\|(?: [^\|]+ \\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-052 | 4.1: removing team records lowers R2 of D over team-season averages to | 0.502 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ team\ records \\|(?: [^\|]+ \\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-053 | 4.1: removing tracking data lowers R2 of D over team-season averages to | 0.471 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ tracking\ data \\|(?: [^\|]+ \\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-054 | 4.1: removing event data lowers R2 of D over team-season averages to | 0.664 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ event\ data \\|(?: [^\|]+ \\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-055 | Table 4: Ours, per team-match | 0.203 | M4b | `repo/plan/abl5_result.md` | `re:^\\| Ours \\| [^\|]+ \\| [^\|]+ \\| ([−0-9.-]+) \\|` | match (rerun) |
| A-056 | Table 4: Ours, per team-season | 0.671 | M4b | `repo/plan/abl5_result.md` | `re:^\\| Ours \\|(?: [^\|]+ \\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-057 | Table 4: w/o match conditions, per team-match | 0.148 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ match\ conditions \\| [^\|]+ \\| [^\|]+ \\| ([−0-9.-]+) \\|` | match (rerun) |
| A-058 | Table 4: w/o match conditions, per team-season | 0.656 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ match\ conditions \\|(?: [^\|]+ \\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-059 | Table 4: w/o team records, per team-match | 0.172 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ team\ records \\| [^\|]+ \\| [^\|]+ \\| ([−0-9.-]+) \\|` | match (rerun) |
| A-060 | Table 4: w/o team records, per team-season | 0.502 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ team\ records \\|(?: [^\|]+ \\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-061 | Table 4: w/o tracking data, per team-match | 0.163 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ tracking\ data \\| [^\|]+ \\| [^\|]+ \\| ([−0-9.-]+) \\|` | match (rerun) |
| A-062 | Table 4: w/o tracking data, per team-season | 0.471 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ tracking\ data \\|(?: [^\|]+ \\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-063 | Table 4: w/o event data, per team-match | 0.198 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ event\ data \\| [^\|]+ \\| [^\|]+ \\| ([−0-9.-]+) \\|` | match (rerun) |
| A-064 | Table 4: w/o event data, per team-season | 0.664 | M4b | `repo/plan/abl5_result.md` | `re:^\\| w/o\ event\ data \\|(?: [^\|]+ \\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-065 | 4.2 Points per overlapping starter: league points 3 (win) | 3 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:self\.PTS\[\(m, h\)\] = (\d+)\.0 if hs > as_` | match (code) |
| A-066 | 4.2 Points per overlapping starter: league points 1 (draw) | 1 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:self\.PTS\[\(m, h\)\] = \d+\.0 if hs > as_ else (\d+)\.0 if hs == as_` | match (code) |
| A-067 | 4.2 Points per overlapping starter: league points 0 (loss) | 0 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:self\.PTS\[\(m, h\)\] = \d+\.0 if hs > as_ else \d+\.0 if hs == as_ else (\d+)\.0` | match (code) |
| A-068 | 4.2 Net move: 200 random substitution sets | 200 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:"--nperm", type=int, default=(\d+)` | match (code) |
| A-069 | 4.2 Flow: npxG difference per 90 minutes | 90 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:d_post / \(T - ton\) \* (\d+)\.0` | match (code) |
| A-070 | 4.2 Flow: entries with t_on >= 15 | 15 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:if not \(ton >= (\d+) and T - ton >= \d+\)` | match (code) |
| A-071 | 4.2 Flow: entries with T - t_on >= 5 | 5 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:if not \(ton >= \d+ and T - ton >= (\d+)\)` | match (code) |
| A-072 | 4.2 Overlap: the mean o_i out of 11 | 11 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:n11 = sum\(len\(R\) != (\d+) for R in Rs\)` | match (code) |
| A-073 | 4.2: 0.052 more league points per match, the most among the seven ways of choosing the eleven | 0.052 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `prop/nofe/avg/est` | match (rerun) |
| A-074 | Table 5 caption: recommendations on the 2025 and 2026 seasons | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-075 | Table 5 caption: recommendations on the 2025 and 2026 seasons | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-076 | Table 5: Past VAEP sum, Pts per overlap | +0.014 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `vaepsum/nofe/avg/est` | match (rerun) |
| A-077 | Table 5: Past VAEP sum, Bring-on | +0.059 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=bring_on#est` | match (rerun) |
| A-078 | Table 5: Past VAEP sum, Take-off | +0.041 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=take_off#est` | match (rerun) |
| A-079 | Table 5: Past VAEP sum, Net move | +0.173 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=net_move#est` | match (rerun) |
| A-080 | Table 5: Past VAEP sum, Flow | +0.015 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=flow#est` | match (rerun) |
| A-081 | Table 5: Past VAEP sum, Overlap | 6.75 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=overlap#est` | match (rerun) |
| A-082 | Table 5: Past minutes sum, Pts per overlap | +0.048 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `mins/nofe/avg/est` | match (rerun) |
| A-083 | Table 5: Past minutes sum, Bring-on | +0.162 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=bring_on#est` | match (rerun) |
| A-084 | Table 5: Past minutes sum, Take-off | +0.211 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=take_off#est` | match (rerun) |
| A-085 | Table 5: Past minutes sum, Net move | +0.861 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=net_move#est` | match (rerun) |
| A-086 | Table 5: Past minutes sum, Flow | +0.037 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=flow#est` | match (rerun) |
| A-087 | Table 5: Past minutes sum, Overlap | 8.29 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=overlap#est` | match (rerun) |
| A-088 | Table 5: Team-Builder, Pts per overlap | +0.045 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `teambuilder/nofe/avg/est` | match (rerun) |
| A-089 | Table 5: Team-Builder, Bring-on | +0.096 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=bring_on#est` | match (rerun) |
| A-090 | Table 5: Team-Builder, Take-off | −0.078 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=take_off#est` | match (rerun) |
| A-091 | Table 5: Team-Builder, Net move | −0.171 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=net_move#est` | match (rerun) |
| A-092 | Table 5: Team-Builder, Flow | +0.024 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=flow#est` | match (rerun) |
| A-093 | Table 5: Team-Builder, Overlap | 6.26 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=overlap#est` | match (rerun) |
| A-094 | Table 5: RAPM, Pts per overlap | +0.013 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `rapm/nofe/avg/est` | match (rerun) |
| A-095 | Table 5: RAPM, Bring-on | +0.054 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=bring_on#est` | match (rerun) |
| A-096 | Table 5: RAPM, Take-off | +0.085 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=take_off#est` | match (rerun) |
| A-097 | Table 5: RAPM, Net move | +0.420 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=net_move#est` | match (rerun) |
| A-098 | Table 5: RAPM, Flow | +0.018 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=flow#est` | match (rerun) |
| A-099 | Table 5: RAPM, Overlap | 7.10 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=overlap#est` | match (rerun) |
| A-100 | Table 5: Linear model, Pts per overlap | +0.039 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `linear/nofe/avg/est` | match (rerun) |
| A-101 | Table 5: Linear model, Bring-on | +0.121 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=bring_on#est` | match (rerun) |
| A-102 | Table 5: Linear model, Take-off | +0.166 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=take_off#est` | match (rerun) |
| A-103 | Table 5: Linear model, Net move | +0.580 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=net_move#est` | match (rerun) |
| A-104 | Table 5: Linear model, Flow | +0.027 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=flow#est` | match (rerun) |
| A-105 | Table 5: Linear model, Overlap | 7.81 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=overlap#est` | match (rerun) |
| A-106 | Table 5: HIGFormer, Pts per overlap | −0.107 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `higformer/nofe/avg/est` | match (rerun) |
| A-107 | Table 5: HIGFormer, Bring-on | +0.063 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=bring_on#est` | match (rerun) |
| A-108 | Table 5: HIGFormer, Take-off | +0.107 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=take_off#est` | match (rerun) |
| A-109 | Table 5: HIGFormer, Net move | +0.582 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=net_move#est` | match (rerun) |
| A-110 | Table 5: HIGFormer, Flow | +0.012 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=flow#est` | match (rerun) |
| A-111 | Table 5: HIGFormer, Overlap | 8.30 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=overlap#est` | match (rerun) |
| A-112 | Table 5: Ours, Pts per overlap | +0.052 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `prop/nofe/avg/est` | match (rerun) |
| A-113 | Table 5: Ours, Bring-on | +0.112 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=bring_on#est` | match (rerun) |
| A-114 | Table 5: Ours, Take-off | +0.142 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=take_off#est` | match (rerun) |
| A-115 | Table 5: Ours, Net move | +0.484 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=net_move#est` | match (rerun) |
| A-116 | Table 5: Ours, Flow | +0.052 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=flow#est` | match (rerun) |
| A-117 | Table 5: Ours, Overlap | 7.68 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=overlap#est` | match (rerun) |
| A-118 | 4.2: our model leads in two of the five columns other than Overlap | 2 | PA | `repo/plan/numbers_A.json` | `table4_marked_columns_led_by_ours` | match (rerun) |
| A-119 | 4.2: npxG difference per 90 minutes rose | 90 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:d_post / \(T - ton\) \* (\d+)\.0` | match (code) |
| A-120 | 4.2: rose by 0.052 more than after other substitutes | 0.052 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=flow#est` | match (rerun) |
| A-121 | 7 Conclusion: average R2 of 0.203 | 0.203 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-122 | 7 Conclusion: 0.052 more league points per match | 0.052 | R4b | `data/pipe/recommend_auxdfrn/evalc/ppo_nofe.json` | `prop/nofe/avg/est` | match (rerun) |
| A-123 | App. D: ridge penalties chosen on the last 20% of training matches by date | 20% | PA | `repo/plan/numbers_A.json` | `val_share/A (x100)` | match (rerun) |
| A-124 | App. D Past VAEP sum: VAEP per 90 minutes | 90 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:\(\(w \* m\[:k\]\)\.sum\(\) \+ M0\) \* (\d+)\.0` | match (code) |
| A-125 | App. D Past VAEP sum: 45-day half-life | 45 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:^HL, M0 = (\d+)\.0, \d+\.0` | match (code) |
| A-126 | App. D Past VAEP sum: shrunk toward the league mean by 450 minutes | 450 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:^HL, M0 = \d+\.0, (\d+)\.0` | match (code) |
| A-127 | App. D Linear model: 45-day half-life | 45 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:^HL, M0 = (\d+)\.0, \d+\.0` | match (code) |
| A-128 | App. D Linear model: first 20 principal components | 20 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:PCA\(n_components=(\d+), random_state=0\)` | match (code) |
| A-129 | App. D HIGFormer: settings chosen on the last 20% of training matches | 20% | PA | `repo/plan/numbers_A.json` | `val_share/A (x100)` | match (rerun) |
| A-130 | App. D HIGFormer: R2 averaged over two seeds | 2 | M7 | `repo/pipe/model/higformer_points.py` | `re:for seed in range\((\d+)\):` | match (code) |
| A-131 | App. D HIGFormer: from 81 combinations | 81 | M7 | `repo/pipe/model/higformer_points.py` | `re:\((\d+) settings\)` | match (code) |
| A-132 | App. D HIGFormer grid: first-stage patience (8, 12 or 16) | 8 | M7 | `repo/pipe/model/higformer_points.py` | `re:for pat1 in \((\d+), \d+, \d+\)` | match (code) |
| A-133 | App. D HIGFormer grid: first-stage patience (8, 12 or 16) | 12 | M7 | `repo/pipe/model/higformer_points.py` | `re:for pat1 in \(\d+, (\d+), \d+\)` | match (code) |
| A-134 | App. D HIGFormer grid: first-stage patience (8, 12 or 16) | 16 | M7 | `repo/pipe/model/higformer_points.py` | `re:for pat1 in \(\d+, \d+, (\d+)\)` | match (code) |
| A-135 | App. D HIGFormer grid: second-stage learning rate | 0.0003 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\(([^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-136 | App. D HIGFormer grid: second-stage learning rate | 0.001 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), ([^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-137 | App. D HIGFormer grid: second-stage learning rate | 0.003 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), ([^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-138 | App. D HIGFormer grid: weight decay | 0.001 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \(([^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-139 | App. D HIGFormer grid: weight decay | 0.01 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), ([^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-140 | App. D HIGFormer grid: weight decay | 0.1 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), ([^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-141 | App. D HIGFormer grid: dropout | 0.1 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \(([^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-142 | App. D HIGFormer grid: dropout | 0.3 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), ([^,]+), (?:[^)]+)\)\)` | match (code) |
| A-143 | App. D HIGFormer grid: dropout | 0.5 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), ([^)]+)\)\)` | match (code) |
| A-144 | App. D HIGFormer: the chosen settings are trained with five seeds | 5 | M7 | `data/pipe/recommend/higformer/A_higformer.json` | `seeds` | match (rerun) |
| A-145 | App. D HIGFormer: makes up to three swaps, one player at a time | 3 | R3b | `repo/pipe/recommend/higformer/t2_swap.py` | `re:for _ in range\((\d+)\):` | match (code) |
| A-146 | App. E: 26 team-seasons in 2025 | 26 | P1 | `repo/plan/data_numbers.json` | `test_team_seasons/2025` | match (rerun) |
| A-147 | App. E: team-seasons in 2025 | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-148 | App. E: and 29 in 2026 | 29 | P1 | `repo/plan/data_numbers.json` | `test_team_seasons/2026` | match (rerun) |
| A-149 | App. E: and 29 in 2026 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-150 | Table E1 per team-match: Ours, Build-up attack | 0.025 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){0}([−0-9.-]+)` | match (rerun) |
| A-151 | Table E1 per team-match: Ours, Build-up defense | 0.025 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){0}([−0-9.-]+)` | match (rerun) |
| A-152 | Table E1 per team-match: Ours, Create attack | 0.138 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){1}([−0-9.-]+)` | match (rerun) |
| A-153 | Table E1 per team-match: Ours, Create defense | 0.138 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){1}([−0-9.-]+)` | match (rerun) |
| A-154 | Table E1 per team-match: Ours, Finish attack | 0.102 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){2}([−0-9.-]+)` | match (rerun) |
| A-155 | Table E1 per team-match: Ours, Finish defense | 0.102 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){2}([−0-9.-]+)` | match (rerun) |
| A-156 | Table E1 per team-match: Ours, Transition attack | 0.033 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){3}([−0-9.-]+)` | match (rerun) |
| A-157 | Table E1 per team-match: Ours, Transition defense | 0.033 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){3}([−0-9.-]+)` | match (rerun) |
| A-158 | Table E1 per team-match: Ours, Set play attack | 0.026 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){4}([−0-9.-]+)` | match (rerun) |
| A-159 | Table E1 per team-match: Ours, Set play defense | 0.026 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){4}([−0-9.-]+)` | match (rerun) |
| A-160 | Table E1 per team-match: Ours, Diff. D | 0.203 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\| (?:[^\|·]+ · ){5}([−0-9.-]+)` | match (rerun) |
| A-161 | Table E1 per team-season: Ours, Build-up attack | 0.631 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){1} (?:[^\|·]+ · ){0}([−0-9.-]+)` | match (rerun) |
| A-162 | Table E1 per team-season: Ours, Build-up defense | 0.262 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){2} (?:[^\|·]+ · ){0}([−0-9.-]+)` | match (rerun) |
| A-163 | Table E1 per team-season: Ours, Create attack | 0.644 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){1} (?:[^\|·]+ · ){1}([−0-9.-]+)` | match (rerun) |
| A-164 | Table E1 per team-season: Ours, Create defense | 0.531 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){2} (?:[^\|·]+ · ){1}([−0-9.-]+)` | match (rerun) |
| A-165 | Table E1 per team-season: Ours, Finish attack | 0.616 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){1} (?:[^\|·]+ · ){2}([−0-9.-]+)` | match (rerun) |
| A-166 | Table E1 per team-season: Ours, Finish defense | 0.583 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){2} (?:[^\|·]+ · ){2}([−0-9.-]+)` | match (rerun) |
| A-167 | Table E1 per team-season: Ours, Transition attack | 0.496 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){1} (?:[^\|·]+ · ){3}([−0-9.-]+)` | match (rerun) |
| A-168 | Table E1 per team-season: Ours, Transition defense | 0.396 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){2} (?:[^\|·]+ · ){3}([−0-9.-]+)` | match (rerun) |
| A-169 | Table E1 per team-season: Ours, Set play attack | 0.073 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){1} (?:[^\|·]+ · ){4}([−0-9.-]+)` | match (rerun) |
| A-170 | Table E1 per team-season: Ours, Set play defense | 0.035 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){2} (?:[^\|·]+ · ){4}([−0-9.-]+)` | match (rerun) |
| A-171 | Table E1 per team-season: Ours, Diff. D | 0.671 | M4 | `repo/plan/notrkall_result.md` | `re:^\\| Ours \\|(?:[^\|]*\\|){3} ([−0-9.-]+) \\|` | match (rerun) |
| B-001 | 5 text: test seasons | 2025 | PB | `repo/plan/numbers_B.json` | `common/test_seasons/0` | match (rerun) |
| B-002 | 5 text: test seasons | 2026 | PB | `repo/plan/numbers_B.json` | `common/test_seasons/1` | match (rerun) |
| B-003 | 5.1 text: Gangwon's recommended formation | 4-4-2 | R5 | `repo/figures/data_auxdfrn/story_fig3.json` | `rec_shape` | match (rerun) |
| B-004 | 5.1 text: date of Gangwon vs. FC Anyang | March 15, 2026 | PB | `repo/plan/numbers_B.json` | `s51/gangwon_anyang_date` | match (rerun) |
| B-005 | Figure 3 caption: three opponents | 3 | PB | `repo/plan/numbers_B.json` | `s51/n_opponents` | match (rerun) |
| B-006 | Figure 3: formation of the eleven | 4-4-2 | R5 | `repo/figures/data_auxdfrn/story_fig3.json` | `rec_shape` | match (rerun) |
| B-007 | Figure 3: Gangwon create points vs. FC Anyang | +51.6 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4654#us_cr` | match (rerun) |
| B-008 | Figure 3: Gangwon create points vs. Jeju SK FC | +58.6 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4641#us_cr` | match (rerun) |
| B-009 | Figure 3: Gangwon create points vs. Incheon United | +42.3 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4646#us_cr` | match (rerun) |
| B-010 | Figure 3: points difference vs. FC Anyang | +41.73 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4654#D` | match (rerun) |
| B-011 | Figure 3: points difference vs. Jeju SK FC | +49.59 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4641#D` | match (rerun) |
| B-012 | Figure 3: points difference vs. Incheon United | +25.21 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4646#D` | match (rerun) |
| B-013 | 5.1 text: the three opponents defend differently | 3 | PB | `repo/plan/numbers_B.json` | `s51/n_opponents` | match (rerun) |
| B-014 | 5.1 text: season in which Anyang let through the most create points per match in K League 1 | 2025 | PB | `repo/plan/numbers_B.json` | `s51/season_anyang_most_create_conceded_k1` | match (rerun) |
| B-015 | 5.1 text: Jeju's create points let through per match in its first 2026 matches | 55 | PB | `repo/plan/numbers_B.json` | `s51/jeju_2026_create_conceded_per_match` | match (rerun) |
| B-016 | 5.1 text: Jeju's first two matches of 2026 | 2 | PB | `repo/plan/numbers_B.json` | `s51/jeju_2026_matches_before` | match (rerun) |
| B-017 | 5.1 text: season of Jeju's first two matches | 2026 | PB | `repo/paper/numbers_B.py` | `re:j = P\[\(P\.season == (\d+)\) & \(P\.league == K1\) & \(P\.team_id == JEJU\)` | match (code) |
| B-018 | 5.1 text: Jeju's record of create points let through | 55 | PB | `repo/plan/numbers_B.json` | `s51/opp_create_conceded_record/Jeju` | match (rerun) |
| B-019 | 5.1 text: Anyang's record of create points let through | 48 | PB | `repo/plan/numbers_B.json` | `s51/opp_create_conceded_record/Anyang` | match (rerun) |
| B-020 | 5.1 text: Incheon's record of create points let through | 29 | PB | `repo/plan/numbers_B.json` | `s51/opp_create_conceded_record/Incheon` | match (rerun) |
| B-021 | 5.1 text: Gangwon's predicted points difference vs. Jeju | +49.6 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4641#D` | match (rerun) |
| B-022 | 5.1 text: Gangwon's predicted points difference vs. Anyang | +41.7 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4654#D` | match (rerun) |
| B-023 | 5.1 text: Gangwon's predicted points difference vs. Incheon | +25.2 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4646#D` | match (rerun) |
| B-024 | 5.1 text: creative midfielder worth more vs. Jeju than vs. Incheon | ~40% | PB | `repo/plan/numbers_B.json` | `s51/create_more_than_incheon_pct/Jeju` | match (rerun) |
| B-025 | 5.1 text: creative midfielder worth more vs. Anyang than vs. Incheon | ~20% | PB | `repo/plan/numbers_B.json` | `s51/create_more_than_incheon_pct/Anyang` | match (rerun) |
| B-026 | Figure 4 caption: number of opponents | 3 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_n_rounds` | match (rerun) |
| B-027 | Figure 4 caption: season | 2025 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `season` | match (rerun) |
| B-028 | Figure 4: date vs. Suwon FC | March 16, 2025 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/0/date_full` | match (rerun) |
| B-029 | Figure 4: home or away vs. Suwon FC | away | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/0/venue` | match (rerun) |
| B-030 | Figure 4: formation vs. Suwon FC | 4-2-3-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/0/shape` | match (rerun) |
| B-031 | Figure 4: phase card of Lee Hui-gyun, create | +2.23 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/0/card_row` | match (rerun) |
| B-032 | Figure 4: phase card of Lee Hui-gyun, Total | +4.83 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/0/card_total` | match (rerun) |
| B-033 | Figure 4: Suwon FC medium block vs. league mean | −32% | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/0/prof/1 (x-100)` | match (rerun) |
| B-034 | Figure 4: date vs. Gimcheon Sangmu | May 24, 2025 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/1/date_full` | match (rerun) |
| B-035 | Figure 4: home or away vs. Gimcheon Sangmu | home | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/1/venue` | match (rerun) |
| B-036 | Figure 4: formation vs. Gimcheon Sangmu | 4-1-2-2-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/1/shape` | match (rerun) |
| B-037 | Figure 4: phase card of Erick Samuel Farias, defending transition | +0.69 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/1/card_row` | match (rerun) |
| B-038 | Figure 4: phase card of Erick Samuel Farias, Total | +1.68 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/1/card_total` | match (rerun) |
| B-039 | Figure 4: Gimcheon Sangmu transition vs. league mean | +47% | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/1/prof/8 (x100)` | match (rerun) |
| B-040 | Figure 4: date vs. Jeju SK FC | November 30, 2025 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/2/date_full` | match (rerun) |
| B-041 | Figure 4: home or away vs. Jeju SK FC | home | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/2/venue` | match (rerun) |
| B-042 | Figure 4: formation vs. Jeju SK FC | 4-1-2-2-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/2/shape` | match (rerun) |
| B-043 | Figure 4: phase card of Heo Yool, finish | +0.35 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/2/card_row` | match (rerun) |
| B-044 | Figure 4: phase card of Heo Yool, Total | +0.91 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/2/card_total` | match (rerun) |
| B-045 | Figure 4: Jeju SK FC low block vs. league mean | −30% | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/2/prof/2 (x-100)` | match (rerun) |
| B-046 | 5.1 text: season of the Ulsan example | 2025 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `season` | match (rerun) |
| B-047 | 5.1 text: date vs. Suwon FC | March 16 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/0/date` | match (rerun) |
| B-048 | 5.1 text: recommended formation vs. Suwon FC | 4-2-3-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/0/shape` | match (rerun) |
| B-049 | 5.1 text: date vs. Gimcheon Sangmu | May 24 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/1/date` | match (rerun) |
| B-050 | 5.1 text: recommended formation vs. Gimcheon Sangmu | 4-1-2-2-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/1/shape` | match (rerun) |
| B-051 | 5.1 text: date vs. Jeju SK FC | November 30 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/2/date` | match (rerun) |
| B-052 | 5.1 text: recommended formation vs. Jeju SK FC (kept) | 4-1-2-2-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/2/shape` | match (rerun) |
| B-053 | 5.2 text: date | September 9, 2026 | PB | `repo/plan/numbers_B.json` | `s52/date` | match (rerun) |
| B-054 | 5.2 text: Gangwon's league position | 4 | PB | `repo/plan/numbers_B.json` | `s52/gangwon_position_before` | match (rerun) |
| B-055 | 5.2 text: Jeonbuk's league position | 3 | PB | `repo/plan/numbers_B.json` | `s52/jeonbuk_position_before` | match (rerun) |
| B-056 | 5.2 text: Jeonbuk unbeaten run | 4 | PB | `repo/plan/numbers_B.json` | `s52/jeonbuk_unbeaten_run_before` | match (rerun) |
| B-057 | 5.2 text: minute of Jeonbuk's goal | 15 | PB | `repo/plan/numbers_B.json` | `s52/first_goal_minute` | match (rerun) |
| B-058 | 5.2 text: Gangwon's midfielders | 3 | PB | `repo/plan/numbers_B.json` | `s52/gangwon_midfield_starters` | match (rerun) |
| B-059 | 5.2 text: minutes played at the substitution | 55 | PB | `repo/plan/numbers_B.json` | `s52/sub_minutes_played` | match (rerun) |
| B-060 | 5.2 text: signed in January | January |  |  |  | external: transfer record, not in the data |
| B-061 | 5.2 text: the substitute's league goals of the season | 7 | PB | `repo/plan/numbers_B.json` | `s52/sub_goals_2026_before` | match (rerun) |
| B-062 | 5.2 text: of them off the bench | 7 | PB | `repo/plan/numbers_B.json` | `s52/sub_goals_2026_before_from_bench` | match (rerun) |
| B-063 | 5.2 text: equalizer minutes after the substitution | 3 | PB | `repo/plan/numbers_B.json` | `s52/equalizer_minutes_after_sub` | match (rerun) |
| B-064 | 5.2 text: final score | 1–1 | PB | `repo/plan/numbers_B.json` | `s52/final` | match (rerun) |
| B-065 | 5.2 text: change in attack | 3.22 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `att` | match (rerun) |
| B-066 | 5.2 text: change in defense | 0.90 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `dfn (x-1)` | match (rerun) |
| B-067 | 5.2 text: net change | +2.31 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `total` | match (rerun) |
| B-068 | 5.2 text: Gangwon's expected create points with the coach's eleven | 42 | R5 | `repo/plan/logs/story_fig4_levels.out` | `re:^create\s+([0-9.]+)` | match (rerun) |
| B-069 | 5.2 text: Gangwon's expected points with the coach's eleven | 125 | PB | `repo/plan/numbers_B.json` | `s52/gangwon_mu_coach_xi_total` | match (rerun) |
| B-070 | Figure 5: Create | +1.45 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `cr` | match (rerun) |
| B-071 | Figure 5: Set play | +0.77 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `sp` | match (rerun) |
| B-072 | Figure 5: Low block | −0.31 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `lb` | match (rerun) |
| B-073 | Figure 5: Defending set play | −0.49 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `ds` | match (rerun) |
| B-074 | Figure 5: Attack | +3.22 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `att` | match (rerun) |
| B-075 | Figure 5: Defense | −0.90 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `dfn` | match (rerun) |
| B-076 | Figure 5: Total | +2.31 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `total` | match (rerun) |
| B-077 | 5.3 text: test seasons | 2 | PB | `repo/plan/numbers_B.json` | `common/n_test_seasons` | match (rerun) |
| B-078 | 5.3 text: regular starters absent through suspension | 164 | R5 | `repo/figures/data_auxdfrn/absence_summary_aux.json` | `re:"4/5 기준 징계만": \{\s*"threshold": [^,]+,\s*"n": (\d+)` | match (rerun) |
| B-079 | 5.3 text: predicted points difference had they played | 2.68 | R5 | `repo/figures/data_auxdfrn/absence_summary_aux.json` | `re:"4/5 기준 징계만": \{[\s\S]*?"loss_mean": ([0-9.\-]+)` | match (rerun) |
| B-080 | 5.3 text: league points when the coach's replacement was the model's first choice | 0.47 | R5 | `repo/figures/data_auxdfrn/absence_summary_aux.json` | `re:"4/5 기준 징계만": \{[\s\S]*?"agree_pts": \[\s*([0-9.\-]+)` | match (rerun) |
| B-081 | 5.3 text: starts in Jeonbuk's league matches so far | 5 | PB | `repo/plan/numbers_B.json` | `s53/starts_through_red_card_match` | match (rerun) |
| B-082 | 5.3 text: date of the sending-off | March 16, 2025 | PB | `repo/plan/numbers_B.json` | `s53/red_card_date` | match (rerun) |
| B-083 | 5.3 text: score at the sending-off | 2–1 | PB | `repo/plan/numbers_B.json` | `s53/score_at_red_card` | match (rerun) |
| B-084 | 5.3 text: final score vs. Pohang Steelers | 2–2 | PB | `repo/plan/numbers_B.json` | `s53/final_red_card_match` | match (rerun) |
| B-085 | 5.3 text: date of the visit to FC Anyang | March 30 | PB | `repo/plan/numbers_B.json` | `s53/next_match_date` | match (rerun) |
| B-086 | 5.3 text: starts of the coach's pick that season | 1 | PB | `repo/plan/numbers_B.json` | `s53/pick_starts_before` | match (rerun) |
| B-087 | 5.3 text: added by the absent player in the pick's place | 4.64 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/0/total` | match (rerun) |
| B-088 | 5.3 text: of which in the medium block | 1.52 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/0/mb` | match (rerun) |
| B-089 | 5.3 text: of which in create | 1.27 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/0/cr` | match (rerun) |
| B-090 | Figure 6: Han Kook-young | +4.64 | R5 | `repo/figures/data_auxdfrn/absence_examples_morning.csv` | `match_id=165334&team_id=4640&absent_id=62069#loss_total` | match (rerun) |
| B-091 | Figure 6: Bismark Adjei Boateng (coach's pick) | 0.00 | F6 | `repo/figures/fig5_v13.py` | `re:coach=True, ref=False, p=.*?tot=(\d\.\d)\)\]` | match (code) |
| B-092 | Figure 6: Kwon Chang-hoon | −2.71 | R5 | `repo/figures/data_auxdfrn/absence_cands_morning.csv` | `match_id=165334&team_id=4640&absent_id=62069&cand_id=214970#total` | match (rerun) |
| B-093 | 5.3 text: model's rank of the coach's pick | 1 | PB | `repo/plan/numbers_B.json` | `s53/pick_rank` | match (rerun) |
| B-094 | 5.3 text: pick ahead of Kwon Chang-hoon | 2.71 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/1/total (x-1)` | match (rerun) |
| B-095 | 5.3 text: final score at FC Anyang | 1–0 | PB | `repo/plan/numbers_B.json` | `s53/final_next_match` | match (rerun) |
| B-096 | 5.4 text: season of Anyang's K League 2 title | 2024 | PB | `repo/plan/numbers_B.json` | `s54/anyang_k2_title_season` | match (rerun) |
| B-097 | 5.4 text: Anyang's final K League 1 position in 2025 | 8 | PB | `repo/plan/numbers_B.json` | `s54/anyang_k1_2025_final_position` | match (rerun) |
| B-098 | 5.4 text: first K League 1 season | 1 |  |  |  | external: printed 'first'; club history, the data start in 2024 |
| B-099 | 5.4 text: back fours of the coach in 2025 | 27 | PB | `repo/plan/numbers_B.json` | `s54/anyang_2025_back_four` | match (rerun) |
| B-100 | 5.4 text: league matches of Anyang in 2025 | 38 | PB | `repo/plan/numbers_B.json` | `s54/anyang_2025_matches` | match (rerun) |
| B-101 | 5.4 text: season of the 27 of 38 | 2025 | PB | `repo/plan/numbers_B.json` | `s54/anyang_2025_season` | match (rerun) |
| B-102 | 5.4 text: season of the strip | 2026 | PB | `repo/plan/numbers_B.json` | `s54/season` | match (rerun) |
| B-103 | 5.4 text: the coach began with a back three | 3 | PB | `repo/plan/numbers_B.json` | `s54/coach_first_back` | match (rerun) |
| B-104 | 5.4 text: returned to a back four | 4 | PB | `repo/plan/numbers_B.json` | `s54/coach_back_four_from_back` | match (rerun) |
| B-105 | 5.4 text: date of the visit to Gimcheon Sangmu | April 12 | PB | `repo/plan/numbers_B.json` | `s54/coach_back_four_from` | match (rerun) |
| B-106 | 5.4 text: back line of the recommendation | 4 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `re:"seq_rec": "(4)4{34}"` | match (rerun) |
| B-107 | 5.4 text: matches with a recommended back four | 35 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `n_back4` | match (rerun) |
| B-108 | 5.4 text: first match | March 2 | PB | `repo/plan/numbers_B.json` | `s54/first_date` | match (rerun) |
| B-109 | 5.4 text: last match | November 7 | PB | `repo/plan/numbers_B.json` | `s54/last_date` | match (rerun) |
| B-110 | Figure 7 caption: season | 2026 | PB | `repo/plan/numbers_B.json` | `s54/season` | match (rerun) |
| B-111 | Figure 7 caption: league matches | 35 | PB | `repo/plan/numbers_B.json` | `s54/n_matches` | match (rerun) |
| B-112 | Figure 7 caption: dark cells | 3 | F7 | `repo/figures/fig7_v12.py` | `re:if back == (3):` | match (code) |
| B-113 | Figure 7 caption: light cells | 4 | F7 | `repo/figures/fig7_v12.py` | `re:fig\.text\(x, yc, "(4)"` | match (code) |
| B-114 | Figure 7: a back four in all ... matches | 35 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `n_back4` | match (rerun) |
| B-115 | Figure 7: cells of the recommendation (35 matches) | 44444444444444444444444444444444444 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `re:"seq_rec": "(4{35})"` | match (rerun) |
| B-116 | Figure 7: cells of the coach (35 matches) | 33333344444444444444444444444444444 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `re:"seq_coach": "(3{6}4{29})"` | match (rerun) |
| B-117 | Figure 7: matches of the first period | 6 | PB | `repo/plan/numbers_B.json` | `s54/back_three/n` | match (rerun) |
| B-118 | Figure 7: league points per match, first period | 1.00 | PB | `repo/plan/numbers_B.json` | `s54/back_three/ppm` | match (rerun) |
| B-119 | Figure 7: dates of the first period | Mar 2 – Apr 5 | PB | `repo/plan/numbers_B.json` | `s54/back_three/period` | match (rerun) |
| B-120 | Figure 7: matches of the second period | 29 | PB | `repo/plan/numbers_B.json` | `s54/back_four/n` | match (rerun) |
| B-121 | Figure 7: league points per match, second period | 1.38 | PB | `repo/plan/numbers_B.json` | `s54/back_four/ppm` | match (rerun) |
| B-122 | Figure 7: dates of the second period | Apr 12 – Nov 7 | PB | `repo/plan/numbers_B.json` | `s54/back_four/period` | match (rerun) |
| B-123 | 5.4 text: matches with a back three | 6 | PB | `repo/plan/numbers_B.json` | `s54/back_three/n` | match (rerun) |
| B-124 | 5.4 text: wins with a back three | 1 | PB | `repo/plan/numbers_B.json` | `s54/back_three/w` | match (rerun) |
| B-125 | 5.4 text: draws with a back three | 3 | PB | `repo/plan/numbers_B.json` | `s54/back_three/d` | match (rerun) |
| B-126 | 5.4 text: defeats with a back three | 2 | PB | `repo/plan/numbers_B.json` | `s54/back_three/l` | match (rerun) |
| B-127 | 5.4 text: league points per match with a back three | 1.00 | PB | `repo/plan/numbers_B.json` | `s54/back_three/ppm` | match (rerun) |
| B-128 | 5.4 text: matches with a back four | 29 | PB | `repo/plan/numbers_B.json` | `s54/back_four/n` | match (rerun) |
| B-129 | 5.4 text: wins with a back four | 10 | PB | `repo/plan/numbers_B.json` | `s54/back_four/w` | match (rerun) |
| B-130 | 5.4 text: draws with a back four | 10 | PB | `repo/plan/numbers_B.json` | `s54/back_four/d` | match (rerun) |
| B-131 | 5.4 text: defeats with a back four | 9 | PB | `repo/plan/numbers_B.json` | `s54/back_four/l` | match (rerun) |
| B-132 | 5.4 text: league points per match with a back four | 1.38 | PB | `repo/plan/numbers_B.json` | `s54/back_four/ppm` | match (rerun) |
| B-133 | 5.4 text: the model's back four from the first match | 1 | PB | `repo/plan/numbers_B.json` | `s54/rec_first_back_four_match` | match (rerun) |
| B-134 | 5.4 text: the coach's back four after | 6 | PB | `repo/plan/numbers_B.json` | `s54/coach_matches_before_back_four` | match (rerun) |
| B-135 | 5.5 text: per 90 minutes | 90 | M1 | `repo/pipe/model/train_points_def.py` | `re:np\.maximum\(e\["mins"\], 1e-3\) / (90)\.0\)` | match (code) |
| B-136 | 5.5 text: outfield players | 586 | P2 | `repo/figures/data_auxd/fig6_stats_all.json` | `n` | match (rerun) |
| B-137 | 5.5 text: minimum minutes | 900 | P2 | `repo/pipe/player_points/final_count.py` | `re:a\.minutes >= (\d+)` | match (code) |
| B-138 | 5.5 text: seasons of the map | 2025 | P2 | `repo/pipe/recommend_auxv/fig6_data_tag.py` | `re:for season in \((\d+), \d+\)` | match (code) |
| B-139 | 5.5 text: seasons of the map | 2026 | P2 | `repo/pipe/recommend_auxv/fig6_data_tag.py` | `re:for season in \(\d+, (\d+)\)` | match (code) |
| B-140 | Figure 8 caption: per 90 minutes | 90 | M1 | `repo/pipe/model/train_points_def.py` | `re:np\.maximum\(e\["mins"\], 1e-3\) / (90)\.0\)` | match (code) |
| B-141 | Figure 8 caption: outfield players | 586 | P2 | `repo/figures/data_auxd/fig6_stats_all.json` | `n` | match (rerun) |
| B-142 | Figure 8: legend of minutes | 1,000 | F8 | `repo/figures/fig6_v25.py` | `re:enumerate\(\[(\d+), \d+\]\)` | match (code) |
| B-143 | Figure 8: legend of minutes | 5,000 | F8 | `repo/figures/fig6_v25.py` | `re:enumerate\(\[\d+, (\d+)\]\)` | match (code) |
| B-144 | 5.5 text: Yazan Al-Arab, 2025 Best XI | 2025 |  |  |  | external: league awards |
| B-145 | 5.5 text: Yazan Al-Arab's rank on build-up | 26 | PB | `repo/plan/numbers_B.json` | `s55/yazan_rank_build_up` | match (rerun) |
| B-146 | 5.5 text: of 586 | 586 | PB | `repo/plan/numbers_B.json` | `s55/n_players` | match (rerun) |
| B-147 | 5.5 text: Yazan Al-Arab's rank on create | 14 | PB | `repo/plan/numbers_B.json` | `s55/yazan_rank_create` | match (rerun) |
| B-148 | 5.5 text: Jesse Lingard, captain in 2025 | 2025 |  |  |  | external: club captaincy, not in the data |
| B-149 | 5.5 text: Jesse Lingard's league goals that season | 10 | PB | `repo/plan/numbers_B.json` | `s55/lingard_goals_k1_2025` | match (rerun) |
| B-150 | 5.5 text: Jesse Lingard's rank among midfielders on finish | 2 | PB | `repo/plan/numbers_B.json` | `s55/lingard_rank_finish_mf` | match (rerun) |
| B-151 | 5.5 text: midfielders | 168 | PB | `repo/plan/numbers_B.json` | `s55/n_midfielders` | match (rerun) |
| B-152 | 5.5 text: Park Jin-seop, captain of the 2025 champions | 2025 |  |  |  | external: club captaincy and league title, public record |
| B-153 | 5.5 text: Park Jin-seop's rank among midfielders in the high block | 1 | PB | `repo/plan/numbers_B.json` | `s55/park_rank_high_block_mf` | match (rerun) |
| B-154 | 5.5 text: Park Jin-seop's rank among midfielders in the low block | 2 | PB | `repo/plan/numbers_B.json` | `s55/park_rank_low_block_mf` | match (rerun) |
| B-155 | 5.5 text: Park Jin-seop's rank on tackles won per 90 minutes | 7 | PB | `repo/plan/numbers_B.json` | `s55/park_rank_tackles_won_per90` | match (rerun) |
| B-156 | 5.5 text: of 586 | 586 | PB | `repo/plan/numbers_B.json` | `s55/n_players` | match (rerun) |
| B-157 | 5.5 text: tackles won per 90 minutes | 90 | PB | `repo/paper/numbers_B.py` | `re:/ M \* (90)\.0` | match (code) |
| B-158 | 5.5 text: Pablo Sabbag, the 2025 top scorer | 2025 |  |  |  | external: league awards |
| B-159 | 5.5 text: Pablo Sabbag's league goals | 17 | PB | `repo/plan/numbers_B.json` | `s55/sabbag_goals_k1_2025` | match (rerun) |
| B-160 | 5.5 text: the first top scorer in the club's top-flight history | 1 |  |  |  | external: printed 'the first'; club history |
| B-161 | 5.5 text: Pablo Sabbag's rank on transition | 3 | PB | `repo/plan/numbers_B.json` | `s55/sabbag_rank_transition` | match (rerun) |
| B-162 | 5.5 text: of 586 | 586 | PB | `repo/plan/numbers_B.json` | `s55/n_players` | match (rerun) |
| B-163 | 5.5 text: Pablo Sabbag's rank on finish | 16 | PB | `repo/plan/numbers_B.json` | `s55/sabbag_rank_finish` | match (rerun) |
| B-164 | 6 text: Anyang's league position | 11 | PB | `repo/plan/numbers_B.json` | `s6/anyang_position_before` | match (rerun) |
| B-165 | 6 text: first K League 1 season | 1 |  |  |  | external: printed 'first'; club history |
| B-166 | 6 text: Anyang's losing run | 3 | PB | `repo/plan/numbers_B.json` | `s6/anyang_losing_run_before` | match (rerun) |
| B-167 | 6 text: Daejeon's league position | 3 | PB | `repo/plan/numbers_B.json` | `s6/daejeon_position_before` | match (rerun) |
| B-168 | 6 text: date | August 24, 2025 | PB | `repo/plan/numbers_B.json` | `s6/date` | match (rerun) |
| B-169 | 6 text: coach's formation | 4-1-2-2-1 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `coach_shape` | match (rerun) |
| B-170 | 6 text: league start of the defensive midfielder | 2 | PB | `repo/plan/numbers_B.json` | `s6/dm_starts_through` | match (rerun) |
| B-171 | 6 text: recommended formation | 4-4-2 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `rec_shape` | match (rerun) |
| B-172 | 6 text: starters kept | 7 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `kept` | match (rerun) |
| B-173 | 6 text: starters changed | 4 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `changed` | match (rerun) |
| B-174 | 6 text: predicted points difference gained | 14.96 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `rec_gain` | match (rerun) |
| B-175 | 6 text: worth of the single change | 10.94 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `mo_total` | match (rerun) |
| B-176 | 6 text: rise of Anyang's create points | 7% | PB | `repo/plan/numbers_B.json` | `s6/swap_pct/create` | match (rerun) |
| B-177 | 6 text: rise of Anyang's finish points | 10% | PB | `repo/plan/numbers_B.json` | `s6/swap_pct/finish` | match (rerun) |
| B-178 | 6 text: cut in Daejeon's create points against the medium block | 6% | PB | `repo/plan/numbers_B.json` | `s6/swap_pct/opp_create_medium_block` | match (rerun) |
| B-179 | 6 text: medium block bar | 3.12 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `mo_card/미드 블록` | match (rerun) |
| B-180 | 6 text: Daejeon's expected create points | 51 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_pred.csv` | `xi=감독 11명&team=대전#mu_cr` | match (rerun) |
| B-181 | 6 text: Daejeon's expected points | 128 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_pred.csv` | `xi=감독 11명&team=대전#mu_total` | match (rerun) |
| B-182 | 6 text: three lines of the summary | 3 |  |  |  | external: printed 'three lines'; counts the items of the sentence |
| B-183 | 6 text: formation of the summary | 4-4-2 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `rec_shape` | match (rerun) |
| B-184 | 6 text: Daejeon's first goal | 1 | PB | `repo/plan/numbers_B.json` | `s6/goals/0/minute_n` | match (rerun) |
| B-185 | 6 text: Anyang's equalizer | 45+3′ | PB | `repo/plan/numbers_B.json` | `s6/goals/1/minute` | match (rerun) |
| B-186 | 6 text: recommended players brought on at halftime | 2 | PB | `repo/plan/numbers_B.json` | `s6/rec_ins_on_at_half_time` | match (rerun) |
| B-187 | 6 text: players the recommendation added | 4 | PB | `repo/plan/numbers_B.json` | `s6/rec_ins` | match (rerun) |
| B-188 | 6 text: Anyang's phase points before the change | 71 | PB | `repo/plan/numbers_B.json` | `s6/points_before_change/4654` | match (rerun) |
| B-189 | 6 text: Daejeon's phase points before the change | 69 | PB | `repo/plan/numbers_B.json` | `s6/points_before_change/4657` | match (rerun) |
| B-190 | 6 text: Anyang's phase points after the change | 85 | PB | `repo/plan/numbers_B.json` | `s6/points_after_change/4654` | match (rerun) |
| B-191 | 6 text: Daejeon's phase points after the change | 62 | PB | `repo/plan/numbers_B.json` | `s6/points_after_change/4657` | match (rerun) |
| B-192 | 6 text: Daejeon ahead again | 59′ | PB | `repo/plan/numbers_B.json` | `s6/goals/2/minute` | match (rerun) |
| B-193 | 6 text: Matheus Oliveira's equalizer | 75′ | PB | `repo/plan/numbers_B.json` | `s6/goals/3/minute` | match (rerun) |
| B-194 | 6 text: Matheus Oliveira's winner | 90+2′ | PB | `repo/plan/numbers_B.json` | `s6/goals/4/minute` | match (rerun) |
| B-195 | 6 text: final score | 3–2 | PB | `repo/plan/numbers_B.json` | `s6/final` | match (rerun) |
| B-196 | 6 text: three things the model gives | 3 |  |  |  | external: printed 'the three things'; counts the items of the sentence |
| B-197 | Figure 9 caption: date | August 24, 2025 | PB | `repo/plan/numbers_B.json` | `s6/date` | match (rerun) |
| B-198 | Figure 9: phase card, Create | +2.45 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#cr` | match (rerun) |
| B-199 | Figure 9: phase card, Finish | +1.78 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#fin` | match (rerun) |
| B-200 | Figure 9: phase card, Medium block | +3.12 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#mb` | match (rerun) |
| B-201 | Figure 9: phase card, Total | +10.94 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#total` | match (rerun) |
| B-202 | Figure 9: coach's formation | 4-1-2-2-1 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `coach_shape` | match (rerun) |
| B-203 | Figure 9: Han Ga-ram | off 46′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Han Ga-ram` | match (rerun) |
| B-204 | Figure 9: Yago Cesar | off 77′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Yago Cesar` | match (rerun) |
| B-205 | Figure 9: recommended formation | 4-4-2 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `rec_shape` | match (rerun) |
| B-206 | Figure 9: Kim Jeong-hyeon | on 46′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Kim Jeong-hyeon` | match (rerun) |
| B-207 | Figure 9: Matheus Oliveira (left) | on 46′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Matheus Oliveira` | match (rerun) |
| B-208 | Figure 9: Matheus Oliveira (right) | on 46′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Matheus Oliveira` | match (rerun) |
| B-209 | Figure 9: goal | 75′ | PB | `repo/plan/numbers_B.json` | `s6/goals/3/minute` | match (rerun) |
| B-210 | Figure 9: goal | 90+2′ | PB | `repo/plan/numbers_B.json` | `s6/goals/4/minute` | match (rerun) |
| B-211 | Figure 9: score after goal 1 | 0–1 | PB | `repo/plan/numbers_B.json` | `s6/goals/0/score` | match (rerun) |
| B-212 | Figure 9: score after goal 2 | 1–1 | PB | `repo/plan/numbers_B.json` | `s6/goals/1/score` | match (rerun) |
| B-213 | Figure 9: score after goal 3 | 1–2 | PB | `repo/plan/numbers_B.json` | `s6/goals/2/score` | match (rerun) |
| B-214 | Figure 9: score after goal 4 | 2–2 | PB | `repo/plan/numbers_B.json` | `s6/goals/3/score` | match (rerun) |
| B-215 | Figure 9: score after goal 5 | 3–2 | PB | `repo/plan/numbers_B.json` | `s6/goals/4/score` | match (rerun) |
| B-216 | Figure 9: legend of the time course | five | F9 | `repo/figures/fig8_v18.py` | `re:"Sum of the (five)"` | match (code) |
| C-001 | Front matter · paper ID | 235 |  |  |  | external: submission ID of the conference |
| C-002 | Figure 1 · match vector e_k in R^16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-003 | 3.1 · data from 2024 | 2024 | PC | `repo/plan/numbers_C.json` | `seasons/first` | match (rerun) |
| C-004 | 3.1 · data to 2026 | 2026 | PC | `repo/plan/numbers_C.json` | `seasons/last` | match (rerun) |
| C-005 | 3.1 · matches with provider phase labels | 329 | P1 | `repo/plan/data_numbers.json` | `phase_labelled_matches/total` | match (rerun) |
| C-006 | 3.1 · macro F1 over five classes | 5 | D1 | `repo/pipe/labels/select_lambda.py` | `re:f1 = \[2 \* e\[f"tp\{k\}"\] / max\(2 \* e\[f"tp\{k\}"\] \+ e\[f"fp\{k\}"\] \+ e\[f"fn\{k\}"\], 1\) for k in range\((\d+)\)\]` | match (code) |
| C-007 | 3.1 · classifier macro F1 2024 | 0.835 | D1 | `data/pipe/labels/check/merge.csv` | `경기=2024 정렬(5폴드)&d=1.0#F1_평균` | match (saved output) |
| C-008 | 3.1 · classifier macro F1 2025 | 0.832 | D1 | `data/pipe/labels/check/merge.csv` | `경기=2025 정렬(y24)&d=1.0#F1_평균` | match (saved output) |
| C-009 | 3.1 · classifier macro F1 2026 | 0.823 | D1 | `data/pipe/labels/check/merge.csv` | `경기=2026 정렬(y2425)&d=1.0#F1_평균` | match (saved output) |
| C-010 | 3.1 · possession change: two touches | 2 | D1 | `repo/pipe/labels/attempts.py` | `re:CLEAR_TOUCH, CLEAR_SEC = (\d+), [0-9.]+` | match (code) |
| C-011 | 3.1 · possession change: two seconds | 2 | D1 | `repo/pipe/labels/attempts.py` | `re:CLEAR_TOUCH, CLEAR_SEC = \d+, ([0-9.]+)` | match (code) |
| C-012 | 3.1 · DEFCON in two rows | 2 | PC | `repo/plan/numbers_C.json` | `tensor/groups/offball_defending` | match (rerun) |
| C-013 | 3.1 · tracked matches 2024-25 | 897 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024-25 total/tracked` | match (rerun) |
| C-014 | 3.1 · team-matches 2024-25 | 1,794 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024-25 total/team_matches` | match (rerun) |
| C-015 | 3.1 · possessions 2024-25 | 183,666 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024-25 total/possessions` | match (rerun) |
| C-016 | 3.2 · level 0 (build-up, transition, set play) | 0 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[(\d+), \d+, \d+, \d+, \d+\]\)` | match (code) |
| C-017 | 3.2 · level 1 for create | 1 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, (\d+), \d+, \d+, \d+\]\)` | match (code) |
| C-018 | 3.2 · level 3 for finish | 3 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, (\d+), \d+, \d+\]\)` | match (code) |
| C-019 | 3.2 · shot worth level 6 | 6 | D1 | `repo/pipe/labels/points.py` | `re:^SHOT = (\d+)` | match (code) |
| C-020 | 3.2 · Equation (1) · 6 − h | 6 | D1 | `repo/pipe/labels/points.py` | `re:^SHOT = (\d+)` | match (code) |
| C-021 | 3.2 · build-up straight into finish gives build-up 3 points | 3 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, (\d+), \d+, \d+\]\)` | match (code) |
| C-022 | 3.2 · Figure 2 text · badge +1 | +1 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/0` | match (rerun) |
| C-023 | 3.2 · Figure 2 text · badge +2 | +2 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/1` | match (rerun) |
| C-024 | 3.2 · Figure 2 text · badge +3 | +3 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/2` | match (rerun) |
| C-025 | 3.2 · team points per average match 2024-25 | 117 | P1 | `repo/plan/data_numbers.json` | `table1_mean_total_2024_25_model` | match (rerun) |
| C-026 | 3.2 · of them in create | 41 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25_model/cr` | match (rerun) |
| C-027 | 3.2 · r(D, npxG difference) | 0.70 | P1 | `repo/plan/data_numbers.json` | `r_D_npxg_diff/r` | match (rerun) |
| C-028 | Table 1 · Build-up · level | 0 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[(\d+), \d+, \d+, \d+, \d+\]\)` | match (code) |
| C-029 | Table 1 · Build-up · mean points per team-match | 18.8 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25_model/bu` | match (rerun) |
| C-030 | Table 1 · Create · level | 1 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, (\d+), \d+, \d+, \d+\]\)` | match (code) |
| C-031 | Table 1 · Create · mean points per team-match | 41.0 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25_model/cr` | match (rerun) |
| C-032 | Table 1 · Finish · level | 3 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, (\d+), \d+, \d+\]\)` | match (code) |
| C-033 | Table 1 · Finish · mean points per team-match | 17.9 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25_model/fin` | match (rerun) |
| C-034 | Table 1 · Transition · level | 0 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, \d+, (\d+), \d+\]\)` | match (code) |
| C-035 | Table 1 · Transition · mean points per team-match | 21.3 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25_model/tr` | match (rerun) |
| C-036 | Table 1 · Set play · level | 0 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, \d+, \d+, (\d+)\]\)` | match (code) |
| C-037 | Table 1 · Set play · mean points per team-match | 18.1 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25_model/sp` | match (rerun) |
| C-038 | Figure 2 · badge +1 | +1 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/0` | match (rerun) |
| C-039 | Figure 2 · badge +2 | +2 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/1` | match (rerun) |
| C-040 | Figure 2 · badge +3 | +3 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/2` | match (rerun) |
| C-041 | Figure 2 caption · date March 9, 2025 | March 9, 2025 | PC | `repo/plan/numbers_C.json` | `fig2/date_us` | match (rerun) |
| C-042 | 3.3.1 · w_p one for every starter when predicting | 1 | M1 | `repo/pipe/model/train_points_def.py` | `re:w0\.append\(([0-9.]+) if bool\(r\.started\) else 0\.0\)` | match (code) |
| C-043 | 3.3.1 · record is a 72 × 12 × 10 × 2 tensor · rows | 72 | PC | `repo/plan/numbers_C.json` | `model_sizes/tensor_index/1` | match (rerun) |
| C-044 | 3.3.1 · record is a 72 × 12 × 10 × 2 tensor · zones | 12 | PC | `repo/plan/numbers_C.json` | `model_sizes/tensor_index/2` | match (rerun) |
| C-045 | 3.3.1 · record is a 72 × 12 × 10 × 2 tensor · phases | 10 | PC | `repo/plan/numbers_C.json` | `model_sizes/tensor_index/3` | match (rerun) |
| C-046 | 3.3.1 · record is a 72 × 12 × 10 × 2 tensor · faces | 2 | PC | `repo/plan/numbers_C.json` | `model_sizes/tensor_index/0` | match (rerun) |
| C-047 | 3.3.1 · 72 rows | 72 | PC | `repo/plan/numbers_C.json` | `tensor/rows` | match (rerun) |
| C-048 | 3.3.1 · over 12 pitch zones | 12 | D2 | `repo/pipe/tensor/config.py` | `re:^NZ = (\d+)` | match (code) |
| C-049 | 3.3.1 · ten input phases | 10 | PC | `repo/plan/numbers_C.json` | `tensor/phases` | match (rerun) |
| C-050 | 3.3.1 · two faces | 2 | D2 | `repo/pipe/tensor/assemble.py` | `re:np\.zeros\(\(C, CFG\.NZ, CFG\.NP, (\d+)\), np\.float32\)` | match (code) |
| C-051 | 3.3.1 · three scalars | 3 | M1 | `repo/pipe/model/inputs.py` | `re:sidx = nc \+ np\.arange\((\d+)\)` | match (code) |
| C-052 | 3.3.1 · zones: 12 tactical areas | 12 | D2 | `repo/pipe/tensor/config.py` | `re:^NZ = (\d+)` | match (code) |
| C-053 | Table 2 caption · 72 rows | 72 | PC | `repo/plan/numbers_C.json` | `tensor/rows` | match (rerun) |
| C-054 | Table 2 · Passes · rows | 12 | PC | `repo/plan/numbers_C.json` | `tensor/groups/passes` | match (rerun) |
| C-055 | Table 2 · Crosses and restarts · rows | 10 | PC | `repo/plan/numbers_C.json` | `tensor/groups/crosses_restarts` | match (rerun) |
| C-056 | Table 2 · Receptions, carries, take-ons, bad touches · rows | 5 | PC | `repo/plan/numbers_C.json` | `tensor/groups/receptions_carries_takeons_badtouches` | match (rerun) |
| C-057 | Table 2 · Shots · rows | 3 | PC | `repo/plan/numbers_C.json` | `tensor/groups/shots` | match (rerun) |
| C-058 | Table 2 · Tackles ... blocks · rows | 16 | PC | `repo/plan/numbers_C.json` | `tensor/groups/defensive_actions` | match (rerun) |
| C-059 | Table 2 · Goalkeeper actions · rows | 5 | PC | `repo/plan/numbers_C.json` | `tensor/groups/goalkeeper` | match (rerun) |
| C-060 | Table 2 · Runs · rows | 8 | PC | `repo/plan/numbers_C.json` | `tensor/groups/runs` | match (rerun) |
| C-061 | Table 2 · Passing options · rows | 2 | PC | `repo/plan/numbers_C.json` | `tensor/groups/passing_options` | match (rerun) |
| C-062 | Table 2 · Pressing · rows | 9 | PC | `repo/plan/numbers_C.json` | `tensor/groups/pressing` | match (rerun) |
| C-063 | Table 2 · Off-ball defending · rows | 2 | PC | `repo/plan/numbers_C.json` | `tensor/groups/offball_defending` | match (rerun) |
| C-064 | 3.3.2 · the 72 rows of Table 2 | 72 | PC | `repo/plan/numbers_C.json` | `tensor/rows` | match (rerun) |
| C-065 | 3.3.2 · each over the 12 zones | 12 | D2 | `repo/pipe/tensor/config.py` | `re:^NZ = (\d+)` | match (code) |
| C-066 | 3.3.2 · in each of the ten phases | 10 | PC | `repo/plan/numbers_C.json` | `tensor/phases` | match (rerun) |
| C-067 | 3.3.2 · three scalars | 3 | M1 | `repo/pipe/model/inputs.py` | `re:sidx = nc \+ np\.arange\((\d+)\)` | match (code) |
| C-068 | 3.3.2 · 16-dimensional match vector | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-069 | 3.3.2 · one match becomes a 16-dimensional vector | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-070 | 3.3.3 · up to the last 96 matches | 96 | M1 | `repo/pipe/model/mcommon.py` | `re:^HIST_K = (\d+)` | match (code) |
| C-071 | 3.3.3 · recency weight 2^(−Δt_k/45) | 45 | M1 | `repo/pipe/model/train_npxg.py` | `re:self\.lam = math\.log\(2\) / ([0-9.]+)` | match (code) |
| C-072 | 3.3.3 · learned 16-dimensional vector u | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-073 | 3.3.3 · 16-dimensional embedding E(Δt_k) | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-074 | 3.3.4 · ten phase scores | 10 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.head = nn\.Linear\(h, (\d+)\)` | match (code) |
| C-075 | 3.3.4 · example: attacking score of 0.1 | 0.1 |  |  |  | external: example chosen for the text |
| C-076 | 3.3.4 · about 10% more expected points (exp(0.1) − 1) | ~10 | PC | `repo/plan/numbers_C.json` | `arithmetic/attack_score_0_1_gain (x100)` | match (rerun) |
| C-077 | 3.3.4 · example: defending score of 0.1 | 0.1 |  |  |  | external: example chosen for the text |
| C-078 | 3.3.4 · about 10% fewer opponent points (1 − exp(−0.1)) | ~10 | PC | `repo/plan/numbers_C.json` | `arithmetic/defence_score_0_1_cut (x100)` | match (rerun) |
| C-079 | 3.3.6 · player points in 90 minutes | 90 | M1 | `repo/pipe/model/train_points_def.py` | `re:e\["mins"\], 1e-3\) / ([0-9.]+)\)` | match (code) |
| C-080 | 3.3.7 · validation: last 20% of training matches | 20 | PC | `repo/plan/numbers_C.json` | `splits/2025/val_share (x100)` | match (rerun) |
| C-081 | 3.3.7 · predictions average five seeds | 5 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--seeds (\d+) --player-aux` | match (code) |
| C-082 | A · 2026 covers matches up to (season) | 2026 | PC | `repo/plan/numbers_C.json` | `seasons/last` | match (rerun) |
| C-083 | A · 2026 covers matches up to (date) | November 8 | P1 | `repo/plan/data_numbers.json` | `last_2026_match_date_us` | match (rerun) |
| C-084 | Table A1 · 2024 · K League 1 · matches | 228 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE1/matches` | match (rerun) |
| C-085 | Table A1 · 2024 · K League 1 · tracked | 222 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE1/tracked` | match (rerun) |
| C-086 | Table A1 · 2024 · K League 1 · team_matches | 444 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE1/team_matches` | match (rerun) |
| C-087 | Table A1 · 2024 · K League 1 · possessions | 44,668 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE1/possessions` | match (rerun) |
| C-088 | Table A1 · 2024 · K League 1 · players | 425 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE1/players` | match (rerun) |
| C-089 | Table A1 · 2024 · K League 2 · matches | 234 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE2/matches` | match (rerun) |
| C-090 | Table A1 · 2024 · K League 2 · tracked | 216 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE2/tracked` | match (rerun) |
| C-091 | Table A1 · 2024 · K League 2 · team_matches | 432 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE2/team_matches` | match (rerun) |
| C-092 | Table A1 · 2024 · K League 2 · possessions | 46,021 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE2/possessions` | match (rerun) |
| C-093 | Table A1 · 2024 · K League 2 · players | 456 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024 K-LEAGUE2/players` | match (rerun) |
| C-094 | Table A1 · 2025 · K League 1 · matches | 228 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE1/matches` | match (rerun) |
| C-095 | Table A1 · 2025 · K League 1 · tracked | 225 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE1/tracked` | match (rerun) |
| C-096 | Table A1 · 2025 · K League 1 · team_matches | 450 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE1/team_matches` | match (rerun) |
| C-097 | Table A1 · 2025 · K League 1 · possessions | 45,961 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE1/possessions` | match (rerun) |
| C-098 | Table A1 · 2025 · K League 1 · players | 399 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE1/players` | match (rerun) |
| C-099 | Table A1 · 2025 · K League 2 · matches | 273 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE2/matches` | match (rerun) |
| C-100 | Table A1 · 2025 · K League 2 · tracked | 234 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE2/tracked` | match (rerun) |
| C-101 | Table A1 · 2025 · K League 2 · team_matches | 468 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE2/team_matches` | match (rerun) |
| C-102 | Table A1 · 2025 · K League 2 · possessions | 47,016 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE2/possessions` | match (rerun) |
| C-103 | Table A1 · 2025 · K League 2 · players | 480 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2025 K-LEAGUE2/players` | match (rerun) |
| C-104 | Table A1 · 2026 · K League 1 · matches | 210 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE1/matches` | match (rerun) |
| C-105 | Table A1 · 2026 · K League 1 · tracked | 209 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE1/tracked` | match (rerun) |
| C-106 | Table A1 · 2026 · K League 1 · team_matches | 418 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE1/team_matches` | match (rerun) |
| C-107 | Table A1 · 2026 · K League 1 · possessions | 40,587 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE1/possessions` | match (rerun) |
| C-108 | Table A1 · 2026 · K League 1 · players | 372 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE1/players` | match (rerun) |
| C-109 | Table A1 · 2026 · K League 2 · matches | 256 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE2/matches` | match (rerun) |
| C-110 | Table A1 · 2026 · K League 2 · tracked | 248 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE2/tracked` | match (rerun) |
| C-111 | Table A1 · 2026 · K League 2 · team_matches | 496 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE2/team_matches` | match (rerun) |
| C-112 | Table A1 · 2026 · K League 2 · possessions | 49,852 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE2/possessions` | match (rerun) |
| C-113 | Table A1 · 2026 · K League 2 · players | 522 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2026 K-LEAGUE2/players` | match (rerun) |
| C-114 | Table A1 · 2024–25 · Total · matches | 963 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024-25 total/matches` | match (rerun) |
| C-115 | Table A1 · 2024–25 · Total · tracked | 897 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024-25 total/tracked` | match (rerun) |
| C-116 | Table A1 · 2024–25 · Total · team_matches | 1,794 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024-25 total/team_matches` | match (rerun) |
| C-117 | Table A1 · 2024–25 · Total · possessions | 183,666 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024-25 total/possessions` | match (rerun) |
| C-118 | Table A1 · 2024–25 · Total · players | 1,080 | P1 | `repo/plan/data_numbers.json` | `table_e1_model/2024-25 total/players` | match (rerun) |
| C-119 | B.1 · each of the 12 zones of Figure B1 | 12 | D2 | `repo/pipe/tensor/config.py` | `re:^NZ = (\d+)` | match (code) |
| C-120 | B.1 · 2 × 12 = 24 dimensions · two faces | 2 | D2 | `repo/pipe/tensor/assemble.py` | `re:np\.zeros\(\(C, CFG\.NZ, CFG\.NP, (\d+)\), np\.float32\)` | match (code) |
| C-121 | B.1 · 2 × 12 = 24 dimensions · 12 zones | 12 | D2 | `repo/pipe/tensor/config.py` | `re:^NZ = (\d+)` | match (code) |
| C-122 | B.1 · 2 × 12 = 24 dimensions | 24 | PC | `repo/plan/numbers_C.json` | `model_sizes/zone_map_in` | match (rerun) |
| C-123 | B.1 · zone map: four-dimensional vector | 4 | M1 | `repo/pipe/model/nets.py` | `re:self\.percat = nn\.Linear\(self\.NF \* NB, (\d+)\)` | match (code) |
| C-124 | B.1 · family map: eight-dimensional vector | 8 | M1 | `repo/pipe/model/nets.py` | `re:fw=(\d+), zconv` | match (code) |
| C-125 | B.1 · three family summaries | 3 | PC | `repo/plan/numbers_C.json` | `model_sizes/families` | match (rerun) |
| C-126 | B.1 · family summaries, 24 dimensions | 24 | PC | `repo/plan/numbers_C.json` | `model_sizes/merge_in` | match (rerun) |
| C-127 | B.1 · merge map into 16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-128 | B.1 · 16-dimensional phase gain χ_ψ | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-129 | B.1 · summed over the ten phases | 10 | PC | `repo/plan/numbers_C.json` | `tensor/phases` | match (rerun) |
| C-130 | B.1 · three scalars | 3 | M1 | `repo/pipe/model/inputs.py` | `re:sidx = nc \+ np\.arange\((\d+)\)` | match (code) |
| C-131 | B.1 · scalar map into a 16-dimensional vector | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-132 | B.1 · joined 32-dimensional vector | 32 | PC | `repo/plan/numbers_C.json` | `model_sizes/output_map_in` | match (rerun) |
| C-133 | Figure B1 caption · the 12 zones | 12 | D2 | `repo/pipe/tensor/config.py` | `re:^NZ = (\d+)` | match (code) |
| C-134 | B.1 · two learned side vectors | 2 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.side = nn\.Embedding\((\d+), h\)` | match (code) |
| C-135 | B.1 · two learned 16-dimensional side vectors | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-136 | B.1 · PMA with one learned query | 1 | M1 | `repo/pipe/model/nets.py` | `re:self\.seed = nn\.Parameter\(torch\.randn\(1, (\d+), d\)` | match (code) |
| C-137 | B.1 · MLP returns five numbers | 5 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.g = nn\.Sequential\(nn\.Dropout\(drop\), nn\.Linear\(h, h\), nn\.ReLU\(\), nn\.Linear\(h, (\d+)\)\)` | match (code) |
| C-138 | B.2 · Elo K-factor | 30 | D1 | `repo/pipe/labels/team_terms.py` | `re:HALF, N0, K_ELO, H_ELO = [0-9.]+, [0-9.]+, ([0-9.]+), [0-9.]+` | match (code) |
| C-139 | B.2 · adding 100 points to the home side's rating | 100 | D1 | `repo/pipe/labels/team_terms.py` | `re:HALF, N0, K_ELO, H_ELO = [0-9.]+, [0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-140 | B.2 · ΔElo leaves these 100 points out | 100 | D1 | `repo/pipe/labels/team_terms.py` | `re:HALF, N0, K_ELO, H_ELO = [0-9.]+, [0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-141 | B.2 · formula: weight 2^(−Δt_k/45) (numerator) | 45 | D1 | `repo/pipe/labels/points_eval.py` | `re:; HALF = ([0-9.]+)` | match (code) |
| C-142 | B.2 · formula: weight 2^(−Δt_k/45) (denominator) | 45 | D1 | `repo/pipe/labels/points_eval.py` | `re:; HALF = ([0-9.]+)` | match (code) |
| C-143 | B.2 · weights halve every 45 days | 45 | D1 | `repo/pipe/labels/points_eval.py` | `re:; HALF = ([0-9.]+)` | match (code) |
| C-144 | B.2 · kappa: matches that hold 20 segments | 20 | D1 | `repo/pipe/labels/points_eval.py` | `re:return \{EN\[k\]: ([0-9.]+) / float\(m\[k\]\)` | match (code) |
| C-145 | B.3 · dropout before W_o | 0.2 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--drop", type=float, default=([0-9.]+)` | match (code) |
| C-146 | B.3 · head W_h maps 16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-147 | B.3 · head W_h maps 16 to 10 dimensions | 10 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.head = nn\.Linear\(h, (\d+)\)` | match (code) |
| C-148 | B.3 · one set-attention block | 1 | PC | `repo/plan/numbers_C.json` | `model_sizes/set_attention_blocks` | match (rerun) |
| C-149 | B.3 · four heads | 4 | M1 | `repo/pipe/model/train_points_def.py` | `re:def __init__\(self, PI, h=16, drop=0\.2, heads=(\d+), nf=4, phase_vec` | match (code) |
| C-150 | B.3 · width 16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-151 | B.3 · feed-forward width 32 | 32 | PC | `repo/plan/numbers_C.json` | `model_sizes/set_feed_forward` | match (rerun) |
| C-152 | B.3 · pooling with one learned query | 1 | M1 | `repo/pipe/model/nets.py` | `re:self\.seed = nn\.Parameter\(torch\.randn\(1, (\d+), d\)` | match (code) |
| C-153 | B.3 · MLP 16 (input) | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-154 | B.3 · MLP → 16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-155 | B.3 · MLP → 5 | 5 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.g = nn\.Sequential\(nn\.Dropout\(drop\), nn\.Linear\(h, h\), nn\.ReLU\(\), nn\.Linear\(h, (\d+)\)\)` | match (code) |
| C-156 | B.3 · player-points output to 10 | 10 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.ax_w = nn\.Parameter\(torch\.zeros\((\d+), h\)\)` | match (code) |
| C-157 | B.3 · four coefficients per phase | 4 | M1 | `repo/pipe/model/train_points_def.py` | `re:F = np\.zeros\(\(len\(M\), 5, (\d+)\)\)` | match (code) |
| C-158 | B.4 · Equation (15): minutes t_j/90 | 90 | M1 | `repo/pipe/model/train_points_def.py` | `re:np\.maximum\(e\["mins"\], 1e-3\) / (90)\.0\)` | match (code) |
| C-159 | B.4 · weight decay | 0.05 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--wd", type=float, default=([0-9.e-]+)` | match (code) |
| C-160 | B.4 · batches of 16 matches | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--bm", type=int, default=(\d+)` | match (code) |
| C-161 | B.4 · gradient clipping | 1.0 | M1 | `repo/pipe/model/train_points_def.py` | `re:clip_grad_norm_\(net\.parameters\(\), ([0-9.]+)\)` | match (code) |
| C-162 | B.4 · at most 60 epochs | 60 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--max-epochs", type=int, default=(\d+)` | match (code) |
| C-163 | B.4 · learning-rate grid 1 | 0.0001 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--lr-grid", default="([0-9.e-]+),` | match (code) |
| C-164 | B.4 · learning-rate grid 2 | 0.0003 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--lr-grid", default="[0-9.e-]+,([0-9.e-]+),` | match (code) |
| C-165 | B.4 · learning-rate grid 3 | 0.001 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--lr-grid", default="[0-9.e-]+,[0-9.e-]+,([0-9.e-]+)"` | match (code) |
| C-166 | B.4 · player-points weight grid 1 | 0.1 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--player-aux \$DIR/\$te --aux-lam ([0-9.]+),` | match (code) |
| C-167 | B.4 · player-points weight grid 2 | 0.3 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--player-aux \$DIR/\$te --aux-lam [0-9.]+,([0-9.]+),` | match (code) |
| C-168 | B.4 · player-points weight grid 3 | 1.0 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--player-aux \$DIR/\$te --aux-lam [0-9.]+,[0-9.]+,([0-9.]+) --out` | match (code) |
| C-169 | B.4 · at least one epoch for the set block | 1 | M1 | `repo/pipe/model/train_points_def.py` | `re:models trained for at least (\d+) epoch` | match (code) |
| C-170 | B.4 · validation: last 20% of training matches | 20 | PC | `repo/plan/numbers_C.json` | `splits/2025/val_share (x100)` | match (rerun) |
| C-171 | B.4 · early stopping after ten epochs | 10 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--patience", type=int, default=(\d+)` | match (code) |
| C-172 | B.4 · predictions average five seeds | 5 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--seeds (\d+) --player-aux` | match (code) |
| C-173 | C.1 · grid of five lines | 5 | R2 | `repo/pipe/recommend/context.py` | `re:\.reshape\((\d+), \d+\) for k, v in cn\.items\(\) if v >= \d+\]` | match (code) |
| C-174 | C.1 · three lanes | 3 | R2 | `repo/pipe/recommend/context.py` | `re:\.reshape\(\d+, (\d+)\) for k, v in cn\.items\(\) if v >= \d+\]` | match (code) |
| C-175 | C.1 · shapes fielded in 20 or more lineups | 20 | R2 | `repo/pipe/recommend/context.py` | `re:for k, v in cn\.items\(\) if v >= (\d+)\]` | match (code) |
| C-176 | C.2 · line shares with weights halving every ten starts | 10 | R2 | `repo/pipe/recommend/context.py` | `re:^HL_START = ([0-9.]+)` | match (code) |
| C-177 | C.3 · three-part role profile | 3 | R2 | `repo/pipe/recommend/context.py` | `re:return c\[j, :(\d+)\] / c\[j, 3\]` | match (code) |
| C-178 | C.3 · role profile with weights halving every 60 matches | 60 | R2 | `repo/pipe/recommend/context.py` | `re:^SNAP_HL = ([0-9.]+)` | match (code) |
| C-179 | C.4 · habit weights halve every ten matches | 10 | R2 | `repo/pipe/recommend/context.py` | `re:^SHAPE_HL = ([0-9.]+)` | match (code) |
| C-180 | C.5 · a penalty of 1 | 1 |  |  |  | external: unit statement: the gain is in units of σ_D |
| C-181 | C.6 · local search: at most 30 rounds | 30 | R1 | `data/pipe/recommend/grid/best_const.json` | `max_iter` | match (saved output) |
| C-182 | C.7 · λpos | 0.19 | R1 | `data/pipe/recommend/grid/best_const.json` | `beta` | match (saved output) |
| C-183 | C.7 · λfwd (same printed number) | 0.19 | R1 | `data/pipe/recommend/grid/best_const.json` | `beta_f` | match (saved output) |
| C-184 | C.7 · λdev | 0.019 | R1 | `data/pipe/recommend/grid/best_const.json` | `lam_dev` | match (saved output) |
| C-185 | C.7 · λprior | 0.19 | R1 | `data/pipe/recommend/grid/best_const.json` | `beta_s` | match (saved output) |
| C-186 | C.7 · λreg | 1.9 | R1 | `data/pipe/recommend/grid/best_const.json` | `kappa` | match (saved output) |
| C-187 | C.7 · θ | 0.3 | R1 | `data/pipe/recommend/grid/best_const.json` | `theta` | match (saved output) |
| C-188 | C.7 · θ0 | 0.1 | R1 | `data/pipe/recommend/grid/best_const.json` | `theta0` | match (saved output) |
| C-189 | C.7 · Λ | 1000 | R1 | `data/pipe/recommend/grid/best_const.json` | `Lam` | match (saved output) |
| C-190 | C.7 · N_G | 6 | R1 | `data/pipe/recommend/grid/best_const.json` | `topk` | match (saved output) |
| C-191 | C.7 · grid of 45 settings | 45 | R1 | `data/pipe/recommend/grid/select.json` | `n_settings` | match (saved output) |
| C-192 | C.7 · overall multiplier 1 | 0.25 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[([0-9.]+)` | match (code) |
| C-193 | C.7 · overall multiplier 2 | 0.5 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9.]+, ([0-9.]+)` | match (code) |
| C-194 | C.7 · overall multiplier 3 | 1 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-195 | C.7 · overall multiplier 4 | 2 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9.]+, [0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-196 | C.7 · overall multiplier 5 | 4 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9.]+, [0-9.]+, [0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-197 | C.7 · base λpos | 0.094 | R1 | `data/pipe/recommend/orig/orig_gain.json` | `const_conv/beta` | match (rerun) |
| C-198 | C.7 · base λfwd | 0.094 | R1 | `data/pipe/recommend/orig/orig_gain.json` | `const_conv/beta_f` | match (rerun) |
| C-199 | C.7 · base λdev | 0.0094 | R1 | `data/pipe/recommend/orig/orig_gain.json` | `const_conv/lam_dev` | match (rerun) |
| C-200 | C.7 · base λprior | 0.19 | R1 | `data/pipe/recommend/orig/orig_gain.json` | `const_conv/beta_s` | match (rerun) |
| C-201 | C.7 · λprior multiplier 1 | 0.5 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[([0-9.]+)` | match (code) |
| C-202 | C.7 · λprior multiplier 2 | 1 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9.]+, ([0-9.]+)` | match (code) |
| C-203 | C.7 · λprior multiplier 3 | 2 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-204 | C.7 · θ grid 1 | 0.1 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9., ]+\], \[([0-9.]+)` | match (code) |
| C-205 | C.7 · θ grid 2 | 0.3 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9., ]+\], \[[0-9.]+, ([0-9.]+)` | match (code) |
| C-206 | C.7 · θ grid 3 | 0.5 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9., ]+\], \[[0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
