# Reproducing the numbers of the paper

Every number printed in the paper (tables, figures, text, footnotes and appendices) is listed in `paper/numbers.csv` with the
step that produces it, the output file and the key of the value, or the code line that sets it. `paper/check_numbers.py`
compares them all. This file lists the steps, says which of them were rerun with the code of this release and how the rerun
outputs compared with the outputs behind the paper, and ends with the full list of numbers.

## How to check

1. Set the roots of `repo_paths.py` (README, section "Data") and `export PYTHONPATH=$REPO_ROOT`.
2. Run the steps below (the README gives the order of the whole pipeline; the steps here start from the saved intermediate tables).
   Printed output that holds numbers of the paper is kept with `python <script> > plan/logs/<name>.out`.
3. `python paper/check_numbers.py` checks every row of `paper/numbers.csv` and prints the totals (`-v` prints every row,
   `--only <id prefix>` a part). A number matches when the output value, rounded as printed, equals it (see the docstring).

## Result of the check

- Numbers listed: **675** (448 results, 207 settings, 20 external facts).
- Results: 447 match (425 against outputs regenerated in this check, 22 against saved outputs of steps not rerun), 1 differ, 0 not checked.
- Settings: 207 match the code, 0 differ.
- External facts (not produced by the code): 20.
- The one difference (B-016) is wording: Section 5.1 says the opponent's record accounts for half of the gap between Jeju
  and Anyang; the decomposition gives 0.44.

"Rerun" means that the step was run again with this release, from the saved inputs of that step, into a separate output
folder, and the number was read from that new output. "Saved output" means that the number was read from the saved output of
a step that was not rerun (listed below with the reason). Settings were read from the code of this release.

### What was rerun and how it compared

Training (from the saved input tensor, labels and targets):
- Final model, test season 2025 (step M1, `--test A`): the whole run, the grid of the auxiliary weight and learning rate with
  seed 0 and then five seeds. Identical to the saved run: the same choice in `result.json`, `pred_test.parquet` equal to the
  last digit and every tensor of the five saved weights `seed0-4.pt` equal (the run is deterministic on the same GPU type).
- Final model, test season 2026 (`--test B`): the whole run as well; identical in the same three ways.
- Baselines of Table 3 (step M6): refit. Predictions equal to the saved ones and every fitted coefficient (ridge, PCA, RAPM
  ratings) equal.
- HIGFormer (step M7, final models without the grid): retrained with the saved settings and five seeds. Its training does not fix the GPU's
  non-deterministic kernels, so the weights differ slightly (the best epoch of some seeds moves by a few epochs) and so do its
  R²: per team-match 0.085 and 0.026 (mean 0.056; Table 3: 0.051), per team-season 0.112 and 0.056 (mean 0.084; Table 3:
  0.050). Table 3 and Table 4 use the saved models; the rebuilt input graphs are byte-identical and the saved models reproduce
  their saved predictions exactly.

Recommendation (from the saved models and cases):
- The seven rows of our recommender in Table 4 (step R3) were rerun on all 1,832 test team-matches, not only on the team-matches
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
- TeamBuilder (R3b): bit-identical on all 1,832 team-matches.
- HIGFormer swap search (R3b) with the saved HIGFormer models: bit-identical on all 1,832 team-matches. (With the retrained
  HIGFormer models of M7 the search keeps the same eleven in 506 of the 918 team-matches of 2025, as expected from models that differ.)
- Table 4 (R4) from these recomputed dumps: 40 of the 42 values identical. In the linear-model row, points per overlap is
  +0.010 instead of +0.009 and net move +0.579 instead of +0.580, because of the one tied team-match of 2025 above. From the
  saved dumps, as for the paper, R4 gives all 42 values exactly (its table is byte-identical).

Evaluation, examples and figures (from the saved models, predictions and dumps): Tables 3, 4 and D1, the data counts, the
examples and figure data of Sections 5 and 6 (`figures/data_auxdfrn/`: all 30 files byte-identical to those behind the paper),
the Figure 4 example, the player phase points of Figure 7 and the checks of Section 5.4 were all rerun. All nine figures were
redrawn: SVG and PNG files byte-identical, PDF files identical apart from their creation date.

Run time (M8): rerun on the same 100 random test team-matches (one CPU thread, median of three repetitions per request):
recommendation with the phase cards 0.35 s median, 0.60 s at the 95th percentile and 0.67 s at most (the run behind the paper:
0.49, 0.85 and 1.06 s), so under a second; ranking the replacements for an absent starter 0.04 s median. Every timed
recommendation equals the final dump. Times depend on the machine and its load.

### Not rerun

- D1-D3 (phase labels, phase points, input tensor, player targets) and the phase classifier (README steps 1-4): data preparation
  from the licensed raw data that runs for hours; their saved outputs are the inputs of every step that was rerun. The
  classifier scores of Section 3.1 (C-011 to C-013) were read from its saved check table.
- M2 (training of the ablations of Table D1): their saved test predictions were used; M1 shows that a training run reproduces.
- M7 grid and R1 grid (the HIGFormer settings and the recommender constants chosen by grid search): their choices
  (`hig_tuned/*.json`, `grid/best_const.json`, `select.json`) were read from the saved outputs.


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
| M2 | Ablations of Table D1 | `cd pipe/model && bash auxd_abl.sh && bash auxd_abl2.sh` | `<DATA>/pipe/model/points_v3_auxd_abl/` | no (2) |
| M3 | Table 3 | `cd pipe/model && python table3_teamseason.py` | `plan/results_table3_teamseason.md` | yes |
| M4 | Table D1, per team-match | `cd pipe/model && python auxd_abl_report.py` | `plan/results_auxd_abl.json` | yes |
| M5 | Table D1, per team-season | `cd pipe/model && python tableD1_teamseason.py` | `plan/results_tableD1_teamseason.json` | yes |
| M6 | Baselines of Table 3 and their constants for the recommender | `cd pipe/recommend/baselines && python table2_morning.py --test A --root <DATA>/pipe/model/points_v3/root --tensor-dir <DATA>/pipe/tensor_v3_prov1119 --splits <DATA>/pipe/model/points_v3/A_full/splits.json --out <DATA>/pipe/recommend/baselines` (and `--test B` with `B_full`) | `<DATA>/pipe/recommend/baselines/{A,B}_pred.parquet` (= `points_v3/table2/`), `{A,B}_fit.pkl` | yes: identical |
| M7 | HIGFormer: validation grid, final models | `cd pipe/model && bash hig_morning.sh` (grid); `cd pipe/recommend/higformer && bash run_train.sh` | `<DATA>/pipe/model/points_v3/hig_tuned/`, `<DATA>/pipe/recommend/higformer/{A,B}_higformer.parquet`, `model_{A,B}.pt` | final models only (not the grid): not bit-identical, see above |
| M8 | Run time | `cd pipe/model && python runtime_final.py`, `python runtime_absence.py` | `<DATA>/pipe/model/runtime_final/summary.json`, `runtime_absence/summary.json` | yes (times depend on the machine) |
| R1 | Recommender constants (grid on the training seasons) | `pipe/recommend/run_grid.sh`, `run_grid_best.sh`, `run_grid_nat2.sh` | `<DATA>/pipe/recommend/grid/best_const.json` | no (2) |
| R2 | Recommendations before the foreign-player correction | `pipe/recommend_auxv/run_rec.sh` (`AUXTAG=auxd`) | `<DATA>/pipe/recommend_auxd/rec_grid_auxd/` | replaced by R3 on every team-match (3) |
| R3 | Final recommendations (league foreign-player rule) | `cd pipe/recommend_auxv/frn && python rec_run_frn.py --families <f> --check 12` for prop, prop_notrk, vaepsum, mins, rapm, linear, linear_notrk | `<DATA>/pipe/recommend_auxdfrn/rec_grid_auxdfrn/` | yes, on every test team-match |
| R3b | TeamBuilder and HIGFormer rows of Table 4 | `cd pipe/recommend && python rec_run.py --part test --const conv --families teambuilder`; `cd pipe/recommend/higformer && bash run_t2.sh` | `<DATA>/pipe/recommend/rec/{teambuilder,higformer}_{2025,2026}.pkl` | yes: bit-identical (HIGFormer search with the saved models) |
| R4 | Table 4 | `python pipe/recommend/evalc/evalc.py --rec-dir <DATA>/pipe/recommend_auxdfrn/rec_grid_auxdfrn --out <DATA>/pipe/recommend_auxdfrn/evalc --tag table3_auxdfrn --nboot 2000 --nperm 200` | `<DATA>/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.{csv,json}` | yes: from the saved and from the recomputed dumps |
| R5 | Examples, figure data and absences of Sections 5 and 6 | `cd pipe/recommend_auxv && python frn/run_story_frn.py <s>.py > ../../plan/logs/<s>.out` for story_anyang35, story_fig3, story_fig8, story_cards, story_v63, fig_data_aux, run_absence, absence_summary_aux, fig5_data_aux (the rest of `frn/post_frn.sh`) and story_fig4_levels (Section 5.2) | `figures/data_auxdfrn/`, `plan/logs/` | yes |
| R6 | Decomposition of Figure 3 (Section 5.1) | `cd pipe/recommend_auxv && python frn/run_story_frn.py story_fig3_decomp.py` | `$SCRATCH_DIR/fig3_decomp.csv` | yes |
| R7 | Figure 4 (Ulsan, three rounds) | `cd pipe/recommend_auxv/frn && python opp_examples_triple_detail.py 2025:2354:165326:165386:206638` | `<DATA>/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | yes |
| P1 | Data counts | `python paper/data_numbers.py` | `plan/data_numbers.json` | yes |
| P2 | Player phase points (Figure 7, Section 5.4) | `cd pipe/player_points/pred_auxd && python make_pred.py`; `python pipe/player_points/final_count.py`; `AUXTAG=auxd python pipe/recommend_auxv/fig6_data_tag.py` | `<DATA>/pipe/player_phase_points/pred_auxd/`, `final/fig6_players_*.csv`, `figures/data_auxd/fig6_players_all.csv` | yes |
| P3 | Checks of Section 5.4 | `python paper/fig6_strong_weak_thirds.py`, `python paper/fig6_strong_weak_halves.py` | printed (`plan/logs/`) | yes |
| PA, PB, PC | Text numbers that no other script prints | `python paper/numbers_A.py`, `numbers_B.py`, `numbers_C.py` | `plan/numbers_{A,B,C}.json` | yes |
| F1 | Figure 1 | `cd figures/overview && bash build_v14.sh` | `figures/fig1_v14.{png,svg}` | yes |
| F2 | Figure 2 | `cd pipe/labels && python fig2_possessions.py --pick 165428:4640:195,165320:2354:292,165350:316:218`; `cd figures && python fig2.py` | `figures/data/fig2_possessions.csv`, `figures/fig2.*` | yes |
| F3-F9 | Figures 3-9 | `cd figures && python <script> > ../plan/logs/<script>.out`: 3 `fig3a_v13.py`, 4 `fig4_ulsan_v5.py`, 5 `fig4_v10.py`, 6 `fig5_v10.py`, 7 `fig6_v13.py`, 8 `fig7_v11.py`, 9 `fig8_v13.py` | `figures/<script>.{svg,png,pdf}`, `plan/logs/` | yes |

(1) Data preparation from the licensed raw event and tracking data (hours of computation); its saved outputs are the inputs of
the steps that were rerun. (2) Not rerun for time; the numbers that come from them were read from their saved outputs.
(3) R3 was rerun on every test team-match instead of only on those the foreign-player correction can change, so the rows that
R3 copies from R2 were recomputed too.


## Numbers

Ids: A = Sections 1, 4 and 7 and Appendices C and D (Tables 3, 4, D1); B = Sections 5 and 6 and Figures 3-9; C = Sections 2 and 3
and Appendices A, B, E and F (Tables 1, 2, E1, Figures 1 and 2); Z = run time. `data/` = `DATA_ROOT`, `repo/` = `REPO_ROOT`.
Some keys contain the Korean row or column labels that the scripts write into their output tables.

| ID | Where | Paper | Step | Output | Key | Check |
|---|---|---|---|---|---|---|
| A-001 | 1 Introduction: K League data from 2024 to 2026 | 2024 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\((\d+),\), \d+\)` | match (code) |
| A-002 | 1 Introduction: K League data from 2024 to 2026 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-003 | 1 Introduction: on the 2025 and 2026 seasons | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-004 | 1 Introduction: on the 2025 and 2026 seasons | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-005 | 1 Introduction: average out-of-sample R2 of our model | 0.203 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-006 | 1 Introduction: best of six baselines (linear model) | 0.128 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-007 | 1 Introduction: more league points per additional starter in common | 0.016 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=ppo#est` | match (rerun) |
| A-008 | 1 Contributions: evidence from K League 2024 to 2026 | 2024 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\((\d+),\), \d+\)` | match (code) |
| A-009 | 1 Contributions: evidence from K League 2024 to 2026 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-010 | 4.1: we evaluate on the 2025 and 2026 seasons | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-011 | 4.1: we evaluate on the 2025 and 2026 seasons | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-012 | 4.1: the 2025 season with a model trained on 2024 | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-013 | 4.1: the 2025 season with a model trained on 2024 | 2024 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\((\d+),\), \d+\)` | match (code) |
| A-014 | 4.1: the 2026 season with one trained on 2024-25 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-015 | 4.1: the 2026 season with one trained on 2024-25 | 2024 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\((\d+), \d+\), \d+\)` | match (code) |
| A-016 | 4.1: the 2026 season with one trained on 2024-25 | 25 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d\d(\d\d)\), \d+\)` | match (code) |
| A-017 | 4.1: 918 team-matches of 2025 | 918 | P1 | `repo/plan/data_numbers.json` | `test_matches/2025 (x2)` | match (rerun) |
| A-018 | 4.1: team-matches of 2025 | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-019 | 4.1: the 914 of 2026 | 914 | P1 | `repo/plan/data_numbers.json` | `test_matches/2026 (x2)` | match (rerun) |
| A-020 | 4.1: the 914 of 2026 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-021 | 4.1: our model reaches 0.203 for D | 0.203 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-022 | 4.1: 0.128 for the linear model, the best baseline | 0.128 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-023 | 4.1: 0.051 for HIGFormer | 0.051 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| HIGFormer \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-024 | 4.1: R2 of D over team-season averages, our model | 0.671 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-025 | 4.1: team-season averages, linear model | 0.420 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-026 | 4.1: past VAEP reaches | 0.067 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 VAEP 합 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-027 | 4.1: past minutes reaches | 0.037 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 출전 시간 합 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-028 | 4.1: RAPM reaches | 0.064 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| RAPM \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-029 | 4.1: HIGFormer, which reads both elevens, reaches | 0.051 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| HIGFormer \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-030 | Table 3 caption: mean of the 2025 and 2026 seasons | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-031 | Table 3 caption: mean of the 2025 and 2026 seasons | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-032 | Table 3: Home intercept only, per team-match | 0.034 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 홈 절편만 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-033 | Table 3: Home intercept only, per team-season | 0.002 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 홈 절편만 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-034 | Table 3: Past VAEP sum, per team-match | 0.067 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 VAEP 합 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-035 | Table 3: Past VAEP sum, per team-season | 0.362 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 VAEP 합 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-036 | Table 3: Past minutes sum, per team-match | 0.037 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 출전 시간 합 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-037 | Table 3: Past minutes sum, per team-season | 0.020 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 과거 출전 시간 합 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-038 | Table 3: RAPM, per team-match | 0.064 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| RAPM \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-039 | Table 3: RAPM, per team-season | 0.148 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| RAPM \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-040 | Table 3: Linear model, per team-match | 0.128 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-041 | Table 3: Linear model, per team-season | 0.420 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 선형 모형 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-042 | Table 3: HIGFormer, per team-match | 0.051 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| HIGFormer \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-043 | Table 3: HIGFormer, per team-season | 0.050 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| HIGFormer \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-044 | Table 3: Ours, per team-match | 0.203 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-045 | Table 3: Ours, per team-season | 0.671 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){2} \*\*([−0-9.-]+)\*\*` | match (rerun) |
| A-046 | 4.2 Points per overlapping starter: league points 3 (win) | 3 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:self\.PTS\[\(m, h\)\] = (\d+)\.0 if hs > as_` | match (code) |
| A-047 | 4.2 Points per overlapping starter: league points 1 (draw) | 1 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:self\.PTS\[\(m, h\)\] = \d+\.0 if hs > as_ else (\d+)\.0 if hs == as_` | match (code) |
| A-048 | 4.2 Points per overlapping starter: league points 0 (loss) | 0 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:self\.PTS\[\(m, h\)\] = \d+\.0 if hs > as_ else \d+\.0 if hs == as_ else (\d+)\.0` | match (code) |
| A-049 | 4.2 Net move: 200 random substitution sets | 200 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:"--nperm", type=int, default=(\d+)` | match (code) |
| A-050 | 4.2 Flow: npxG difference per 90 minutes | 90 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:d_post / \(T - ton\) \* (\d+)\.0` | match (code) |
| A-051 | 4.2 Flow: entries with t_on >= 15 | 15 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:if not \(ton >= (\d+) and T - ton >= \d+\)` | match (code) |
| A-052 | 4.2 Flow: entries with T - t_on >= 5 | 5 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:if not \(ton >= \d+ and T - ton >= (\d+)\)` | match (code) |
| A-053 | 4.2 Overlap: the mean o_i out of 11 | 11 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:n11 = sum\(len\(R\) != (\d+) for R in Rs\)` | match (code) |
| A-054 | 4.2: 0.016 more league points per match, the most of the seven scores | 0.016 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=ppo#est` | match (rerun) |
| A-055 | 4.2: our model leads in two of the five marked columns | 2 | PA | `repo/plan/numbers_A.json` | `table4_marked_columns_led_by_ours` | match (rerun) |
| A-056 | 4.2: npxG difference per 90 minutes rose | 90 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:d_post / \(T - ton\) \* (\d+)\.0` | match (code) |
| A-057 | 4.2: rose by 0.052 more than after other substitutes | 0.052 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=flow#est` | match (rerun) |
| A-058 | Table 4 caption: recommendations on the 2025 and 2026 seasons | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-059 | Table 4 caption: recommendations on the 2025 and 2026 seasons | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-060 | Table 4: Past VAEP sum, Pts per overlap | +0.000 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=ppo#est` | match (rerun) |
| A-061 | Table 4: Past VAEP sum, Bring-on | +0.059 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=bring_on#est` | match (rerun) |
| A-062 | Table 4: Past VAEP sum, Take-off | +0.041 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=take_off#est` | match (rerun) |
| A-063 | Table 4: Past VAEP sum, Net move | +0.173 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=net_move#est` | match (rerun) |
| A-064 | Table 4: Past VAEP sum, Flow | +0.015 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=flow#est` | match (rerun) |
| A-065 | Table 4: Past VAEP sum, Overlap | 6.75 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=vaepsum&season=avg&metric=overlap#est` | match (rerun) |
| A-066 | Table 4: Past minutes sum, Pts per overlap | +0.013 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=ppo#est` | match (rerun) |
| A-067 | Table 4: Past minutes sum, Bring-on | +0.162 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=bring_on#est` | match (rerun) |
| A-068 | Table 4: Past minutes sum, Take-off | +0.211 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=take_off#est` | match (rerun) |
| A-069 | Table 4: Past minutes sum, Net move | +0.861 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=net_move#est` | match (rerun) |
| A-070 | Table 4: Past minutes sum, Flow | +0.037 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=flow#est` | match (rerun) |
| A-071 | Table 4: Past minutes sum, Overlap | 8.29 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=mins&season=avg&metric=overlap#est` | match (rerun) |
| A-072 | Table 4: TeamBuilder, Pts per overlap | +0.010 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=ppo#est` | match (rerun) |
| A-073 | Table 4: TeamBuilder, Bring-on | +0.096 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=bring_on#est` | match (rerun) |
| A-074 | Table 4: TeamBuilder, Take-off | −0.078 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=take_off#est` | match (rerun) |
| A-075 | Table 4: TeamBuilder, Net move | −0.171 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=net_move#est` | match (rerun) |
| A-076 | Table 4: TeamBuilder, Flow | +0.024 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=flow#est` | match (rerun) |
| A-077 | Table 4: TeamBuilder, Overlap | 6.26 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=teambuilder&season=avg&metric=overlap#est` | match (rerun) |
| A-078 | Table 4: RAPM, Pts per overlap | +0.009 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=ppo#est` | match (rerun) |
| A-079 | Table 4: RAPM, Bring-on | +0.054 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=bring_on#est` | match (rerun) |
| A-080 | Table 4: RAPM, Take-off | +0.085 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=take_off#est` | match (rerun) |
| A-081 | Table 4: RAPM, Net move | +0.420 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=net_move#est` | match (rerun) |
| A-082 | Table 4: RAPM, Flow | +0.018 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=flow#est` | match (rerun) |
| A-083 | Table 4: RAPM, Overlap | 7.10 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=rapm&season=avg&metric=overlap#est` | match (rerun) |
| A-084 | Table 4: Linear model, Pts per overlap | +0.009 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=ppo#est` | match (rerun) |
| A-085 | Table 4: Linear model, Bring-on | +0.121 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=bring_on#est` | match (rerun) |
| A-086 | Table 4: Linear model, Take-off | +0.166 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=take_off#est` | match (rerun) |
| A-087 | Table 4: Linear model, Net move | +0.580 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=net_move#est` | match (rerun) |
| A-088 | Table 4: Linear model, Flow | +0.027 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=flow#est` | match (rerun) |
| A-089 | Table 4: Linear model, Overlap | 7.81 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=linear&season=avg&metric=overlap#est` | match (rerun) |
| A-090 | Table 4: HIGFormer, Pts per overlap | −0.097 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=ppo#est` | match (rerun) |
| A-091 | Table 4: HIGFormer, Bring-on | +0.063 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=bring_on#est` | match (rerun) |
| A-092 | Table 4: HIGFormer, Take-off | +0.107 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=take_off#est` | match (rerun) |
| A-093 | Table 4: HIGFormer, Net move | +0.582 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=net_move#est` | match (rerun) |
| A-094 | Table 4: HIGFormer, Flow | +0.012 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=flow#est` | match (rerun) |
| A-095 | Table 4: HIGFormer, Overlap | 8.30 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=higformer&season=avg&metric=overlap#est` | match (rerun) |
| A-096 | Table 4: Ours, Pts per overlap | +0.016 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=ppo#est` | match (rerun) |
| A-097 | Table 4: Ours, Bring-on | +0.112 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=bring_on#est` | match (rerun) |
| A-098 | Table 4: Ours, Take-off | +0.142 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=take_off#est` | match (rerun) |
| A-099 | Table 4: Ours, Net move | +0.484 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=net_move#est` | match (rerun) |
| A-100 | Table 4: Ours, Flow | +0.052 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=flow#est` | match (rerun) |
| A-101 | Table 4: Ours, Overlap | 7.68 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=overlap#est` | match (rerun) |
| A-102 | 7 Conclusion: average R2 of 0.203 | 0.203 | M3 | `repo/plan/results_table3_teamseason.md` | `re:^\\| 본 모형 \\|(?:[^\|]*\\|){5} ([−0-9.-]+) \\|$` | match (rerun) |
| A-103 | 7 Conclusion: 0.016 more league points per match | 0.016 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=ppo#est` | match (rerun) |
| A-104 | App. C: ridge penalties chosen on the last 20% of training matches by date | 20% | PA | `repo/plan/numbers_A.json` | `val_share/A (x100)` | match (rerun) |
| A-105 | App. C Past VAEP sum: VAEP per 90 minutes | 90 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:\(\(w \* m\[:k\]\)\.sum\(\) \+ M0\) \* (\d+)\.0` | match (code) |
| A-106 | App. C Past VAEP sum: 45-day half-life | 45 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:^HL, M0 = (\d+)\.0, \d+\.0` | match (code) |
| A-107 | App. C Past VAEP sum: shrunk toward the league mean by 450 minutes | 450 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:^HL, M0 = \d+\.0, (\d+)\.0` | match (code) |
| A-108 | App. C RAPM: minutes per 90 | 90 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:clip\(upper=120\) / (\d+)\.0\)\) for` | match (code) |
| A-109 | App. C Linear model: 45-day half-life | 45 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:^HL, M0 = (\d+)\.0, \d+\.0` | match (code) |
| A-110 | App. C Linear model: first 20 principal components | 20 | M6 | `repo/pipe/recommend/baselines/table2_morning.py` | `re:PCA\(n_components=(\d+), random_state=0\)` | match (code) |
| A-111 | App. C HIGFormer: settings chosen on the last 20% of training matches | 20% | PA | `repo/plan/numbers_A.json` | `val_share/A (x100)` | match (rerun) |
| A-112 | App. C HIGFormer: R2 averaged over two seeds | 2 | M7 | `repo/pipe/model/higformer_points.py` | `re:for seed in range\((\d+)\):` | match (code) |
| A-113 | App. C HIGFormer: from 81 combinations | 81 | M7 | `repo/pipe/model/higformer_points.py` | `re:\((\d+) settings\)` | match (code) |
| A-114 | App. C HIGFormer grid: first-stage patience (8, 12 or 16) | 8 | M7 | `repo/pipe/model/higformer_points.py` | `re:for pat1 in \((\d+), \d+, \d+\)` | match (code) |
| A-115 | App. C HIGFormer grid: first-stage patience (8, 12 or 16) | 12 | M7 | `repo/pipe/model/higformer_points.py` | `re:for pat1 in \(\d+, (\d+), \d+\)` | match (code) |
| A-116 | App. C HIGFormer grid: first-stage patience (8, 12 or 16) | 16 | M7 | `repo/pipe/model/higformer_points.py` | `re:for pat1 in \(\d+, \d+, (\d+)\)` | match (code) |
| A-117 | App. C HIGFormer grid: second-stage learning rate | 0.0003 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\(([^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-118 | App. C HIGFormer grid: second-stage learning rate | 0.001 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), ([^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-119 | App. C HIGFormer grid: second-stage learning rate | 0.003 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), ([^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-120 | App. C HIGFormer grid: weight decay | 0.001 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \(([^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-121 | App. C HIGFormer grid: weight decay | 0.01 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), ([^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-122 | App. C HIGFormer grid: weight decay | 0.1 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), ([^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-123 | App. C HIGFormer grid: dropout | 0.1 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \(([^,]+), (?:[^,]+), (?:[^)]+)\)\)` | match (code) |
| A-124 | App. C HIGFormer grid: dropout | 0.3 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), ([^,]+), (?:[^)]+)\)\)` | match (code) |
| A-125 | App. C HIGFormer grid: dropout | 0.5 | M7 | `repo/pipe/model/higformer_points.py` | `re:itertools\.product\(\((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), (?:[^)]+)\), \((?:[^,]+), (?:[^,]+), ([^)]+)\)\)` | match (code) |
| A-126 | App. C HIGFormer chosen settings for 2025: patience | 12 | M7 | `data/pipe/model/points_v3/hig_tuned/A_higformer.json` | `hp/PAT1` | match (saved output) |
| A-127 | App. C HIGFormer chosen settings for 2025: learning rate | 0.001 | M7 | `data/pipe/model/points_v3/hig_tuned/A_higformer.json` | `hp/LR2` | match (saved output) |
| A-128 | App. C HIGFormer chosen settings for 2025: weight decay | 0.001 | M7 | `data/pipe/model/points_v3/hig_tuned/A_higformer.json` | `hp/WD2` | match (saved output) |
| A-129 | App. C HIGFormer chosen settings for 2025: dropout | 0.1 | M7 | `data/pipe/model/points_v3/hig_tuned/A_higformer.json` | `hp/DROP2` | match (saved output) |
| A-130 | App. C HIGFormer chosen settings: for 2025 | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-131 | App. C HIGFormer chosen settings for 2026: patience | 8 | M7 | `data/pipe/model/points_v3/hig_tuned/B_higformer.json` | `hp/PAT1` | match (saved output) |
| A-132 | App. C HIGFormer chosen settings for 2026: learning rate | 0.0003 | M7 | `data/pipe/model/points_v3/hig_tuned/B_higformer.json` | `hp/LR2` | match (saved output) |
| A-133 | App. C HIGFormer chosen settings for 2026: weight decay | 0.001 | M7 | `data/pipe/model/points_v3/hig_tuned/B_higformer.json` | `hp/WD2` | match (saved output) |
| A-134 | App. C HIGFormer chosen settings for 2026: dropout | 0.5 | M7 | `data/pipe/model/points_v3/hig_tuned/B_higformer.json` | `hp/DROP2` | match (saved output) |
| A-135 | App. C HIGFormer chosen settings: for 2026 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-136 | App. C HIGFormer: trained with five seeds | 5 | M7 | `data/pipe/recommend/higformer/A_higformer.json` | `seeds` | match (rerun) |
| A-137 | App. D: without the 21 tracking rows of Table 2 | 21 | D2 | `repo/pipe/tensor/config.py` | `re:(?s).*dict\(id="T(\d+)"` | match (code) |
| A-138 | App. D: over 26 team-seasons in 2025 | 26 | M5 | `repo/plan/results_tableD1_teamseason.json` | `seasons/2025/n_team_seasons` | match (rerun) |
| A-139 | App. D: team-seasons in 2025 | 2025 | M1 | `repo/pipe/model/mcommon.py` | `re:"A": \(\(\d+,\), (\d+)\)` | match (code) |
| A-140 | App. D: and 29 in 2026 | 29 | M5 | `repo/plan/results_tableD1_teamseason.json` | `seasons/2026/n_team_seasons` | match (rerun) |
| A-141 | App. D: and 29 in 2026 | 2026 | M1 | `repo/pipe/model/mcommon.py` | `re:"B": \(\(\d+, \d+\), (\d+)\)` | match (code) |
| A-142 | Table D1 per team-match: Ours, Build-up | 0.025 | M4 | `repo/plan/results_auxd_abl.json` | `rows/본 모형\|수비 판/mean/phase/0` | match (rerun) |
| A-143 | Table D1 per team-match: Ours, Create | 0.138 | M4 | `repo/plan/results_auxd_abl.json` | `rows/본 모형\|수비 판/mean/phase/1` | match (rerun) |
| A-144 | Table D1 per team-match: Ours, Finish | 0.102 | M4 | `repo/plan/results_auxd_abl.json` | `rows/본 모형\|수비 판/mean/phase/2` | match (rerun) |
| A-145 | Table D1 per team-match: Ours, Transition | 0.033 | M4 | `repo/plan/results_auxd_abl.json` | `rows/본 모형\|수비 판/mean/phase/3` | match (rerun) |
| A-146 | Table D1 per team-match: Ours, Set play | 0.026 | M4 | `repo/plan/results_auxd_abl.json` | `rows/본 모형\|수비 판/mean/phase/4` | match (rerun) |
| A-147 | Table D1 per team-match: Ours, Diff. D | 0.203 | M4 | `repo/plan/results_auxd_abl.json` | `rows/본 모형\|수비 판/mean/D` | match (rerun) |
| A-148 | Table D1 per team-match: w/o match conditions, Build-up | 0.025 | M4 | `repo/plan/results_auxd_abl.json` | `rows/경기 조건 제외(nomc: 홈·Elo 차)\|수비 판/mean/phase/0` | match (rerun) |
| A-149 | Table D1 per team-match: w/o match conditions, Create | 0.113 | M4 | `repo/plan/results_auxd_abl.json` | `rows/경기 조건 제외(nomc: 홈·Elo 차)\|수비 판/mean/phase/1` | match (rerun) |
| A-150 | Table D1 per team-match: w/o match conditions, Finish | 0.082 | M4 | `repo/plan/results_auxd_abl.json` | `rows/경기 조건 제외(nomc: 홈·Elo 차)\|수비 판/mean/phase/2` | match (rerun) |
| A-151 | Table D1 per team-match: w/o match conditions, Transition | 0.029 | M4 | `repo/plan/results_auxd_abl.json` | `rows/경기 조건 제외(nomc: 홈·Elo 차)\|수비 판/mean/phase/3` | match (rerun) |
| A-152 | Table D1 per team-match: w/o match conditions, Set play | 0.010 | M4 | `repo/plan/results_auxd_abl.json` | `rows/경기 조건 제외(nomc: 홈·Elo 차)\|수비 판/mean/phase/4` | match (rerun) |
| A-153 | Table D1 per team-match: w/o match conditions, Diff. D | 0.148 | M4 | `repo/plan/results_auxd_abl.json` | `rows/경기 조건 제외(nomc: 홈·Elo 차)\|수비 판/mean/D` | match (rerun) |
| A-154 | Table D1 per team-match: w/o team records, Build-up | −0.006 | M4 | `repo/plan/results_auxd_abl.json` | `rows/팀 기록 제외(notr: P̄⁺·P̄⁻)\|수비 판/mean/phase/0` | match (rerun) |
| A-155 | Table D1 per team-match: w/o team records, Create | 0.059 | M4 | `repo/plan/results_auxd_abl.json` | `rows/팀 기록 제외(notr: P̄⁺·P̄⁻)\|수비 판/mean/phase/1` | match (rerun) |
| A-156 | Table D1 per team-match: w/o team records, Finish | 0.069 | M4 | `repo/plan/results_auxd_abl.json` | `rows/팀 기록 제외(notr: P̄⁺·P̄⁻)\|수비 판/mean/phase/2` | match (rerun) |
| A-157 | Table D1 per team-match: w/o team records, Transition | −0.002 | M4 | `repo/plan/results_auxd_abl.json` | `rows/팀 기록 제외(notr: P̄⁺·P̄⁻)\|수비 판/mean/phase/3` | match (rerun) |
| A-158 | Table D1 per team-match: w/o team records, Set play | 0.020 | M4 | `repo/plan/results_auxd_abl.json` | `rows/팀 기록 제외(notr: P̄⁺·P̄⁻)\|수비 판/mean/phase/4` | match (rerun) |
| A-159 | Table D1 per team-match: w/o team records, Diff. D | 0.172 | M4 | `repo/plan/results_auxd_abl.json` | `rows/팀 기록 제외(notr: P̄⁺·P̄⁻)\|수비 판/mean/D` | match (rerun) |
| A-160 | Table D1 per team-match: w/o tracking, Build-up | 0.026 | M4 | `repo/plan/results_auxd_abl.json` | `rows/트래킹 행 21개 제외(notrk)\|수비 판/mean/phase/0` | match (rerun) |
| A-161 | Table D1 per team-match: w/o tracking, Create | 0.127 | M4 | `repo/plan/results_auxd_abl.json` | `rows/트래킹 행 21개 제외(notrk)\|수비 판/mean/phase/1` | match (rerun) |
| A-162 | Table D1 per team-match: w/o tracking, Finish | 0.099 | M4 | `repo/plan/results_auxd_abl.json` | `rows/트래킹 행 21개 제외(notrk)\|수비 판/mean/phase/2` | match (rerun) |
| A-163 | Table D1 per team-match: w/o tracking, Transition | 0.033 | M4 | `repo/plan/results_auxd_abl.json` | `rows/트래킹 행 21개 제외(notrk)\|수비 판/mean/phase/3` | match (rerun) |
| A-164 | Table D1 per team-match: w/o tracking, Set play | 0.027 | M4 | `repo/plan/results_auxd_abl.json` | `rows/트래킹 행 21개 제외(notrk)\|수비 판/mean/phase/4` | match (rerun) |
| A-165 | Table D1 per team-match: w/o tracking, Diff. D | 0.195 | M4 | `repo/plan/results_auxd_abl.json` | `rows/트래킹 행 21개 제외(notrk)\|수비 판/mean/D` | match (rerun) |
| A-166 | Table D1 per team-season: Ours, Build-up | 0.631 | M5 | `repo/plan/results_tableD1_teamseason.json` | `mean/0` | match (rerun) |
| A-167 | Table D1 per team-season: Ours, Create | 0.644 | M5 | `repo/plan/results_tableD1_teamseason.json` | `mean/1` | match (rerun) |
| A-168 | Table D1 per team-season: Ours, Finish | 0.616 | M5 | `repo/plan/results_tableD1_teamseason.json` | `mean/2` | match (rerun) |
| A-169 | Table D1 per team-season: Ours, Transition | 0.496 | M5 | `repo/plan/results_tableD1_teamseason.json` | `mean/3` | match (rerun) |
| A-170 | Table D1 per team-season: Ours, Set play | 0.073 | M5 | `repo/plan/results_tableD1_teamseason.json` | `mean/4` | match (rerun) |
| A-171 | Table D1 per team-season: Ours, Diff. D | 0.671 | M5 | `repo/plan/results_tableD1_teamseason.json` | `mean/5` | match (rerun) |
| B-001 | 5 text: test seasons | 2025 | PB | `repo/plan/numbers_B.json` | `common/test_seasons/0` | match (rerun) |
| B-002 | 5 text: test seasons | 2026 | PB | `repo/plan/numbers_B.json` | `common/test_seasons/1` | match (rerun) |
| B-003 | 5.1 text: Gangwon's recommended formation | 4-4-2 | R5 | `repo/figures/data_auxdfrn/story_fig3.json` | `rec_shape` | match (rerun) |
| B-004 | 5.1 text: date of Gangwon v FC Anyang | 15 March 2026 | PB | `repo/plan/numbers_B.json` | `s51/gangwon_anyang_date` | match (rerun) |
| B-005 | 5.1 text: the three opponents | 3 | PB | `repo/plan/numbers_B.json` | `s51/n_opponents` | match (rerun) |
| B-006 | 5.1 text: season in which Anyang let through the most create points per match in K League 1 | 2025 | PB | `repo/plan/numbers_B.json` | `s51/season_anyang_most_create_conceded_k1` | match (rerun) |
| B-007 | 5.1 text: Jeju's create points let through per match in its first 2026 matches | 55 | PB | `repo/plan/numbers_B.json` | `s51/jeju_2026_create_conceded_per_match` | match (rerun) |
| B-008 | 5.1 text: Jeju's first two matches of 2026 | 2 | PB | `repo/plan/numbers_B.json` | `s51/jeju_2026_matches_before` | match (rerun) |
| B-009 | 5.1 text: Incheon defends with five at the back | 5 |  |  |  | external: printed 'five'; from match reports, not produced by the code |
| B-010 | 5.1 text: Jeju's record of create points let through | 55 | PB | `repo/plan/numbers_B.json` | `s51/opp_create_conceded_record/Jeju` | match (rerun) |
| B-011 | 5.1 text: Anyang's record of create points let through | 48 | PB | `repo/plan/numbers_B.json` | `s51/opp_create_conceded_record/Anyang` | match (rerun) |
| B-012 | 5.1 text: Incheon's record of create points let through | 29 | PB | `repo/plan/numbers_B.json` | `s51/opp_create_conceded_record/Incheon` | match (rerun) |
| B-013 | 5.1 text: Gangwon's predicted points difference v Jeju | +49.6 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4641#D` | match (rerun) |
| B-014 | 5.1 text: Gangwon's predicted points difference v Anyang | +41.7 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4654#D` | match (rerun) |
| B-015 | 5.1 text: Gangwon's predicted points difference v Incheon | +25.2 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4646#D` | match (rerun) |
| B-016 | 5.1 text: share of the Jeju-Anyang gap carried by the record | ~0.5 | PB | `repo/plan/numbers_B.json` | `s51/record_share_of_gap/Jeju-Anyang` | differ: got 0.436513; printed as 'half'; the share is 0.44 (log create points of Gangwon: record +0.056 of +0.128, Elo +0.042, players and set block +0.030); 'almost all' for Anyang-Incheon holds (0.99) |
| B-017 | 5.1 text: range of the create points Gangwon concedes | 5.1 | PB | `repo/plan/numbers_B.json` | `s51/gangwon_create_conceded_range` | match (rerun) |
| B-018 | 5.1 text: create score change | 0.01 |  |  |  | external: illustrative value chosen for the sentence |
| B-019 | 5.1 text: worth of a 0.01 create score v Jeju | 0.59 | PB | `repo/plan/numbers_B.json` | `s51/create_score_001_points/Jeju` | match (rerun) |
| B-020 | 5.1 text: worth of a 0.01 create score v Incheon | 0.42 | PB | `repo/plan/numbers_B.json` | `s51/create_score_001_points/Incheon` | match (rerun) |
| B-021 | 5.1 text: creative midfielder worth more v Jeju than v Incheon | 40% | PB | `repo/plan/numbers_B.json` | `s51/create_more_than_incheon_pct_nearest_10/Jeju` | match (rerun) |
| B-022 | 5.1 text: creative midfielder worth more v Anyang than v Incheon | 20% | PB | `repo/plan/numbers_B.json` | `s51/create_more_than_incheon_pct_nearest_10/Anyang` | match (rerun) |
| B-023 | Figure 3 caption: date | 15 March 2026 | PB | `repo/plan/numbers_B.json` | `s51/gangwon_anyang_date` | match (rerun) |
| B-024 | Figure 3: formation of the eleven | 4-4-2 | R5 | `repo/figures/data_auxdfrn/story_fig3.json` | `rec_shape` | match (rerun) |
| B-025 | Figure 3: Gangwon create points v Anyang | 51.6 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4654#us_cr` | match (rerun) |
| B-026 | Figure 3: Gangwon create points v Jeju | 58.6 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4641#us_cr` | match (rerun) |
| B-027 | Figure 3: Gangwon create points v Incheon | 42.3 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4646#us_cr` | match (rerun) |
| B-028 | Figure 3: medium block (opponent's create points) v Anyang | 28.9 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4654#opp_cr` | match (rerun) |
| B-029 | Figure 3: medium block (opponent's create points) v Jeju | 27.9 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4641#opp_cr` | match (rerun) |
| B-030 | Figure 3: medium block (opponent's create points) v Incheon | 33.0 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4646#opp_cr` | match (rerun) |
| B-031 | Figure 3: points difference v Anyang | +41.73 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4654#D` | match (rerun) |
| B-032 | Figure 3: points difference v Jeju | +49.59 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4641#D` | match (rerun) |
| B-033 | Figure 3: points difference v Incheon | +25.21 | R5 | `repo/figures/data_auxdfrn/fig3a_v5_mu.csv` | `opp_id=4646#D` | match (rerun) |
| B-034 | 5.1 text: season of the Ulsan example | 2025 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `season` | match (rerun) |
| B-035 | 5.1 text: date v Suwon FC | 16 March | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/0/date` | match (rerun) |
| B-036 | 5.1 text: recommended formation v Suwon FC | 4-2-3-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/0/shape` | match (rerun) |
| B-037 | 5.1 text: date v Gimcheon Sangmu | 24 May | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/1/date` | match (rerun) |
| B-038 | 5.1 text: recommended formation v Gimcheon Sangmu | 4-1-2-2-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/1/shape` | match (rerun) |
| B-039 | 5.1 text: date v Jeju SK FC | 30 November | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/2/date` | match (rerun) |
| B-040 | 5.1 text: recommended formation v Jeju SK FC (kept) | 4-1-2-2-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/2/shape` | match (rerun) |
| B-041 | Figure 4 caption: number of opponents | 3 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_n_rounds` | match (rerun) |
| B-042 | Figure 4 caption: season | 2025 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `season` | match (rerun) |
| B-043 | Figure 4: date v Suwon FC | 16 March 2025 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/0/date_full` | match (rerun) |
| B-044 | Figure 4: formation v Suwon FC | 4-2-3-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/0/shape` | match (rerun) |
| B-045 | Figure 4: card of Lee Hui-gyun, create | +2.23 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/0/card_row` | match (rerun) |
| B-046 | Figure 4: card of Lee Hui-gyun, total | +4.83 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/0/card_total` | match (rerun) |
| B-047 | Figure 4: Suwon FC medium block v league mean | −32% | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/0/prof/1 (x-100)` | match (rerun) |
| B-048 | Figure 4: date v Gimcheon Sangmu | 24 May 2025 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/1/date_full` | match (rerun) |
| B-049 | Figure 4: formation v Gimcheon Sangmu | 4-1-2-2-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/1/shape` | match (rerun) |
| B-050 | Figure 4: card of Erick Samuel Farias, defending transition | +0.69 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/1/card_row` | match (rerun) |
| B-051 | Figure 4: card of Erick Samuel Farias, total | +1.68 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/1/card_total` | match (rerun) |
| B-052 | Figure 4: Gimcheon Sangmu transition v league mean | +47% | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/1/prof/8 (x100)` | match (rerun) |
| B-053 | Figure 4: date v Jeju SK FC | 30 November 2025 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/2/date_full` | match (rerun) |
| B-054 | Figure 4: formation v Jeju SK FC | 4-1-2-2-1 | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/2/shape` | match (rerun) |
| B-055 | Figure 4: card of Heo Yool, finish | +0.35 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/2/card_row` | match (rerun) |
| B-056 | Figure 4: card of Heo Yool, total | +0.91 | PB | `repo/plan/numbers_B.json` | `s51/ulsan_rounds/2/card_total` | match (rerun) |
| B-057 | Figure 4: Jeju SK FC low block v league mean | −30% | R7 | `data/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json` | `rounds/2/prof/2 (x-100)` | match (rerun) |
| B-058 | 5.2 text: date | 9 September 2026 | PB | `repo/plan/numbers_B.json` | `s52/date` | match (rerun) |
| B-059 | 5.2 text: Gangwon's league position | 4 | PB | `repo/plan/numbers_B.json` | `s52/gangwon_position_before` | match (rerun) |
| B-060 | 5.2 text: Jeonbuk's league position | 3 | PB | `repo/plan/numbers_B.json` | `s52/jeonbuk_position_before` | match (rerun) |
| B-061 | 5.2 text: Jeonbuk unbeaten run | 4 | PB | `repo/plan/numbers_B.json` | `s52/jeonbuk_unbeaten_run_before` | match (rerun) |
| B-062 | 5.2 text: minute of Jeonbuk's goal | 15 | PB | `repo/plan/numbers_B.json` | `s52/first_goal_minute` | match (rerun) |
| B-063 | 5.2 text: Gangwon's midfielders | 3 | PB | `repo/plan/numbers_B.json` | `s52/gangwon_midfield_starters` | match (rerun) |
| B-064 | 5.2 text: captain in 2025 | 2025 |  |  |  | external: club captaincy, not in the data |
| B-065 | 5.2 text: minutes played at the substitution | 55 | PB | `repo/plan/numbers_B.json` | `s52/sub_minutes_played` | match (rerun) |
| B-066 | 5.2 text: signed in January | January |  |  |  | external: transfer record, not in the data |
| B-067 | 5.2 text: the substitute's league goals of the season, all off the bench | 7 | PB | `repo/plan/numbers_B.json` | `s52/sub_goals_2026_before` | match (rerun) |
| B-068 | 5.2 text: from a back three | 3 |  |  |  | external: printed 'back three'; from match reports, not produced by the code |
| B-069 | 5.2 text: to a back four | 4 |  |  |  | external: printed 'back four'; shape change during the match, not in the data |
| B-070 | 5.2 text: equalizer minutes after the substitution | 3 | PB | `repo/plan/numbers_B.json` | `s52/equalizer_minutes_after_sub` | match (rerun) |
| B-071 | 5.2 text: final score | 1–1 | PB | `repo/plan/numbers_B.json` | `s52/final` | match (rerun) |
| B-072 | 5.2 text: card, create | +1.45 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `cr` | match (rerun) |
| B-073 | 5.2 text: card, set play | +0.77 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `sp` | match (rerun) |
| B-074 | 5.2 text: Jeonbuk's rise in set play | +0.49 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `ds (x-1)` | match (rerun) |
| B-075 | 5.2 text: Jeonbuk's rise in finish v the low block | +0.31 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `lb (x-1)` | match (rerun) |
| B-076 | 5.2 text: change in attack | 3.22 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `att` | match (rerun) |
| B-077 | 5.2 text: change in defence | 0.90 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `dfn (x-1)` | match (rerun) |
| B-078 | 5.2 text: net change | +2.31 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `total` | match (rerun) |
| B-079 | 5.2 text: Gangwon's expected create points with the coach's eleven | 42 | R5 | `repo/plan/logs/story_fig4_levels.out` | `re:^create\s+([0-9.]+)` | match (rerun) |
| B-080 | 5.2 text: Gangwon's expected points with the coach's eleven | 125 | PB | `repo/plan/numbers_B.json` | `s52/gangwon_mu_coach_xi_total` | match (rerun) |
| B-081 | Figure 5 caption: score at the substitution | 0–1 | PB | `repo/plan/numbers_B.json` | `s52/score_at_sub` | match (rerun) |
| B-082 | Figure 5 caption: date | 9 September 2026 | PB | `repo/plan/numbers_B.json` | `s52/date` | match (rerun) |
| B-083 | Figure 5: Build-up | +0.23 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `bu` | match (rerun) |
| B-084 | Figure 5: Create | +1.45 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `cr` | match (rerun) |
| B-085 | Figure 5: Finish | +0.49 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `fin` | match (rerun) |
| B-086 | Figure 5: Transition | +0.28 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `tr` | match (rerun) |
| B-087 | Figure 5: Set play | +0.77 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `sp` | match (rerun) |
| B-088 | Figure 5: High block | −0.22 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `hb` | match (rerun) |
| B-089 | Figure 5: Medium block | +0.11 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `mb` | match (rerun) |
| B-090 | Figure 5: Low block | −0.31 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `lb` | match (rerun) |
| B-091 | Figure 5: Defending transition | +0.01 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `dt` | match (rerun) |
| B-092 | Figure 5: Defending set play | −0.49 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `ds` | match (rerun) |
| B-093 | Figure 5: Attack | +3.22 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `att` | match (rerun) |
| B-094 | Figure 5: Defence | −0.90 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `dfn` | match (rerun) |
| B-095 | Figure 5: Total | +2.31 | R5 | `repo/figures/data_auxdfrn/story_v63.json` | `total` | match (rerun) |
| B-096 | 5.3 text: starts in Jeonbuk's league matches so far | 5 | PB | `repo/plan/numbers_B.json` | `s53/starts_through_red_card_match` | match (rerun) |
| B-097 | 5.3 text: date of the sending-off | 16 March 2025 | PB | `repo/plan/numbers_B.json` | `s53/red_card_date` | match (rerun) |
| B-098 | 5.3 text: score at the sending-off | 2–1 | PB | `repo/plan/numbers_B.json` | `s53/score_at_red_card` | match (rerun) |
| B-099 | 5.3 text: final score v Pohang Steelers | 2–2 | PB | `repo/plan/numbers_B.json` | `s53/final_red_card_match` | match (rerun) |
| B-100 | 5.3 text: date of the visit to FC Anyang | 30 March | PB | `repo/plan/numbers_B.json` | `s53/next_match_date` | match (rerun) |
| B-101 | 5.3 text: starts of the coach's pick that season | 1 | PB | `repo/plan/numbers_B.json` | `s53/pick_starts_before` | match (rerun) |
| B-102 | 5.3 text: added by the absent player in the pick's place | 4.64 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/0/total` | match (rerun) |
| B-103 | 5.3 text: of which in the medium block | 1.52 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/0/mb` | match (rerun) |
| B-104 | 5.3 text: of which in create | 1.27 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/0/cr` | match (rerun) |
| B-105 | 5.3 text: model's rank of the coach's pick | 1 | F6 | `repo/figures/data_auxdfrn/tableD7_v10.csv` | `player=Bismark Adjei Boateng#rank` | match (rerun) |
| B-106 | 5.3 text: pick ahead of Kwon Chang-hoon | 2.71 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/1/total (x-1)` | match (rerun) |
| B-107 | 5.3 text: Anyang's extra create points against Jeonbuk's medium block with Kwon | 1.43 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/1/mb (x-1)` | match (rerun) |
| B-108 | 5.3 text: Jeonbuk's fewer create points with Kwon | 0.87 | R5 | `repo/figures/data_auxdfrn/story_cards.json` | `fig5/rows/1/cr (x-1)` | match (rerun) |
| B-109 | 5.3 text: final score at FC Anyang | 1–0 | PB | `repo/plan/numbers_B.json` | `s53/final_next_match` | match (rerun) |
| B-110 | 5.3 text: first league win in | 5 | PB | `repo/plan/numbers_B.json` | `s53/first_win_in` | match (rerun) |
| B-111 | 5.3 text: test seasons | 2 | PB | `repo/plan/numbers_B.json` | `common/n_test_seasons` | match (rerun) |
| B-112 | 5.3 text: regular starters absent through suspension | 164 | R5 | `repo/figures/data_auxdfrn/absence_summary_aux.json` | `re:"4/5 기준 징계만": \{\s*"threshold": [^,]+,\s*"n": (\d+)` | match (rerun) |
| B-113 | 5.3 text: predicted points difference had they played | 2.68 | R5 | `repo/figures/data_auxdfrn/absence_summary_aux.json` | `re:"4/5 기준 징계만": \{[\s\S]*?"loss_mean": ([0-9.\-]+)` | match (rerun) |
| B-114 | 5.3 text: league points when the coach's replacement was the model's first choice | 0.47 | R5 | `repo/figures/data_auxdfrn/absence_summary_aux.json` | `re:"4/5 기준 징계만": \{[\s\S]*?"agree_pts": \[\s*([0-9.\-]+)` | match (rerun) |
| B-115 | Figure 6 caption: date | 30 March 2025 | PB | `repo/plan/numbers_B.json` | `s53/next_match_date_full` | match (rerun) |
| B-116 | Figure 6: Han Kook-young | +4.64 | F6 | `repo/figures/data_auxdfrn/tableD7_v10.csv` | `player=Han Kook-young#dD` | match (rerun) |
| B-117 | Figure 6: Bismark Adjei Boateng (coach's pick) | 0.00 | F6 | `repo/figures/data_auxdfrn/tableD7_v10.csv` | `player=Bismark Adjei Boateng#dD` | match (rerun) |
| B-118 | Figure 6: Kwon Chang-hoon | −2.71 | F6 | `repo/figures/data_auxdfrn/tableD7_v10.csv` | `player=Kwon Chang-hoon#dD` | match (rerun) |
| B-119 | 5.4 text: per 90 minutes | 90 | M1 | `repo/pipe/model/train_points_def.py` | `re:np\.maximum\(e\["mins"\], 1e-3\) / (90)\.0\)` | match (code) |
| B-120 | 5.4 text: outfield players | 586 | P2 | `repo/figures/data_auxd/fig6_stats_all.json` | `n` | match (rerun) |
| B-121 | 5.4 text: minimum minutes | 900 | P2 | `repo/pipe/player_points/final_count.py` | `re:a\.minutes >= (\d+)` | match (code) |
| B-122 | 5.4 text: seasons of the map | 2025 | P2 | `repo/pipe/recommend_auxv/fig6_data_tag.py` | `re:for season in \((\d+), \d+\)` | match (code) |
| B-123 | 5.4 text: seasons of the map | 2026 | P2 | `repo/pipe/recommend_auxv/fig6_data_tag.py` | `re:for season in \(\d+, (\d+)\)` | match (code) |
| B-124 | 5.4 text: 2025 Best XI | 2025 |  |  |  | external: league awards |
| B-125 | 5.4 text: top ranks of the two defenders on build-up and create | 30 | PB | `repo/plan/numbers_B.json` | `s54/defenders_bu_cr_bound` | match (rerun) |
| B-126 | 5.4 text: of 586 | 586 | P2 | `repo/figures/data_auxd/fig6_stats_all.json` | `n` | match (rerun) |
| B-127 | 5.4 text: top ranks of the two defenders in the high block | 9 | PB | `repo/plan/numbers_B.json` | `s54/defenders_hb_max_rank` | match (rerun) |
| B-128 | 5.4 text: 2025 most valuable player | 2025 |  |  |  | external: league awards |
| B-129 | 5.4 text: goals of the 2025 most valuable player | 13 |  |  |  | external: official season statistics; no release script counts goals per player (the 2025 shot table uses other player ids for this player) |
| B-130 | 5.4 text: assists of the 2025 most valuable player | 12 |  |  |  | external: official season statistics |
| B-131 | 5.4 text: top ranks of the four attackers on finish | 41 | PB | `repo/plan/numbers_B.json` | `s54/attackers_fin_max_rank` | match (rerun) |
| B-132 | 5.4 text: top ranks of the four attackers on transition | 32 | PB | `repo/plan/numbers_B.json` | `s54/attackers_tr_max_rank` | match (rerun) |
| B-133 | Figure 7 caption: outfield players | 586 | P2 | `repo/figures/data_auxd/fig6_stats_all.json` | `n` | match (rerun) |
| B-134 | Figure 7 caption: per 90 minutes | 90 | M1 | `repo/pipe/model/train_points_def.py` | `re:np\.maximum\(e\["mins"\], 1e-3\) / (90)\.0\)` | match (code) |
| B-135 | Figure 7 caption: minimum minutes | 900 | P2 | `repo/pipe/player_points/final_count.py` | `re:a\.minutes >= (\d+)` | match (code) |
| B-136 | Figure 7 caption: seasons | 2025 | P2 | `repo/pipe/recommend_auxv/fig6_data_tag.py` | `re:for season in \((\d+), \d+\)` | match (code) |
| B-137 | Figure 7 caption: seasons | 2026 | P2 | `repo/pipe/recommend_auxv/fig6_data_tag.py` | `re:for season in \(\d+, (\d+)\)` | match (code) |
| B-138 | Figure 7: legend of minutes | 1,000 | F7 | `repo/figures/fig6_v13.py` | `re:enumerate\(\[(\d+), \d+\]\)` | match (code) |
| B-139 | Figure 7: legend of minutes | 5,000 | F7 | `repo/figures/fig6_v13.py` | `re:enumerate\(\[\d+, (\d+)\]\)` | match (code) |
| B-140 | 5.5 text: season of Anyang's K League 2 title | 2024 | PB | `repo/plan/numbers_B.json` | `s55/anyang_k2_title_season` | match (rerun) |
| B-141 | 5.5 text: Anyang's final K League 1 position in 2025 | 8 | PB | `repo/plan/numbers_B.json` | `s55/anyang_k1_2025_final_position` | match (rerun) |
| B-142 | 5.5 text: first K League 1 season | 1 |  |  |  | external: printed 'first'; club history, the data start in 2024 |
| B-143 | 5.5 text: back fours of the coach in 2025 | 27 | PB | `repo/plan/numbers_B.json` | `s55/anyang_2025_back_four` | match (rerun) |
| B-144 | 5.5 text: league matches of Anyang in 2025 | 38 | PB | `repo/plan/numbers_B.json` | `s55/anyang_2025_matches` | match (rerun) |
| B-145 | 5.5 text: season of the strip | 2026 | PB | `repo/plan/numbers_B.json` | `s55/season` | match (rerun) |
| B-146 | 5.5 text: the coach began with a back three | 3 | PB | `repo/plan/numbers_B.json` | `s55/coach_first_back` | match (rerun) |
| B-147 | 5.5 text: returned to a back four | 4 | PB | `repo/plan/numbers_B.json` | `s55/coach_back_four_from_back` | match (rerun) |
| B-148 | 5.5 text: date of the visit to Gimcheon Sangmu | 12 April | PB | `repo/plan/numbers_B.json` | `s55/coach_back_four_from` | match (rerun) |
| B-149 | 5.5 text: back line of the recommendation | 4 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `re:"seq_rec": "(4)4{34}"` | match (rerun) |
| B-150 | 5.5 text: matches with a recommended back four | 35 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `n_back4` | match (rerun) |
| B-151 | 5.5 text: first match | 2 March | PB | `repo/plan/numbers_B.json` | `s55/first_date` | match (rerun) |
| B-152 | 5.5 text: last match | 7 November | PB | `repo/plan/numbers_B.json` | `s55/last_date` | match (rerun) |
| B-153 | 5.5 text: matches with a back three | 6 | PB | `repo/plan/numbers_B.json` | `s55/back_three/n` | match (rerun) |
| B-154 | 5.5 text: wins with a back three | 1 | PB | `repo/plan/numbers_B.json` | `s55/back_three/w` | match (rerun) |
| B-155 | 5.5 text: draws with a back three | 3 | PB | `repo/plan/numbers_B.json` | `s55/back_three/d` | match (rerun) |
| B-156 | 5.5 text: defeats with a back three | 2 | PB | `repo/plan/numbers_B.json` | `s55/back_three/l` | match (rerun) |
| B-157 | 5.5 text: league points per match with a back three | 1.00 | PB | `repo/plan/numbers_B.json` | `s55/back_three/ppm` | match (rerun) |
| B-158 | 5.5 text: matches with a back four | 29 | PB | `repo/plan/numbers_B.json` | `s55/back_four/n` | match (rerun) |
| B-159 | 5.5 text: wins with a back four | 10 | PB | `repo/plan/numbers_B.json` | `s55/back_four/w` | match (rerun) |
| B-160 | 5.5 text: draws with a back four | 10 | PB | `repo/plan/numbers_B.json` | `s55/back_four/d` | match (rerun) |
| B-161 | 5.5 text: defeats with a back four | 9 | PB | `repo/plan/numbers_B.json` | `s55/back_four/l` | match (rerun) |
| B-162 | 5.5 text: league points per match with a back four | 1.38 | PB | `repo/plan/numbers_B.json` | `s55/back_four/ppm` | match (rerun) |
| B-163 | 5.5 text: the tool's back four from the first match | 1 | PB | `repo/plan/numbers_B.json` | `s55/rec_first_back_four_match` | match (rerun) |
| B-164 | 5.5 text: the coach's back four after | 6 | PB | `repo/plan/numbers_B.json` | `s55/coach_matches_before_back_four` | match (rerun) |
| B-165 | Figure 8 caption: season | 2026 | PB | `repo/plan/numbers_B.json` | `s55/season` | match (rerun) |
| B-166 | Figure 8 caption: league matches | 35 | PB | `repo/plan/numbers_B.json` | `s55/n_matches` | match (rerun) |
| B-167 | Figure 8 caption: dark cells | 3 | F8 | `repo/figures/fig7_v11.py` | `re:if back == (3):` | match (code) |
| B-168 | Figure 8 caption: light cells | 4 | F8 | `repo/figures/fig7_v11.py` | `re:fig\.text\(x, yc, "(4)"` | match (code) |
| B-169 | Figure 8: a back four in all ... matches | 35 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `n_back4` | match (rerun) |
| B-170 | Figure 8: cells of the recommendation (35 matches) | 44444444444444444444444444444444444 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `re:"seq_rec": "(4{35})"` | match (rerun) |
| B-171 | Figure 8: cells of the coach (35 matches) | 33333344444444444444444444444444444 | R5 | `repo/figures/data_auxdfrn/story_anyang35.json` | `re:"seq_coach": "(3{6}4{29})"` | match (rerun) |
| B-172 | Figure 8: matches of the first period | 6 | PB | `repo/plan/numbers_B.json` | `s55/back_three/n` | match (rerun) |
| B-173 | Figure 8: league points per match, first period | 1.00 | PB | `repo/plan/numbers_B.json` | `s55/back_three/ppm` | match (rerun) |
| B-174 | Figure 8: dates of the first period | 2 Mar – 5 Apr | PB | `repo/plan/numbers_B.json` | `s55/back_three/period` | match (rerun) |
| B-175 | Figure 8: matches of the second period | 29 | PB | `repo/plan/numbers_B.json` | `s55/back_four/n` | match (rerun) |
| B-176 | Figure 8: league points per match, second period | 1.38 | PB | `repo/plan/numbers_B.json` | `s55/back_four/ppm` | match (rerun) |
| B-177 | Figure 8: dates of the second period | 12 Apr – 7 Nov | PB | `repo/plan/numbers_B.json` | `s55/back_four/period` | match (rerun) |
| B-178 | 6 text: Anyang's league position | 11 | PB | `repo/plan/numbers_B.json` | `s6/anyang_position_before` | match (rerun) |
| B-179 | 6 text: first K League 1 season | 1 |  |  |  | external: printed 'first'; club history |
| B-180 | 6 text: Anyang's losing run | 3 | PB | `repo/plan/numbers_B.json` | `s6/anyang_losing_run_before` | match (rerun) |
| B-181 | 6 text: Daejeon's league position | 3 | PB | `repo/plan/numbers_B.json` | `s6/daejeon_position_before` | match (rerun) |
| B-182 | 6 text: date | 24 August 2025 | PB | `repo/plan/numbers_B.json` | `s6/date` | match (rerun) |
| B-183 | 6 text: coach's formation | 4-1-2-2-1 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `coach_shape` | match (rerun) |
| B-184 | 6 text: league start of the defensive midfielder | 2 | PB | `repo/plan/numbers_B.json` | `s6/dm_starts_through` | match (rerun) |
| B-185 | 6 text: recommended formation | 4-4-2 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `rec_shape` | match (rerun) |
| B-186 | 6 text: starters kept | 7 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `kept` | match (rerun) |
| B-187 | 6 text: starters changed | 4 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `changed` | match (rerun) |
| B-188 | 6 text: predicted points difference gained | 14.96 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `rec_gain` | match (rerun) |
| B-189 | 6 text: worth of the single change | 10.94 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `mo_total` | match (rerun) |
| B-190 | 6 text: rise of Anyang's create points | 7% | PB | `repo/plan/numbers_B.json` | `s6/swap_pct/create` | match (rerun) |
| B-191 | 6 text: rise of Anyang's finish points | 10% | PB | `repo/plan/numbers_B.json` | `s6/swap_pct/finish` | match (rerun) |
| B-192 | 6 text: cut in Daejeon's create points against the medium block | 6% | PB | `repo/plan/numbers_B.json` | `s6/swap_pct/opp_create_medium_block` | match (rerun) |
| B-193 | 6 text: medium block bar | 3.12 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `mo_card/미드 블록` | match (rerun) |
| B-194 | 6 text: Daejeon's expected create points | 51 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_pred.csv` | `xi=감독 11명&team=대전#mu_cr` | match (rerun) |
| B-195 | 6 text: Daejeon's expected points | 128 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_pred.csv` | `xi=감독 11명&team=대전#mu_total` | match (rerun) |
| B-196 | 6 text: three lines of the summary | 3 |  |  |  | external: printed 'three lines'; counts the items of the sentence |
| B-197 | 6 text: formation of the summary | 4-4-2 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `rec_shape` | match (rerun) |
| B-198 | 6 text: first hour | 60 | R5 | `repo/pipe/recommend/figcand/fig8_anyang.py` | `re:seg\.elapsed <= (60)\)` | match (code) |
| B-199 | 6 text: Anyang's create points in the first hour | 26 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `cr60_actual` | match (rerun) |
| B-200 | 6 text: forecast create points in the first hour | 20.7 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `cr60_expected` | match (rerun) |
| B-201 | 6 text: Daejeon's first goal | 1 | PB | `repo/plan/numbers_B.json` | `s6/goals/0/minute_n` | match (rerun) |
| B-202 | 6 text: Yago Cesar's equalizer | 45+3′ | PB | `repo/plan/numbers_B.json` | `s6/goals/1/minute` | match (rerun) |
| B-203 | 6 text: recommended players brought on at half-time | 2 | PB | `repo/plan/numbers_B.json` | `s6/rec_ins_on_at_half_time` | match (rerun) |
| B-204 | 6 text: players the recommendation added | 4 | PB | `repo/plan/numbers_B.json` | `s6/rec_ins` | match (rerun) |
| B-205 | 6 text: Anyang's phase points before the change | 71 | PB | `repo/plan/numbers_B.json` | `s6/points_before_change/4654` | match (rerun) |
| B-206 | 6 text: Daejeon's phase points before the change | 69 | PB | `repo/plan/numbers_B.json` | `s6/points_before_change/4657` | match (rerun) |
| B-207 | 6 text: Anyang's phase points after the change | 85 | PB | `repo/plan/numbers_B.json` | `s6/points_after_change/4654` | match (rerun) |
| B-208 | 6 text: Daejeon's phase points after the change | 62 | PB | `repo/plan/numbers_B.json` | `s6/points_after_change/4657` | match (rerun) |
| B-209 | 6 text: per 90 minutes | 90 | R5 | `repo/pipe/recommend/figcand/fig8.py` | `re:\* (90)\.0 / \(b - a\)` | match (code) |
| B-210 | 6 text: difference per 90 minutes before the change | +3.6 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `pd90_before` | match (rerun) |
| B-211 | 6 text: difference per 90 minutes after the change | +40.2 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `pd90_after` | match (rerun) |
| B-212 | 6 text: Daejeon ahead again | 59′ | PB | `repo/plan/numbers_B.json` | `s6/goals/2/minute` | match (rerun) |
| B-213 | 6 text: Matheus Oliveira's equalizer | 75′ | PB | `repo/plan/numbers_B.json` | `s6/goals/3/minute` | match (rerun) |
| B-214 | 6 text: Matheus Oliveira's winner | 90+2′ | PB | `repo/plan/numbers_B.json` | `s6/goals/4/minute` | match (rerun) |
| B-215 | 6 text: final score | 3–2 | PB | `repo/plan/numbers_B.json` | `s6/final` | match (rerun) |
| B-216 | 6 text: three things the tool gives | 3 |  |  |  | external: printed 'three things'; counts the items of the sentence |
| B-217 | 6 text: test seasons | 2 | PB | `repo/plan/numbers_B.json` | `common/n_test_seasons` | match (rerun) |
| B-218 | 6 text: npxG difference per 90 minutes | 90 | R4 | `repo/pipe/recommend/evalc/evalc.py` | `re:d_post / \(T - ton\) \* (90)\.0` | match (code) |
| B-219 | 6 text: flow of the recommended substitutes (Table 4, Ours) | 0.052 | R4 | `data/pipe/recommend_auxdfrn/evalc/table3_auxdfrn.csv` | `family=prop&season=avg&metric=flow#est` | match (rerun) |
| B-220 | Figure 9 caption: date | 24 August 2025 | PB | `repo/plan/numbers_B.json` | `s6/date` | match (rerun) |
| B-221 | Figure 9: coach's formation | 4-1-2-2-1 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `coach_shape` | match (rerun) |
| B-222 | Figure 9: Han Ga-ram | off 46′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Han Ga-ram` | match (rerun) |
| B-223 | Figure 9: Yago Cesar | off 77′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Yago Cesar` | match (rerun) |
| B-224 | Figure 9: recommended formation | 4-4-2 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_numbers.json` | `rec_shape` | match (rerun) |
| B-225 | Figure 9: Kim Jeong-hyeon | on 46′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Kim Jeong-hyeon` | match (rerun) |
| B-226 | Figure 9: Matheus Oliveira (left) | on 46′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Matheus Oliveira` | match (rerun) |
| B-227 | Figure 9: card, Build-up | −0.05 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#bu` | match (rerun) |
| B-228 | Figure 9: card, Create | +2.45 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#cr` | match (rerun) |
| B-229 | Figure 9: card, Finish | +1.78 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#fin` | match (rerun) |
| B-230 | Figure 9: card, Transition | +0.37 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#tr` | match (rerun) |
| B-231 | Figure 9: card, Set play | +0.79 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#sp` | match (rerun) |
| B-232 | Figure 9: card, High block | −0.15 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#hb` | match (rerun) |
| B-233 | Figure 9: card, Medium block | +3.12 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#mb` | match (rerun) |
| B-234 | Figure 9: card, Low block | +0.98 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#lb` | match (rerun) |
| B-235 | Figure 9: card, Defending transition | +0.63 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#dt` | match (rerun) |
| B-236 | Figure 9: card, Defending set play | +1.01 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#ds` | match (rerun) |
| B-237 | Figure 9: card, Total | +10.94 | R5 | `repo/figures/data_auxdfrn/fig8_anyang_daejeon_card.csv` | `card=한 명: Han Ga-ram → Matheus Oliveira#total` | match (rerun) |
| B-238 | Figure 9: Matheus Oliveira (right) | on 46′ | PB | `repo/plan/numbers_B.json` | `s6/figure_sub_labels/Matheus Oliveira` | match (rerun) |
| B-239 | Figure 9: goal | 75′ | PB | `repo/plan/numbers_B.json` | `s6/goals/3/minute` | match (rerun) |
| B-240 | Figure 9: goal | 90+2′ | PB | `repo/plan/numbers_B.json` | `s6/goals/4/minute` | match (rerun) |
| B-241 | Figure 9: score after goal 1 | 0–1 | PB | `repo/plan/numbers_B.json` | `s6/goals/0/score` | match (rerun) |
| B-242 | Figure 9: score after goal 2 | 1–1 | PB | `repo/plan/numbers_B.json` | `s6/goals/1/score` | match (rerun) |
| B-243 | Figure 9: score after goal 3 | 1–2 | PB | `repo/plan/numbers_B.json` | `s6/goals/2/score` | match (rerun) |
| B-244 | Figure 9: score after goal 4 | 2–2 | PB | `repo/plan/numbers_B.json` | `s6/goals/3/score` | match (rerun) |
| B-245 | Figure 9: score after goal 5 | 3–2 | PB | `repo/plan/numbers_B.json` | `s6/goals/4/score` | match (rerun) |
| B-246 | Figure 9: legend of the time course | five | F9 | `repo/figures/fig8_v13.py` | `re:"Sum of the (five)"` | match (code) |
| C-001 | Front matter · paper ID | 235 |  |  |  | external: submission ID of the conference |
| C-002 | Figure 1 · record size 72×12×10×2 · rows | 72 | PC | `repo/plan/numbers_C.json` | `model_sizes/tensor_index/1` | match (rerun) |
| C-003 | Figure 1 · record size 72×12×10×2 · zones | 12 | PC | `repo/plan/numbers_C.json` | `model_sizes/tensor_index/2` | match (rerun) |
| C-004 | Figure 1 · record size 72×12×10×2 · phases | 10 | PC | `repo/plan/numbers_C.json` | `model_sizes/tensor_index/3` | match (rerun) |
| C-005 | Figure 1 · record size 72×12×10×2 · faces | 2 | PC | `repo/plan/numbers_C.json` | `model_sizes/tensor_index/0` | match (rerun) |
| C-006 | Figure 1 · match vector e_k in R^16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-007 | 3.1 · data from 2024 | 2024 | PC | `repo/plan/numbers_C.json` | `seasons/first` | match (rerun) |
| C-008 | 3.1 · data to 2026 | 2026 | PC | `repo/plan/numbers_C.json` | `seasons/last` | match (rerun) |
| C-009 | 3.1 · matches with provider phase labels | 329 | P1 | `repo/plan/data_numbers.json` | `phase_labelled_matches/total` | match (rerun) |
| C-010 | 3.1 · macro F1 over five classes | 5 | D1 | `repo/pipe/labels/select_lambda.py` | `re:f1 = \[2 \* e\[f"tp\{k\}"\] / max\(2 \* e\[f"tp\{k\}"\] \+ e\[f"fp\{k\}"\] \+ e\[f"fn\{k\}"\], 1\) for k in range\((\d+)\)\]` | match (code) |
| C-011 | 3.1 · classifier macro F1 2024 | 0.835 | D1 | `data/pipe/labels/check/merge.csv` | `경기=2024 정렬(5폴드)&d=1.0#F1_평균` | match (saved output) |
| C-012 | 3.1 · classifier macro F1 2025 | 0.832 | D1 | `data/pipe/labels/check/merge.csv` | `경기=2025 정렬(y24)&d=1.0#F1_평균` | match (saved output) |
| C-013 | 3.1 · classifier macro F1 2026 | 0.823 | D1 | `data/pipe/labels/check/merge.csv` | `경기=2026 정렬(y2425)&d=1.0#F1_평균` | match (saved output) |
| C-014 | 3.1 · possession change: two touches | 2 | D1 | `repo/pipe/labels/attempts.py` | `re:CLEAR_TOUCH, CLEAR_SEC = (\d+), [0-9.]+` | match (code) |
| C-015 | 3.1 · possession change: two seconds | 2 | D1 | `repo/pipe/labels/attempts.py` | `re:CLEAR_TOUCH, CLEAR_SEC = \d+, ([0-9.]+)` | match (code) |
| C-016 | 3.1 · strong pressure: first exceeds 0.9 | 0.9 | D2 | `repo/pipe/press/prs_lib.py` | `re:^PRESS_P = ([0-9.]+)` | match (code) |
| C-017 | 3.1 · pressing participant: pressure above 0.5 | 0.5 | D2 | `repo/pipe/press/rows_da.py` | `re:^TAU = ([0-9.]+)` | match (code) |
| C-018 | 3.1 · counter-press: ball lost in the five seconds before | 5 | D2 | `repo/pipe/press/rows_da.py` | `re:^CP_MS = ([0-9.]+) (x0.001)` | match (code) |
| C-019 | 3.1 · collective pressing: two or more defenders | 2 | D2 | `repo/pipe/press/rows_da.py` | `re:S\.n_part >= (\d+)` | match (code) |
| C-020 | 3.1 · pressure: one defender | 1 | D2 | `repo/pipe/press/rows_da.py` | `re:pressure: not a counter-press and (\d+) participant` | match (code) |
| C-021 | 3.1 · outcome: regain within five seconds | 5 | D2 | `repo/pipe/press/prs_lib.py` | `re:^WIN_MS = (\d+) (x0.001)` | match (code) |
| C-022 | 3.1 · outcome: pass or cross at least 8 m backward | 8 | D2 | `repo/pipe/press/rows_da.py` | `re:^BACK_M = (-?[0-9.]+) (x-1)` | match (code) |
| C-023 | 3.1 · outcome: backward within five seconds | 5 | D2 | `repo/pipe/press/prs_lib.py` | `re:^WIN_MS = (\d+) (x0.001)` | match (code) |
| C-024 | 3.1 · DEFCON in two rows | 2 | PC | `repo/plan/numbers_C.json` | `tensor/groups/offball_defending` | match (rerun) |
| C-025 | 3.1 · tracked matches 2024-25 | 906 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024-25 total/tracked` | match (rerun) |
| C-026 | 3.1 · team-matches 2024-25 | 1,812 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024-25 total/team_matches` | match (rerun) |
| C-027 | 3.1 · possessions 2024-25 | 185,414 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024-25 total/possessions` | match (rerun) |
| C-028 | 3.2 · level 0 (build-up, transition, set play) | 0 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[(\d+), \d+, \d+, \d+, \d+\]\)` | match (code) |
| C-029 | 3.2 · level 1 for create | 1 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, (\d+), \d+, \d+, \d+\]\)` | match (code) |
| C-030 | 3.2 · level 3 for finish | 3 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, (\d+), \d+, \d+\]\)` | match (code) |
| C-031 | 3.2 · shot worth level 6 | 6 | D1 | `repo/pipe/labels/points.py` | `re:^SHOT = (\d+)` | match (code) |
| C-032 | 3.2 · Equation (1) · 6 − h | 6 | D1 | `repo/pipe/labels/points.py` | `re:^SHOT = (\d+)` | match (code) |
| C-033 | 3.2 · build-up straight into finish gives build-up 3 points | 3 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, (\d+), \d+, \d+\]\)` | match (code) |
| C-034 | 3.2 · Figure 2 text · badge +1 | +1 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/0` | match (rerun) |
| C-035 | 3.2 · Figure 2 text · badge +2 | +2 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/1` | match (rerun) |
| C-036 | 3.2 · Figure 2 text · badge +3 | +3 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/2` | match (rerun) |
| C-037 | 3.2 · team points per average match 2024-25 | 117 | P1 | `repo/plan/data_numbers.json` | `table1_mean_total_2024_25` | match (rerun) |
| C-038 | 3.2 · of them in create | 41 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25/cr` | match (rerun) |
| C-039 | 3.2 · r(D, npxG difference) | 0.70 | P1 | `repo/plan/data_numbers.json` | `r_D_npxg_diff/r` | match (rerun) |
| C-040 | Table 1 · Build-up · level | 0 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[(\d+), \d+, \d+, \d+, \d+\]\)` | match (code) |
| C-041 | Table 1 · Create · level | 1 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, (\d+), \d+, \d+, \d+\]\)` | match (code) |
| C-042 | Table 1 · Finish · level | 3 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, (\d+), \d+, \d+\]\)` | match (code) |
| C-043 | Table 1 · Transition · level | 0 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, \d+, (\d+), \d+\]\)` | match (code) |
| C-044 | Table 1 · Set play · level | 0 | D1 | `repo/pipe/labels/points.py` | `re:^H = np\.array\(\[\d+, \d+, \d+, \d+, (\d+)\]\)` | match (code) |
| C-045 | Table 1 · Build-up · mean points per team-match | 18.9 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25/bu` | match (rerun) |
| C-046 | Table 1 · Create · mean points per team-match | 40.9 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25/cr` | match (rerun) |
| C-047 | Table 1 · Finish · mean points per team-match | 17.9 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25/fin` | match (rerun) |
| C-048 | Table 1 · Transition · mean points per team-match | 21.4 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25/tr` | match (rerun) |
| C-049 | Table 1 · Set play · mean points per team-match | 18.0 | P1 | `repo/plan/data_numbers.json` | `table1_mean_points_2024_25/sp` | match (rerun) |
| C-050 | Figure 2 · badge +1 | +1 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/0` | match (rerun) |
| C-051 | Figure 2 · badge +2 | +2 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/1` | match (rerun) |
| C-052 | Figure 2 · badge +3 | +3 | PC | `repo/plan/numbers_C.json` | `fig2/segment_points/2` | match (rerun) |
| C-053 | Figure 2 caption · date 9 March 2025 | 2025-03-09 | PC | `repo/plan/numbers_C.json` | `fig2/date` | match (rerun) |
| C-054 | 3.3.1 · w_p one for every starter when forecasting | 1 | M1 | `repo/pipe/model/train_points_def.py` | `re:w0\.append\(([0-9.]+) if bool\(r\.started\) else 0\.0\)` | match (code) |
| C-055 | 3.3.1 · 72 rows | 72 | PC | `repo/plan/numbers_C.json` | `tensor/rows` | match (rerun) |
| C-056 | 3.3.1 · 12 pitch zones | 12 | D2 | `repo/pipe/tensor/config.py` | `re:^NZ = (\d+)` | match (code) |
| C-057 | 3.3.1 · ten input phases | 10 | PC | `repo/plan/numbers_C.json` | `tensor/phases` | match (rerun) |
| C-058 | 3.3.1 · two faces | 2 | D2 | `repo/pipe/tensor/assemble.py` | `re:np\.zeros\(\(C, CFG\.NZ, CFG\.NP, (\d+)\), np\.float32\)` | match (code) |
| C-059 | 3.3.1 · three scalars | 3 | M1 | `repo/pipe/model/inputs.py` | `re:sidx = nc \+ np\.arange\((\d+)\)` | match (code) |
| C-060 | 3.3.1 · four bands | 4 | PC | `repo/plan/numbers_C.json` | `tensor/bands` | match (rerun) |
| C-061 | 3.3.1 · lanes of band 1 | 3 | PC | `repo/plan/numbers_C.json` | `tensor/lanes_by_band/0` | match (rerun) |
| C-062 | 3.3.1 · lanes of band 2 | 1 | PC | `repo/plan/numbers_C.json` | `tensor/lanes_by_band/1` | match (rerun) |
| C-063 | 3.3.1 · lanes of band 3 | 3 | PC | `repo/plan/numbers_C.json` | `tensor/lanes_by_band/2` | match (rerun) |
| C-064 | 3.3.1 · lanes of band 4 | 5 | PC | `repo/plan/numbers_C.json` | `tensor/lanes_by_band/3` | match (rerun) |
| C-065 | Table 2 caption · 72 rows | 72 | PC | `repo/plan/numbers_C.json` | `tensor/rows` | match (rerun) |
| C-066 | Table 2 · Passes · rows | 12 | PC | `repo/plan/numbers_C.json` | `tensor/groups/passes` | match (rerun) |
| C-067 | Table 2 · Crosses and restarts · rows | 10 | PC | `repo/plan/numbers_C.json` | `tensor/groups/crosses_restarts` | match (rerun) |
| C-068 | Table 2 · Receptions, carries, take-ons, bad touches · rows | 5 | PC | `repo/plan/numbers_C.json` | `tensor/groups/receptions_carries_takeons_badtouches` | match (rerun) |
| C-069 | Table 2 · Shots · rows | 3 | PC | `repo/plan/numbers_C.json` | `tensor/groups/shots` | match (rerun) |
| C-070 | Table 2 · Tackles ... blocks · rows | 16 | PC | `repo/plan/numbers_C.json` | `tensor/groups/defensive_actions` | match (rerun) |
| C-071 | Table 2 · Goalkeeper actions · rows | 5 | PC | `repo/plan/numbers_C.json` | `tensor/groups/goalkeeper` | match (rerun) |
| C-072 | Table 2 · Runs · rows | 8 | PC | `repo/plan/numbers_C.json` | `tensor/groups/runs` | match (rerun) |
| C-073 | Table 2 · Unused passing options · rows | 2 | PC | `repo/plan/numbers_C.json` | `tensor/groups/passing_options` | match (rerun) |
| C-074 | Table 2 · Pressing · rows | 9 | PC | `repo/plan/numbers_C.json` | `tensor/groups/pressing` | match (rerun) |
| C-075 | Table 2 · Off-ball defending · rows | 2 | PC | `repo/plan/numbers_C.json` | `tensor/groups/offball_defending` | match (rerun) |
| C-076 | 3.3.2 · the 12 zones | 12 | D2 | `repo/pipe/tensor/config.py` | `re:^NZ = (\d+)` | match (code) |
| C-077 | 3.3.2 · two faces over 12 zones, 24 numbers | 24 | PC | `repo/plan/numbers_C.json` | `model_sizes/zone_map_in` | match (rerun) |
| C-078 | 3.3.2 · match vector of 16 numbers | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-079 | 3.3.2 · zone map: four numbers | 4 | M1 | `repo/pipe/model/nets.py` | `re:self\.percat = nn\.Linear\(self\.NF \* NB, (\d+)\)` | match (code) |
| C-080 | 3.3.2 · family map: eight numbers | 8 | M1 | `repo/pipe/model/nets.py` | `re:fw=(\d+), zconv` | match (code) |
| C-081 | 3.3.2 · three family summaries | 3 | PC | `repo/plan/numbers_C.json` | `model_sizes/families` | match (rerun) |
| C-082 | 3.3.2 · family summaries, 24 numbers | 24 | PC | `repo/plan/numbers_C.json` | `model_sizes/merge_in` | match (rerun) |
| C-083 | 3.3.2 · merge map into 16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-084 | 3.3.2 · phase gain of 16 numbers | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-085 | 3.3.2 · three scalars | 3 | M1 | `repo/pipe/model/inputs.py` | `re:sidx = nc \+ np\.arange\((\d+)\)` | match (code) |
| C-086 | 3.3.2 · scalar map into 16 numbers | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-087 | 3.3.2 · 32 joined numbers | 32 | PC | `repo/plan/numbers_C.json` | `model_sizes/output_map_in` | match (rerun) |
| C-088 | 3.3.2 · one match becomes 16 numbers | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-089 | 3.3.3 · up to the last 96 matches | 96 | M1 | `repo/pipe/model/mcommon.py` | `re:^HIST_K = (\d+)` | match (code) |
| C-090 | 3.3.3 · recency weight 2^(−Δt/45) | 45 | M1 | `repo/pipe/model/train_npxg.py` | `re:self\.lam = math\.log\(2\) / ([0-9.]+)` | match (code) |
| C-091 | 3.3.3 · u of 16 numbers | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-092 | 3.3.3 · E(Δt) in 16 numbers | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-093 | 3.3.3 · example: a match six weeks ago | 6 |  |  |  | external: printed 'six'; example chosen for the text |
| C-094 | 3.3.3 · about 60% as much as last week's | ~60 | PC | `repo/plan/numbers_C.json` | `arithmetic/recency_six_weeks_vs_last_week (x100)` | match (rerun) |
| C-095 | 3.3.4 · ten scores | 10 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.head = nn\.Linear\(h, (\d+)\)` | match (code) |
| C-096 | 3.3.4 · example: attacking score of 0.1 | 0.1 |  |  |  | external: example chosen for the text |
| C-097 | 3.3.4 · about 10.5% more expected points | 10.5 | PC | `repo/plan/numbers_C.json` | `arithmetic/attack_score_0_1_gain (x100)` | match (rerun) |
| C-098 | 3.3.4 · exp(0.1) | 0.1 |  |  |  | external: example value restated |
| C-099 | 3.3.4 · exp(0.1) ≈ 1.105 | 1.105 | PC | `repo/plan/numbers_C.json` | `arithmetic/exp_0_1` | match (rerun) |
| C-100 | 3.3.4 · example: defending score of 0.1 | 0.1 |  |  |  | external: example chosen for the text |
| C-101 | 3.3.4 · about 9.5% fewer opponent points | 9.5 | PC | `repo/plan/numbers_C.json` | `arithmetic/defence_score_0_1_cut (x100)` | match (rerun) |
| C-102 | 3.3.5 · MLP returns five numbers | 5 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.g = nn\.Sequential\(nn\.Dropout\(drop\), nn\.Linear\(h, h\), nn\.ReLU\(\), nn\.Linear\(h, (\d+)\)\)` | match (code) |
| C-103 | 3.3.5 · two learned side vectors | 2 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.side = nn\.Embedding\((\d+), h\)` | match (code) |
| C-104 | 3.3.5 · side vectors of 16 numbers | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-105 | 3.3.5 · PMA with one learned query | 1 | M1 | `repo/pipe/model/nets.py` | `re:self\.seed = nn\.Parameter\(torch\.randn\(1, (\d+), d\)` | match (code) |
| C-106 | 3.3.6 · team records: 45-day half-life | 45 | D1 | `repo/pipe/labels/points_eval.py` | `re:; HALF = ([0-9.]+)` | match (code) |
| C-107 | 3.3.7 · player points in 90 minutes | 90 | M1 | `repo/pipe/model/train_points_def.py` | `re:e\["mins"\], 1e-3\) / ([0-9.]+)\)` | match (code) |
| C-108 | 3.3.7 · player-points weight 0.1 for 2025 | 0.1 | M1 | `data/pipe/model/points_v3_auxd/A_aux/result.json` | `aux_lam` | match (rerun) |
| C-109 | 3.3.7 · player-points weight 0.3 for 2026 | 0.3 | M1 | `data/pipe/model/points_v3_auxd/B_aux/result.json` | `aux_lam` | match (rerun) |
| C-110 | 3.3.7 · validation: last 20% of training matches | 20 | PC | `repo/plan/numbers_C.json` | `splits/2025/val_share (x100)` | match (rerun) |
| C-111 | 3.3.7 · predictions average five seeds | 5 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--seeds (\d+) --player-aux` | match (code) |
| C-112 | A.1 · Elo K-factor | 30 | D1 | `repo/pipe/labels/team_terms.py` | `re:HALF, N0, K_ELO, H_ELO = [0-9.]+, [0-9.]+, ([0-9.]+), [0-9.]+` | match (code) |
| C-113 | A.1 · Elo home advantage inside the update | 100 | D1 | `repo/pipe/labels/team_terms.py` | `re:HALF, N0, K_ELO, H_ELO = [0-9.]+, [0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-114 | A.1 · formula: weight 2^(−Δt/45) (numerator) | 45 | D1 | `repo/pipe/labels/points_eval.py` | `re:; HALF = ([0-9.]+)` | match (code) |
| C-115 | A.1 · formula: weight 2^(−Δt/45) (denominator) | 45 | D1 | `repo/pipe/labels/points_eval.py` | `re:; HALF = ([0-9.]+)` | match (code) |
| C-116 | A.1 · weights halve every 45 days | 45 | D1 | `repo/pipe/labels/points_eval.py` | `re:; HALF = ([0-9.]+)` | match (code) |
| C-117 | A.1 · kappa bu | 0.675 | PC | `repo/plan/numbers_C.json` | `kappa/bu` | match (rerun) |
| C-118 | A.1 · kappa cr | 0.384 | PC | `repo/plan/numbers_C.json` | `kappa/cr` | match (rerun) |
| C-119 | A.1 · kappa fin | 0.568 | PC | `repo/plan/numbers_C.json` | `kappa/fin` | match (rerun) |
| C-120 | A.1 · kappa tr | 0.511 | PC | `repo/plan/numbers_C.json` | `kappa/tr` | match (rerun) |
| C-121 | A.1 · kappa sp | 2.56 | PC | `repo/plan/numbers_C.json` | `kappa/sp` | match (rerun) |
| C-122 | A.1 · kappa: matches that hold twenty segments | 20 | D1 | `repo/pipe/labels/points_eval.py` | `re:return \{EN\[k\]: ([0-9.]+) / float\(m\[k\]\)` | match (code) |
| C-123 | A.1 · standardized on the first 80% of training matches | 80 | M1 | `repo/pipe/model/train_points_def.py` | `re:cut = int\(([0-9.]+) \* len\(train_m\)\) (x100)` | match (code) |
| C-124 | A.2 · dropout before W_o | 0.2 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--drop", type=float, default=([0-9.]+)` | match (code) |
| C-125 | A.2 · head W_h maps 16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-126 | A.2 · to 10 numbers | 10 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.head = nn\.Linear\(h, (\d+)\)` | match (code) |
| C-127 | A.2 · one set-attention block | 1 | PC | `repo/plan/numbers_C.json` | `model_sizes/set_attention_blocks` | match (rerun) |
| C-128 | A.2 · four heads | 4 | M1 | `repo/pipe/model/train_points_def.py` | `re:def __init__\(self, PI, h=16, drop=0\.2, heads=(\d+), nf=4, phase_vec` | match (code) |
| C-129 | A.2 · width 16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-130 | A.2 · feed-forward width 32 | 32 | PC | `repo/plan/numbers_C.json` | `model_sizes/set_feed_forward` | match (rerun) |
| C-131 | A.2 · pooling with one learned query | 1 | M1 | `repo/pipe/model/nets.py` | `re:self\.seed = nn\.Parameter\(torch\.randn\(1, (\d+), d\)` | match (code) |
| C-132 | A.2 · perceptron 16 (input) | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-133 | A.2 · perceptron → 16 | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-134 | A.2 · perceptron → 5 | 5 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.g = nn\.Sequential\(nn\.Dropout\(drop\), nn\.Linear\(h, h\), nn\.ReLU\(\), nn\.Linear\(h, (\d+)\)\)` | match (code) |
| C-135 | A.2 · player-points output maps the 16 numbers | 16 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--h", type=int, default=(\d+)` | match (code) |
| C-136 | A.2 · player-points output to 10 | 10 | M1 | `repo/pipe/model/train_points_def.py` | `re:self\.ax_w = nn\.Parameter\(torch\.zeros\((\d+), h\)\)` | match (code) |
| C-137 | A.2 · four coefficients per phase | 4 | M1 | `repo/pipe/model/train_points_def.py` | `re:F = np\.zeros\(\(len\(M\), 5, (\d+)\)\)` | match (code) |
| C-138 | A.3 · weight decay | 0.05 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--wd", type=float, default=([0-9.e-]+)` | match (code) |
| C-139 | A.3 · gradient clipping | 1.0 | M1 | `repo/pipe/model/train_points_def.py` | `re:clip_grad_norm_\(net\.parameters\(\), ([0-9.]+)\)` | match (code) |
| C-140 | A.3 · at most 60 epochs | 60 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--max-epochs", type=int, default=(\d+)` | match (code) |
| C-141 | A.3 · learning-rate grid 1 | 0.0001 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--lr-grid", default="([0-9.e-]+),` | match (code) |
| C-142 | A.3 · learning-rate grid 2 | 0.0003 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--lr-grid", default="[0-9.e-]+,([0-9.e-]+),` | match (code) |
| C-143 | A.3 · learning-rate grid 3 | 0.001 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--lr-grid", default="[0-9.e-]+,[0-9.e-]+,([0-9.e-]+)"` | match (code) |
| C-144 | A.3 · player-points weight grid 1 | 0.1 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--player-aux \$DIR/\$te --aux-lam ([0-9.]+),` | match (code) |
| C-145 | A.3 · player-points weight grid 2 | 0.3 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--player-aux \$DIR/\$te --aux-lam [0-9.]+,([0-9.]+),` | match (code) |
| C-146 | A.3 · player-points weight grid 3 | 1.0 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--player-aux \$DIR/\$te --aux-lam [0-9.]+,[0-9.]+,([0-9.]+) --out` | match (code) |
| C-147 | A.3 · at least one epoch for the set block | 1 | M1 | `repo/pipe/model/train_points_def.py` | `re:models trained for at least (\d+) epoch` | match (code) |
| C-148 | A.3 · validation: last 20% of training matches | 20 | PC | `repo/plan/numbers_C.json` | `splits/2025/val_share (x100)` | match (rerun) |
| C-149 | A.3 · early stopping after ten epochs | 10 | M1 | `repo/pipe/model/train_points_def.py` | `re:"--patience", type=int, default=(\d+)` | match (code) |
| C-150 | A.3 · predictions average five seeds | 5 | M1 | `repo/pipe/model/auxd_run.sh` | `re:--seeds (\d+) --player-aux` | match (code) |
| C-151 | A.3 · chosen learning rate 2025 | 0.001 | M1 | `data/pipe/model/points_v3_auxd/A_aux/result.json` | `lr` | match (rerun) |
| C-152 | A.3 · chosen player-points weight 2025 | 0.1 | M1 | `data/pipe/model/points_v3_auxd/A_aux/result.json` | `aux_lam` | match (rerun) |
| C-153 | A.3 · chosen epochs of stage 1, 2025 | 15 | M1 | `data/pipe/model/points_v3_auxd/A_aux/result.json` | `ep1` | match (rerun) |
| C-154 | A.3 · chosen learning rate 2026 | 0.0001 | M1 | `data/pipe/model/points_v3_auxd/B_aux/result.json` | `lr` | match (rerun) |
| C-155 | A.3 · chosen player-points weight 2026 | 0.3 | M1 | `data/pipe/model/points_v3_auxd/B_aux/result.json` | `aux_lam` | match (rerun) |
| C-156 | A.3 · chosen epochs of stage 1, 2026 | 44 | M1 | `data/pipe/model/points_v3_auxd/B_aux/result.json` | `ep1` | match (rerun) |
| C-157 | A.3 · epochs of stage 2, 2025 (nine) | 9 | M1 | `data/pipe/model/points_v3_auxd/A_aux/result.json` | `ep2` | match (rerun) |
| C-158 | A.3 · epochs of stage 2, 2026 (one) | 1 | M1 | `data/pipe/model/points_v3_auxd/B_aux/result.json` | `ep2` | match (rerun) |
| C-159 | A.3 · deviance scale, attacking, 2025 | 2.51 | M1 | `data/pipe/model/points_v3_auxd/A_aux/result.json` | `aux_norm/c` | match (rerun) |
| C-160 | A.3 · deviance scale, attacking, 2026 | 2.52 | M1 | `data/pipe/model/points_v3_auxd/B_aux/result.json` | `aux_norm/c` | match (rerun) |
| C-161 | A.3 · deviance scale, defending, 2025 | 13.44 | M1 | `data/pipe/model/points_v3_auxd/A_aux/result.json` | `aux_norm/c_def` | match (rerun) |
| C-162 | A.3 · deviance scale, defending, 2026 | 13.49 | M1 | `data/pipe/model/points_v3_auxd/B_aux/result.json` | `aux_norm/c_def` | match (rerun) |
| C-163 | A.3 · player inputs standardized on the first 80% | 80 | M1 | `repo/pipe/model/train_points_def.py` | `re:cut = int\(([0-9.]+) \* len\(train_m\)\) (x100)` | match (code) |
| C-164 | A.3 · player inputs clipped at ±5 | 5 | M1 | `repo/pipe/model/train_points_def.py` | `re:/ sd32, -5, (\d+)\)` | match (code) |
| C-165 | B.1 · grid of five lines | 5 | R2 | `repo/pipe/recommend/context.py` | `re:\.reshape\((\d+), \d+\) for k, v in cn\.items\(\) if v >= \d+\]` | match (code) |
| C-166 | B.1 · three lanes | 3 | R2 | `repo/pipe/recommend/context.py` | `re:\.reshape\(\d+, (\d+)\) for k, v in cn\.items\(\) if v >= \d+\]` | match (code) |
| C-167 | B.1 · shapes fielded in twenty or more lineups | 20 | R2 | `repo/pipe/recommend/context.py` | `re:for k, v in cn\.items\(\) if v >= (\d+)\]` | match (code) |
| C-168 | B.3 · three-part role profile | 3 | R2 | `repo/pipe/recommend/context.py` | `re:return c\[j, :(\d+)\] / c\[j, 3\]` | match (code) |
| C-169 | B.4 · habit weights halve every ten matches | 10 | R2 | `repo/pipe/recommend/context.py` | `re:^SHAPE_HL = ([0-9.]+)` | match (code) |
| C-170 | B.4 · 2026 squad players without confirmed nationality | 21 | P1 | `repo/plan/data_numbers.json` | `players_2026_without_nationality` | match (rerun) |
| C-171 | B.5 · a penalty of 1 | 1 |  |  |  | external: unit statement: the gain is in units of s_D |
| C-172 | B.6 · local search: at most 30 rounds | 30 | R1 | `data/pipe/recommend/grid/best_const.json` | `max_iter` | match (saved output) |
| C-173 | B.7 · λpos | 0.19 | R1 | `data/pipe/recommend/grid/best_const.json` | `beta` | match (saved output) |
| C-174 | B.7 · λfwd (same printed number) | 0.19 | R1 | `data/pipe/recommend/grid/best_const.json` | `beta_f` | match (saved output) |
| C-175 | B.7 · λdev | 0.019 | R1 | `data/pipe/recommend/grid/best_const.json` | `lam_dev` | match (saved output) |
| C-176 | B.7 · λprior | 0.19 | R1 | `data/pipe/recommend/grid/best_const.json` | `beta_s` | match (saved output) |
| C-177 | B.7 · λreg | 1.9 | R1 | `data/pipe/recommend/grid/best_const.json` | `kappa` | match (saved output) |
| C-178 | B.7 · θ | 0.3 | R1 | `data/pipe/recommend/grid/best_const.json` | `theta` | match (saved output) |
| C-179 | B.7 · θ0 | 0.1 | R1 | `data/pipe/recommend/grid/best_const.json` | `theta0` | match (saved output) |
| C-180 | B.7 · Λ | 1000 | R1 | `data/pipe/recommend/grid/best_const.json` | `Lam` | match (saved output) |
| C-181 | B.7 · N_G | 6 | R1 | `data/pipe/recommend/grid/best_const.json` | `topk` | match (saved output) |
| C-182 | B.7 · grid of 45 settings | 45 | R1 | `data/pipe/recommend/grid/select.json` | `n_settings` | match (saved output) |
| C-183 | B.7 · overall multiplier 1 | 0.25 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[([0-9.]+)` | match (code) |
| C-184 | B.7 · overall multiplier 2 | 0.5 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9.]+, ([0-9.]+)` | match (code) |
| C-185 | B.7 · overall multiplier 3 | 1 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-186 | B.7 · overall multiplier 4 | 2 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9.]+, [0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-187 | B.7 · overall multiplier 5 | 4 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9.]+, [0-9.]+, [0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-188 | B.7 · base λpos | 0.094 | R1 | `data/pipe/recommend/orig/orig_gain.json` | `const_conv/beta` | match (rerun) |
| C-189 | B.7 · base λfwd | 0.094 | R1 | `data/pipe/recommend/orig/orig_gain.json` | `const_conv/beta_f` | match (rerun) |
| C-190 | B.7 · base λdev | 0.0094 | R1 | `data/pipe/recommend/orig/orig_gain.json` | `const_conv/lam_dev` | match (rerun) |
| C-191 | B.7 · base λprior | 0.19 | R1 | `data/pipe/recommend/orig/orig_gain.json` | `const_conv/beta_s` | match (rerun) |
| C-192 | B.7 · λprior multiplier 1 | 0.5 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[([0-9.]+)` | match (code) |
| C-193 | B.7 · λprior multiplier 2 | 1 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9.]+, ([0-9.]+)` | match (code) |
| C-194 | B.7 · λprior multiplier 3 | 2 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-195 | B.7 · θ grid 1 | 0.1 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9., ]+\], \[([0-9.]+)` | match (code) |
| C-196 | B.7 · θ grid 2 | 0.3 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9., ]+\], \[[0-9.]+, ([0-9.]+)` | match (code) |
| C-197 | B.7 · θ grid 3 | 0.5 | R1 | `repo/pipe/recommend/grid_run.py` | `re:MULT, BS, TH = \[[0-9., ]+\], \[[0-9., ]+\], \[[0-9.]+, [0-9.]+, ([0-9.]+)` | match (code) |
| C-198 | E · line-up matches left out (eight) | 8 | PC | `repo/plan/numbers_C.json` | `excluded/lineup_total` | match (rerun) |
| C-199 | E · line-up matches left out 2024 | 1 | P1 | `repo/plan/data_numbers.json` | `excluded_lineup_by_season/2024` | match (rerun) |
| C-200 | E · line-up matches left out 2025 | 4 | P1 | `repo/plan/data_numbers.json` | `excluded_lineup_by_season/2025` | match (rerun) |
| C-201 | E · line-up matches left out 2026 | 3 | P1 | `repo/plan/data_numbers.json` | `excluded_lineup_by_season/2026` | match (rerun) |
| C-202 | E · defective-tracking matches left out (four) | 4 | PC | `repo/plan/numbers_C.json` | `excluded/tracking_total` | match (rerun) |
| C-203 | E · defective-tracking matches left out 2024 | 1 | P1 | `repo/plan/data_numbers.json` | `excluded_tracking_by_season/2024` | match (rerun) |
| C-204 | E · defective-tracking matches left out 2025 | 3 | P1 | `repo/plan/data_numbers.json` | `excluded_tracking_by_season/2025` | match (rerun) |
| C-205 | E · test matches 2025 | 459 | P1 | `repo/plan/data_numbers.json` | `test_matches/2025` | match (rerun) |
| C-206 | E · test matches 2026 | 457 | P1 | `repo/plan/data_numbers.json` | `test_matches/2026` | match (rerun) |
| C-207 | E · 2026 K League 1 matches left out | 1 | P1 | `repo/plan/data_numbers.json` | `left_out_2026_K-LEAGUE1` | match (rerun) |
| C-208 | E · 2026 K League 2 matches left out | 5 | P1 | `repo/plan/data_numbers.json` | `left_out_2026_K-LEAGUE2` | match (rerun) |
| C-209 | E · 2026 covers matches up to | 2026-11-08 | P1 | `repo/plan/data_numbers.json` | `last_2026_match_date` | match (rerun) |
| C-210 | Table E1 · 2024 · K League 1 · matches | 228 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE1/matches` | match (rerun) |
| C-211 | Table E1 · 2024 · K League 1 · tracked | 223 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE1/tracked` | match (rerun) |
| C-212 | Table E1 · 2024 · K League 1 · team_matches | 446 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE1/team_matches` | match (rerun) |
| C-213 | Table E1 · 2024 · K League 1 · possessions | 44,874 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE1/possessions` | match (rerun) |
| C-214 | Table E1 · 2024 · K League 1 · players | 425 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE1/players` | match (rerun) |
| C-215 | Table E1 · 2024 · K League 2 · matches | 234 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE2/matches` | match (rerun) |
| C-216 | Table E1 · 2024 · K League 2 · tracked | 217 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE2/tracked` | match (rerun) |
| C-217 | Table E1 · 2024 · K League 2 · team_matches | 434 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE2/team_matches` | match (rerun) |
| C-218 | Table E1 · 2024 · K League 2 · possessions | 46,204 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE2/possessions` | match (rerun) |
| C-219 | Table E1 · 2024 · K League 2 · players | 456 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024 K-LEAGUE2/players` | match (rerun) |
| C-220 | Table E1 · 2025 · K League 1 · matches | 228 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE1/matches` | match (rerun) |
| C-221 | Table E1 · 2025 · K League 1 · tracked | 227 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE1/tracked` | match (rerun) |
| C-222 | Table E1 · 2025 · K League 1 · team_matches | 454 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE1/team_matches` | match (rerun) |
| C-223 | Table E1 · 2025 · K League 1 · possessions | 46,383 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE1/possessions` | match (rerun) |
| C-224 | Table E1 · 2025 · K League 1 · players | 399 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE1/players` | match (rerun) |
| C-225 | Table E1 · 2025 · K League 2 · matches | 273 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE2/matches` | match (rerun) |
| C-226 | Table E1 · 2025 · K League 2 · tracked | 239 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE2/tracked` | match (rerun) |
| C-227 | Table E1 · 2025 · K League 2 · team_matches | 478 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE2/team_matches` | match (rerun) |
| C-228 | Table E1 · 2025 · K League 2 · possessions | 47,953 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE2/possessions` | match (rerun) |
| C-229 | Table E1 · 2025 · K League 2 · players | 480 | P1 | `repo/plan/data_numbers.json` | `table_e1/2025 K-LEAGUE2/players` | match (rerun) |
| C-230 | Table E1 · 2026 · K League 1 · matches | 210 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE1/matches` | match (rerun) |
| C-231 | Table E1 · 2026 · K League 1 · tracked | 209 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE1/tracked` | match (rerun) |
| C-232 | Table E1 · 2026 · K League 1 · team_matches | 418 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE1/team_matches` | match (rerun) |
| C-233 | Table E1 · 2026 · K League 1 · possessions | 40,587 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE1/possessions` | match (rerun) |
| C-234 | Table E1 · 2026 · K League 1 · players | 372 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE1/players` | match (rerun) |
| C-235 | Table E1 · 2026 · K League 2 · matches | 256 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE2/matches` | match (rerun) |
| C-236 | Table E1 · 2026 · K League 2 · tracked | 251 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE2/tracked` | match (rerun) |
| C-237 | Table E1 · 2026 · K League 2 · team_matches | 502 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE2/team_matches` | match (rerun) |
| C-238 | Table E1 · 2026 · K League 2 · possessions | 50,436 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE2/possessions` | match (rerun) |
| C-239 | Table E1 · 2026 · K League 2 · players | 524 | P1 | `repo/plan/data_numbers.json` | `table_e1/2026 K-LEAGUE2/players` | match (rerun) |
| C-240 | Table E1 · 2024–25 · Total · matches | 963 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024-25 total/matches` | match (rerun) |
| C-241 | Table E1 · 2024–25 · Total · tracked | 906 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024-25 total/tracked` | match (rerun) |
| C-242 | Table E1 · 2024–25 · Total · team_matches | 1,812 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024-25 total/team_matches` | match (rerun) |
| C-243 | Table E1 · 2024–25 · Total · possessions | 185,414 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024-25 total/possessions` | match (rerun) |
| C-244 | Table E1 · 2024–25 · Total · players | 1,080 | P1 | `repo/plan/data_numbers.json` | `table_e1/2024-25 total/players` | match (rerun) |
| C-245 | E · record: 72 rows | 72 | PC | `repo/plan/numbers_C.json` | `tensor/rows` | match (rerun) |
| C-246 | E · record: 12 zones | 12 | D2 | `repo/pipe/tensor/config.py` | `re:^NZ = (\d+)` | match (code) |
| C-247 | E · record: 10 phases | 10 | PC | `repo/plan/numbers_C.json` | `tensor/phases` | match (rerun) |
| C-248 | E · record: 2 faces | 2 | D2 | `repo/pipe/tensor/assemble.py` | `re:np\.zeros\(\(C, CFG\.NZ, CFG\.NP, (\d+)\), np\.float32\)` | match (code) |
| C-249 | E · record: three scalars | 3 | M1 | `repo/pipe/model/inputs.py` | `re:sidx = nc \+ np\.arange\((\d+)\)` | match (code) |
| C-250 | E · zones: four bands | 4 | PC | `repo/plan/numbers_C.json` | `tensor/bands` | match (rerun) |
| C-251 | E · zones · lanes of band 1 | 3 | PC | `repo/plan/numbers_C.json` | `tensor/lanes_by_band/0` | match (rerun) |
| C-252 | E · zones · lanes of band 2 | 1 | PC | `repo/plan/numbers_C.json` | `tensor/lanes_by_band/1` | match (rerun) |
| C-253 | E · zones · lanes of band 3 | 3 | PC | `repo/plan/numbers_C.json` | `tensor/lanes_by_band/2` | match (rerun) |
| C-254 | E · zones · lanes of band 4 | 5 | PC | `repo/plan/numbers_C.json` | `tensor/lanes_by_band/3` | match (rerun) |
| C-255 | E · zones: the five lanes of the final band | 5 | PC | `repo/plan/numbers_C.json` | `tensor/lanes_by_band/3` | match (rerun) |
| C-256 | E · three exceptions (recoveries, duels, blocks) | 3 | PC | `repo/plan/numbers_C.json` | `tensor/kinds_counted_twice` | match (rerun) |
| Z-001 | 1 text: "a recommendation in under a second" (95th percentile of the time per request) | <1 | M8 | `data/pipe/model/runtime_final/summary.json` | `total/p95` | match (rerun) |
| Z-002 | 7 text: "returns, in under a second, the eleven, its formation and a phase card for every change" (95th percentile) | <1 | M8 | `data/pipe/model/runtime_final/summary.json` | `total/p95` | match (rerun) |

