# Recommending the Starting Eleven: Counterfactual Lineups from Event and Tracking Data

Code for the paper. This repository is anonymized for double-blind review.

The pipeline labels the phases of play in every tracked match, counts each team's **phase points** (how far it gets through
build-up, create and finish to a shot, per attacking phase, and what it concedes in the paired defending phases), turns every
player's past matches into a 72-row input tensor (events, goalkeeping and tracking rows over 12 zones and 10 phases), trains a
model that predicts the phase points of both teams from the two elevens and the teams' records, and recommends the eleven and
formation with the highest predicted points difference under penalties for positional fit, role balance, formation habit and the
league's foreign-player rule. The recommendations are then evaluated against what the coaches fielded.

The paper's results in one place: `notebooks/paper_results.ipynb`, saved with its outputs (the check of every number, Tables 1-5, A1 and E1, Figures 1-9 and B1 and the numbers of Sections 4-6), so it can be read without the data.

## Data

The event and tracking data of K League 1 and K League 2 (2024-2026) are licensed from the league's data provider and are
**not** included; neither are the commercial phase-of-play labels used to train the phase classifier, the player nationality
table, any intermediate table, trained weights or outputs. The code reads and writes every file under the roots configured in
`repo_paths.py`:

| Variable | Content |
|---|---|
| `REPO_ROOT` | this repository (default: the folder of `repo_paths.py`) |
| `DATA_ROOT` | all intermediate and final outputs (default `<repo>/model_data`); the scripts create the sub-folders they write |
| `RAW_ROOT` | raw provider files, one folder per league, season and match (event, tracking, line-up and match files) |
| `UPSTREAM_ROOT`, `UPSTREAM_VAEP` | per-season SPADL actions, VAEP, xT and match, player and team tables of the earlier event pipeline (rebuilt for the new 2026 matches by `pipe/ingest26/`) |
| `LEGACY_ROOT` | the 2021-2025 match tables and raw files in the older folder layout |
| `TRK_OUT` | outputs of the tracking modules in `tracking/` |
| `PRESS_ROOT` | per-match lists of strong-pressure situations from the pressure detector |
| `OBSO_ROOT` | `data/static/Transition_gauss.csv` of the public OBSO implementation |
| `TMPDIR`, `SCRATCH_DIR` | temporary and scratch files |

Set `PYTHONPATH=$REPO_ROOT` so that every script finds `repo_paths.py` and `trk_paths.py`. The shell drivers read
`REPO_ROOT`, `DATA_ROOT` and `PYTHON` (the interpreter, default `python`) and stop if a root they need is unset.

## Environment

Python 3.10.13 with the packages in `requirements.txt`. Model training used one NVIDIA RTX A6000 per run; the tracking
steps and the recommendation run on CPU (one recommendation, i.e. the eleven, the formation and the phase cards for one
team-match, takes about 0.3-0.5 s on one CPU core).

Many scripts print log messages and write check tables with Korean labels; they do not affect any result.

## Pipeline and run order

Each step is listed with its entry script(s); the drivers (`*.sh`) give the exact arguments used for the paper.

**1. Raw data and event features** (`pipe/ingest26/`, `pipe/tensor/vendor/`, `src/phase_v2/`)
- New 2026 matches: `build_v1_new.py` (match tree and player identities) → `vaep_xg_new.py spadl | vaep | vaep_saved | xg`
  (SPADL actions, VAEP and xG with the vendored earlier event pipeline in `pipe/ingest26/orig/`) → `run_downstream.sh`
  (`src/phase_v2/tag_events.py`, `merge_view.py` = the merged 2021-2026 view, `downstream26.py labels | det | po | runs | gk`)
  → `run_bundle.sh` (`bundle26_setup.py`; `labels_main/`, `labels_ctrl/`, `tensor_copy/` are copies of `pipe/labels/` and
  `pipe/tensor/` that differ only in their paths). Checks: `audit_tracking.py`, `check_lineups.py`, `check_k1_stable.py`,
  `analyze_shift.py`, `compare26.py`, `compare_bundle26.py`.
- The SPADL converter for the provider's events is `pipe/tensor/vendor/datatools/representation/spadl/bepro.py`.

**2. Phase classifier** (`model/`, `tracking/`)
- Five attacking phases from frame-level features: `model/phase5/` (`p5lib.py`, `train5.py`, `eval5.py`, driver `run5.sh`).
- Retraining of the event detectors and the phase model on the 2024-25 labelled matches and their application to all matches:
  `model/cls2425/` (`ssac_env.py` sets the paths of the tracking modules; `chain_det.sh`, `chain_phase.sh`, `chain_after.sh`,
  `prod26.py` for 2026), the five-fold chain for the labelled 2024 matches `model/cls5f/` (`chain5.sh`, `chain5_s12.sh`),
  set plays `model/phase_sp/sp_lib.py`, and `model/run26_phase.py`, `model/run26_det.py`.
- Tracking modules (alignment, event detectors, phase rules and features): `tracking/phase_v2`, `tracking/phase_v3`,
  `tracking/phase_v4`, with their paths in `trk_paths.py`.

**3. Phase labels and phase points** (`pipe/labels/`, `pipe/fix1119/`)
- `run_after_phase.sh` → `run_merge.sh` → `run_fix.sh`: `mark_excluded.py`, `lineups.py`, `phase_smooth.py` (raw → smooth →
  merge → clear), `attempts.py`, `points.py` (phase points), `points_eval.py`, `exp_share.py`, `select_merge.py`,
  `select_lambda.py` (shared code `lablib.py`); checks `check_repro.py`, `check_sc_counts.py`, `check_sc_outcomes.py`, `report_g1.py`.
- Data fixes (ball coordinates of two matches, two matches removed) and the rerun of the label steps: `pipe/fix1119/`
  (`ball_flip.py`, `fix_games.py`, `setup_views.py`, `copy_labels.py`, `splice.py`, `redirect.py`, `run_script.py`,
  `run_bundle.sh`; `labels_fix/` is a path-only copy of `pipe/labels/`).

**4. Input rows** (`pipe/tensor/`, `pipe/values/`, `pipe/press/`, `pipe/defcon/`)
- Row table `config.py` (E01-E46 events, G01-G05 goalkeeping, T01-T21 tracking), `events.py`, `tracking.py`, `phase.py`,
  `zones.py`, `assemble.py`, `build.py units | tensor`, detector re-run `detect5.py`; the final tensor with the pressing and
  off-ball defence rows: `build_v3.py`.
- Values (`pipe/values/`): xT `xt_fit.py`, `xtlib.py`; passing options `po_values.py`; runs (OBSO) `run_obso.py`;
  goalkeeping `gk_values.py`; `env.py` puts `pipe/values/orig/` (copies of three tracking modules with their paths adapted)
  first on the import path.
- Pressing rows (`pipe/press/`): strong-pressure situations, counter-press / press / pressure, regains and backward passes,
  value shares: `build.py`, `prs_lib.py`, `sitx.py`, `values.py`, `model.py`, `train.py`, `splits.py`, `rows_da.py`,
  `fix1119.py`; drivers `run_full.sh`, `run_rows.sh`, `run_new2026.sh`.
- Off-ball defence (DEFCON, `pipe/defcon/`): `bepro_defcon.py` (data adapter), `make_features.py`, `make_units.py`,
  `compact_graphs.py`, `compact_load.py`, `ssac_score.py`, `deliver.py`, `fix1119_rerun.py`, `fix1119_deliver.py`;
  drivers `full_pipeline.sh`, `train_components.sh`, `score_fit.sh`, `score_parallel.sh`, `finish.sh`, `run_new2026.sh`.
  These steps need the original DEFCON implementation and its adapted training script (see "Not included").

**5. Team records and Elo**: `pipe/labels/team_terms.py` (past phase points of the team and conceded by the opponent, Elo
difference, home), run by the drivers of step 3.

**6. Model** (`pipe/player_points/`, `pipe/model/`)
- Player auxiliary targets: `pipe/player_points/final_build.py` (definitions `final_defs.py`), split into attack and defence
  by `pipe/model/def_targets.py`.
- Training of the final model (two seasons, five seeds): `pipe/model/train_points_def.py` via `auxd_run.sh` (leakage check
  `leak_check_def.py`; `capped.py` / `py_capped.sh` cap the GPU memory); results `auxd_report.py`.
- Table 4 (R² of D of our model and four versions, each retrained): w/o match conditions and w/o team records
  `train_points_def_abl.py` via `auxd_abl.sh` and `auxd_abl2.sh`; w/o tracking data, the model without tracking data (no
  tracking rows, no phase split of the 51 event and goalkeeper rows, which comes from the tracking-based phase labels, and no
  team records, which are counted by phase) `train_points_def_notrkall.py` via `auxd_abl3.sh`; w/o event data (the 51 event
  and goalkeeper rows left empty) `train_points_def_abl5.py --abl5 events` via `auxd_abl5d.sh`. R² of D of all five:
  `abl5_report.py`. Table E1 (our model by phase, per team-match and per team-season, attacking and defending side):
  `notrkall_report.py`, which also gives the three earlier versions by phase (per team-match only: `auxd_abl_report.py`).
- Optional ablations of the inputs, not in the paper's tables (recency weights, zones, phase split, value face):
  `train_points_def_abl5.py --abl5 decay | zones | phases | values` via `auxd_abl5.sh` and `auxd_abl5c.sh` (`auxd_abl5b.sh`
  starts the first three one per GPU when several do not fit on one card); results also in `abl5_report.py`.

**7. Recommender** (`pipe/recommend/`, `pipe/recommend_auxv/`)
- Cases (squad, opponent eleven, positions, habits): `pipe/recommend/context.py`. Constants: `orig_gain.py` (the scale of the
  constants carried over from the earlier pipeline) and the constant grid `grid_run.py`, `grid_select.py` (`run_grid.sh`,
  `run_grid_best.sh`, `run_grid_nat2.sh`).
- Player tokens and the score scale of the final model: `pipe/recommend_auxv/make_links.py`, `encode_aux.py`, `check_model.py`,
  `units_aux.py`; settings `AUXTAG=auxdfrn AUXSRC=points_v3_auxd AUXABL=points_v3_auxd_abl` (`aux_tag.py`, `aux_env.py`).
- Recommendation with the league's foreign-player limit: `pipe/recommend_auxv/frn/rec_run_frn.py` with `recsys_frn.py` and
  `frn_rules.py`, built on `rec_run_aux.py` and `pipe/recommend/{recsys,scorer,rcommon,rec_run}.py`.

**8. Baselines of Table 3**: `pipe/recommend/baselines/table2_morning.py` (home, past VAEP sum, past minutes, RAPM, linear
models; default `--hist morning`, the fit behind Table 3, which also writes the fitted constants that the recommender reads through
`pipe/recommend/baselines/bscore.py`). `pipe/model/table2_points.py` is a later version of the same fit whose VAEP-sum and minutes
histories count only matches with on-ball actions; it does not give the numbers of Table 3. HIGFormer: `pipe/model/higformer_points.py`
(settings chosen by its validation grid, `hig_morning.sh`) and the final HIGFormer models `pipe/recommend/higformer/higformer_points.py`
(`run_train.sh`), its recommendations for Table 5 `t2_swap.py` (`run_t2.sh`); Team-Builder for Table 5: `pipe/recommend/rec_run.py
--families teambuilder --part test --const conv`. Team-season column of Table 3: `pipe/model/table3_teamseason.py`; Table E1
(both units): `pipe/model/notrkall_report.py` (`tableD1_teamseason.py` gives its per-team-season attacking side alone).

**9. Evaluation (Table 5, absent starters)**: `pipe/recommend/evalc/evalc.py` via `pipe/recommend_auxv/run_eval.sh` and
`frn/post_frn.sh` writes the table values (`table3_<tag>.{csv,json}` and bootstrap intervals); its column `ppo` is points
per overlapping starter with team-season fixed effects, and the first column of Table 5 (without them, Section 4.2) is
`pipe/recommend/evalc/ppo_nofe.py` (`ppo_nofe.json`, same dumps and bootstrap); replacing an absent starter
(Figure 6): `run_absence.py`, `absence_summary_aux.py` with `pipe/recommend/figcand/absence_recent.py`. Run times (not
printed in the paper): `pipe/model/runtime_final.py` (training, prediction and recommendation) and `runtime_absence.py`
(ranking replacements).
The follow-up scripts only set these values next to earlier versions: `post_eval.py` compares them with an earlier draft
of the paper's tables (read from `paper/build_draft_v4_19.py`, not included) and with earlier evaluation runs;
`frn/rerun_frn_report.py` (before and after the foreign-player rule) and `rerun_auxd_report.py` (model with VAEP targets
versus the final model; it also reads the scorer table `plan/sub_losing_scorers.csv` of an earlier analysis, not included)
write comparison notes under `plan/`.

**10. Figures** (`figures/`, run from that folder; other scripts there are helpers or earlier versions)

| Figure | Script | Data written by |
|---|---|---|
| 1 | `overview/build_v19.sh` (TikZ) | - |
| 2 | `fig2.py` | `pipe/labels/fig2_possessions.py --pick 165428:4640:195,165320:2354:292,165350:316:218` |
| 3 | `fig3a_v20.py` | `pipe/recommend_auxv/fig_data_aux.py`; numbers of Section 5.1 `story_fig3.py` |
| 4 | `fig4_ulsan_v11.py` | `pipe/recommend_auxv/frn/opp_examples_triple_detail.py 2025:2354:165326:165386:206638` (search: `opp_examples_triple.py`, `opp_examples_ulsan_third.py`) |
| 5 | `fig4_v13.py` | `story_v63.py`; it also reads the 2026 line-ups (step 3), the test cases (step 7) and the provider's formation file of the match |
| 6 | `fig5_v13.py` | `run_absence.py`, `absence_summary_aux.py`, `fig5_data_aux.py` |
| 7 | `fig7_v12.py` | `fig_data_aux.py`; numbers of Section 5.4 `story_anyang35.py` |
| 8 | `fig6_v25.py` | `pipe/player_points/pred_auxd/make_pred.py` -> `pipe/player_points/final_count.py` -> `AUXTAG=auxd pipe/recommend_auxv/fig6_data_tag.py` |
| 9 | `fig8_v18.py` | `story_fig8.py` |
| B1 | `figE1_zones_v2.py` | - |

Figures 3-6, 8 and 9 also draw player photos or club emblems, which are not included (see "Not included").

The scripts of `pipe/recommend_auxv/` run through `frn/run_story_frn.py`, which puts the foreign-player version of the recommender
in place (`frn/post_frn.sh` runs them in order); the figure data land in `figures/data_auxdfrn/` (Figure 8: `figures/data_auxd/`).

**11. Paper numbers** (`paper/`): `data_numbers.py` (Table A1, Table 1 means and the data counts of Section 3 and the
appendices, after the matches the model leaves out), `fig6_strong_weak_halves.py` and `fig6_strong_weak_thirds.py` (check of the sentence on strong and weak teams in Section 5.5), `numbers_*.py` (the few
text numbers no other script prints), `numbers.csv` (every number of the paper with the step, output file and key that produce
it) and `check_numbers.py`, which compares them. Report tables and notes are written under `plan/`. See `REPRODUCE.md`.

## Paper item → code

| Item | Code |
|---|---|
| Phase labels and phase points, Table 1 (levels and mean points) | steps 2-3 (`points.py`, `points_eval.py`), `paper/data_numbers.py` |
| Table 2 (the 72 input rows) | step 4 (`pipe/tensor/config.py`, `build_v3.py`) |
| Table 3 (out-of-sample R² per team-match and over team-season averages) | `auxd_run.sh` (our model), `table2_morning.py`, `higformer_points.py` (baselines), `table3_teamseason.py` |
| Table 4 (R² of D without one part) | `auxd_run.sh`, `auxd_abl.sh`, `auxd_abl2.sh`, `auxd_abl3.sh`, `auxd_abl5d.sh`, `abl5_report.py` |
| Table 5 (recommendation checks) | steps 7-9 (`rec_run_frn.py`, `t2_swap.py`, `rec_run.py`, `evalc.py`, `ppo_nofe.py`) |
| Table A1 (matches by season) | `paper/data_numbers.py` on the tables of steps 1 and 3 |
| Table E1 (prediction accuracy of our model by phase and side) | `auxd_run.sh`, `notrkall_report.py` |
| Figures 1-9 and B1 | step 10 |
| Every other number | `paper/numbers.csv`, `REPRODUCE.md` |

## Not included

- The original DEFCON implementation that `pipe/defcon/` calls (its package `datatools`, `models`, `dataset.py`,
  `inference.py`): it carries no licence; obtain it from its authors and put it in `pipe/defcon/defcon_src/`.
  It additionally needs `shapely`, `rdp` and `statsmodels`. For the same reason two scripts of this step are not included,
  because they are modified copies of that code: `pipe/defcon/ssac_train.py` (called by `train_components.sh`) is the
  original `train.py` with four changes: a `--feat_root` option for the feature folder, a `--split_file` option with the
  train and validation match lists, a `--num_workers` option for the DataLoader, and the split's match list saved as a
  manifest in the trial folder; training, loss and model are unchanged. `pipe/defcon/fast_epoch.py` (used with
  `--fast_loss`) computes the same loss as the original `run_epoch` with vectorized operations instead of a loop over graphs.
- The provider's raw-data loader (`datatools.loaders.bepro`), which belongs to the licensed data delivery, and the script that
  downloaded the 2026 delivery.
- The player nationality table and the player display-name cache used by the figures (both data).
- The player photos and club emblems drawn in Figures 3-6, 8 and 9 (images of the league's web portal): the figure scripts read
  them from `figures/photos/` and `figures/logos/` and give the address each image was downloaded from.
- All data, intermediate tables, trained weights and outputs.
