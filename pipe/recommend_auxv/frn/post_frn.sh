#!/usr/bin/env bash
# After the corrected recommendation dumps: evaluation (Tables 4, D3/D6, D8) -> examples, figure data and absences (with the corrected recommender) -> report
set -u
export AUXTAG=auxdfrn AUXSRC=points_v3_auxd AUXABL=points_v3_auxd_abl PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
unset FRN_OFF AUXT3
PY=${PYTHON:-python}; H=${REPO_ROOT:?}/pipe/recommend_auxv; F=$H/frn; O=${DATA_ROOT:?}/pipe/recommend_auxdfrn; L=$O/logs; FD=${REPO_ROOT:?}/figures/data_auxdfrn
cd $H
nice -n 19 $PY link_recdir_aux.py > $L/link.log 2>&1
nice -n 19 $PY ${REPO_ROOT:?}/pipe/recommend/evalc/evalc.py --rec-dir $O/rec_grid_auxdfrn --out $O/evalc --tag table3_auxdfrn --nboot 2000 --nperm 200 > $L/evalc.log 2>&1 || exit 1
nice -n 19 $PY post_eval.py > $L/post_eval.log 2>&1 || exit 1
mkdir -p $FD; cp ${REPO_ROOT:?}/figures/data_auxd/story_alt4.csv ${REPO_ROOT:?}/figures/data_auxd/story_alt4_top.json $FD/    # one-player swap card values (independent of the recommender)
for s in story_anyang35 story_fig3 story_fig8 story_cards story_v63 fig_data_aux run_absence absence_summary_aux fig5_data_aux; do
  nice -n 19 $PY $F/run_story_frn.py $H/$s.py > $L/$s.log 2>&1 || echo "$s 실패" >> $L/post_fail.log
done
python3 $F/rerun_frn_report.py > $L/report.log 2>&1
echo 끝 >> $L/report.log
