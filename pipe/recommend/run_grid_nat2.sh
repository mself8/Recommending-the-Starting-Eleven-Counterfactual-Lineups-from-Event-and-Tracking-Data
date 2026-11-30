#!/usr/bin/env bash
# Reruns the constant grid and Table 3 of the chosen setting with nationality table v2 (two more players filled in as foreign). Existing files are not overwritten.
# The two players are in the squads of test cases only in 2026 (31 Jeju and 20 Gyeongnam team-matches) and in no 2025 test case, so the 2025 results of v1 stay as they are → only 2026 is rerun, and the 2025 dumps and nulls are linked.
# 1) grid 2026 (7 rows × 45 settings) → grid_nat2/rec  2) evalc per setting → grid_nat2/eval  3) selection  4) 2026 shuffle nulls of the proposed model for the chosen setting m2_b0.5_t0.3 → rec_grid_best_nat2  5) Table 3 (2000 bootstrap resamples)
set -u
cd ${REPO_ROOT:?}/pipe/recommend
O=${DATA_ROOT:?}/pipe/recommend; L=${REPO_ROOT:?}/.heavy.lock; BIO=$O/nationality/player_bio_aug_20261119_v2.parquet; K=m2_b0.5_t0.3
export PY=${PYTHON:-python} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 NW=15
[ -s "$BIO" ] || { echo "국적 2판 없음: $BIO"; exit 1; }
echo "격자 2026 시작 $(date +%T)"
flock $L nice -n 19 $PY grid_run.py --bio $BIO --root grid_nat2 --tests B || exit 1
for d in $O/grid/rec/*/; do k=$(basename $d)
  for f in prop prop_notrk vaepsum mins rapm linear linear_notrk; do ln -sfn $O/grid/rec/$k/${f}_2025.pkl $O/grid_nat2/rec/$k/${f}_2025.pkl; done
done
echo "격자 평가 시작 $(date +%T)"
mkdir -p $O/grid_nat2/eval
for d in $O/grid_nat2/rec/*/; do k=$(basename $d)
  [ -s $O/grid_nat2/eval/$k.csv ] && continue
  flock $L nice -n 19 $PY evalc/evalc.py --rec-dir $d --out $O/grid_nat2/eval --tag $k > /dev/null || exit 1
done
nice -n 19 $PY grid_select.py grid_nat2 || exit 1
echo "고른 설정 귀무 시작 $(date +%T)"
mkdir -p $O/rec_grid_best_nat2
flock $L nice -n 19 $PY rec_run.py --part test --tests B --const-json $O/grid/best_const.json --bio $BIO --sd train --outdir rec_grid_best_nat2 --nulls 24 --nulls-only --families prop || exit 1
ln -sfn $O/rec_grid_best/prop_2025_nulls.npy $O/rec_grid_best_nat2/prop_2025_nulls.npy
for f in prop prop_notrk vaepsum mins rapm linear linear_notrk teambuilder higformer; do for s in 2025 2026; do
  ln -sfn $O/grid_nat2/rec/$K/${f}_${s}.pkl $O/rec_grid_best_nat2/${f}_${s}.pkl; done; done
echo "표 3 평가 시작 $(date +%T)"
flock $L nice -n 19 $PY evalc/evalc.py --rec-dir $O/rec_grid_best_nat2 --out $O/evalc --tag table3_grid_${K}_nat2 --nboot 2000 || exit 1
echo "모두 끝 $(date +%T)"
