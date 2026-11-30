#!/usr/bin/env bash
# Preparation that does not look at results (for the three s_D options below). Table 3 evaluation is not run. Each step takes the heavy-computation lock separately.
#   (a) rec/        : training-period s_D for all rows (dumps done, 2025 nulls done) → 2026 nulls
#   (b) rec_sdval/  : for the five baselines only, fit on the first 80% → SD of the predictions on the last 20% (bscore sD_val); the proposed model, TeamBuilder and HIGFormer as in (a) → dumps + copy of the (a) nulls
#   (c) rec_sdtest/ : SD of D̂ of the coach's eleven in the test season, for all rows (dumps done) → nulls 2025 and 2026
set -u
cd ${REPO_ROOT:?}/pipe/recommend
O=${DATA_ROOT:?}/pipe/recommend; L=${REPO_ROOT:?}/.heavy.lock
export PY=${PYTHON:-python} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 NW=12
R="nice -n 19 $PY rec_run.py --part test --const conv"
echo "(나) 기준선 덤프 $(date +%T)"; flock $L $R --families vaepsum,mins,rapm,linear,linear_notrk --sd val || exit 1
for f in prop_2025 prop_2026 prop_notrk_2025 prop_notrk_2026 teambuilder_2025 teambuilder_2026 higformer_2025 higformer_2026; do cp -n $O/rec/$f.pkl $O/rec_sdval/ || exit 1; done
echo "(가) 2026 귀무 $(date +%T)"; flock $L $R --families prop --sd train --nulls 24 --nulls-only --tests B || exit 1
cp -n $O/rec/prop_2025_nulls.npy $O/rec/prop_2026_nulls.npy $O/rec_sdval/ || exit 1
echo "(다) 귀무 $(date +%T)"; flock $L $R --families prop --sd test --nulls 24 --nulls-only || exit 1
echo "준비 끝 $(date +%T)"
