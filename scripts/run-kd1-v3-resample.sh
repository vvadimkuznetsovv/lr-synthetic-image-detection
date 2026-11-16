#!/bin/bash
# Статья 1 КД, версия 3 (М6.1): 50 перевыборок калибровочной выборки и выборки ELUB для пяти систем и двух
# калибраторов. Только процессор. Запуск:
#   bash scripts/run-kd1-v3-resample.sh
set -u
cd "$(dirname "$0")/.."
F=${LRSID_DATA:-data}/features
R=${LRSID_DATA:-data}/runs/kd1_v3/resample_cal
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $R
P="python scripts/kd1_v3_resample_cal.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz --reps 50 --out $R"
for det in crop strong commfor clipdet corvi; do
    case $det in
        crop) A="--mode crop" ;;
        strong) A="--scores-npz $F/strong_scores_v2all.npz" ;;
        *) A="--scores-npz $F/${det}_scores.npz" ;;
    esac
    for cal in iso platt; do
        $P $A --calibrator $cal > $R/log_${det}_${cal}.txt 2>&1 &
    done
done
wait
grep -h "итог" $R/log_*.txt
echo "=== готово $(date)"
