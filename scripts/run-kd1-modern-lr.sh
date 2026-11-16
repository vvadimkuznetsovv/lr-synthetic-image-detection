#!/bin/bash
# usage: run-kd1-modern-lr.sh <det> [variants: main nr]; ждёт файлы оценок, затем LR-система (процессор)
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"; F=$D/features; FN=$F/no_resize; R=$D/runs
det=$1; shift
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
VAL=$D/raw/ntire2026/val
mkdir -p $R/kd1_v3/pooled_raw
for v in "$@"; do
  if [ $v = main ]; then
    until [ -f $F/${det}_scores.npz ]; do sleep 30; done
    sleep 5
    mkdir -p $R/kd1_$det
    for cal in iso platt; do
      python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
        --scores-npz $F/${det}_scores.npz --calibrator $cal --dump-lr --ntire-val-labels $VAL --out $R/kd1_$det > $R/kd1_$det/log_$cal.txt 2>&1 &
      python scripts/e_kd1_pooled_calibration.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
        --scores-npz $F/${det}_scores.npz --calibrator $cal --dump-lr --out $R/kd1_v3/pooled_raw > $R/kd1_v3/pooled_raw/log_${det}_${cal}.txt 2>&1 &
    done
    wait
  else
    until [ -f $FN/${det}_scores.npz ]; do sleep 30; done
    sleep 5
    mkdir -p $R/kd1_v3/no_resize/$det
    for cal in iso platt; do
      python scripts/e_kd1_generator_shift.py --train-npz $FN/prepared_768_qg.npz --openfake-npz $FN/openfake_768_qg.npz \
        --scores-npz $FN/${det}_scores.npz --calibrator $cal --dump-lr --out $R/kd1_v3/no_resize/$det > $R/kd1_v3/no_resize/$det/log_$cal.txt 2>&1 &
      python scripts/e_kd1_pooled_calibration.py --train-npz $FN/prepared_768_qg.npz --openfake-npz $FN/openfake_768_qg.npz \
        --scores-npz $FN/${det}_scores.npz --calibrator $cal --out $R/kd1_v3/no_resize/$det > $R/kd1_v3/no_resize/$det/log_pool_$cal.txt 2>&1 &
    done
    wait
  fi
done
echo done > $R/lr_${det}_done.txt
