#!/bin/bash
# Статья 1 КД, версия 3: не выучивает ли калибровка на объединённой выборке
# источник OpenFake вместо генераторов. Для пяти систем и двух калибраторов:
#   reals  – в калибровку и границы добавлены подлинные OpenFake (источник не кодирует класс);
#   curve  – кривая по числу генераторов 1, 3, 10, 25, 35 при фиксированных 140 подделках пула, 20 повторов;
#   single – контроль: один другой генератор с теми же 140 подделками, 20 повторов.
# Только процессор. Запуск:
#   bash scripts/run-kd1-v3-pooled.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
R=$D/runs/kd1_v3/pooled
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $R
P="python scripts/e_kd1_pooled_calibration.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz"
for det in crop strong commfor clipdet corvi; do
    case $det in
        crop) A="--mode crop" ;;
        strong) A="--scores-npz $F/strong_scores_v2all.npz" ;;
        *) A="--scores-npz $F/${det}_scores.npz" ;;
    esac
    for cal in iso platt; do
        $P $A --calibrator $cal --add-reals --dump-lr --out $R > $R/log_reals_${det}_${cal}.txt 2>&1 &
        $P $A --calibrator $cal --total-fakes 140 --n-pool 1 3 10 25 35 --n-rep 20 --out $R > $R/log_curve_${det}_${cal}.txt 2>&1 &
        $P $A --calibrator $cal --total-fakes 140 --single --n-rep 20 --out $R > $R/log_single_${det}_${cal}.txt 2>&1 &
    done
done
wait
grep -l "Traceback\|Error" $R/log_*.txt && echo "=== есть ошибки – см. логи выше"
echo "=== готово $(date)"
