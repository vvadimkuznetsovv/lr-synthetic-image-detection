#!/bin/bash
# Статья 1 КД, версия 3 (М4): основной вариант калибровки на объединённой выборке (OpenFake и собственные генерации,
# без той же модели) с выгрузкой LR без границ ELUB – какая часть выигрыша объясняется сужением границ.
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
R=$D/runs/kd1_v3/pooled_raw
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $R
P="python scripts/e_kd1_pooled_calibration.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz"
for det in crop strong commfor clipdet corvi; do
    case $det in
        crop) A="--mode crop" ;;
        strong) A="--scores-npz $F/strong_scores_v2all.npz" ;;
        *) A="--scores-npz $F/${det}_scores.npz" ;;
    esac
    OWN=""
    [ $det = crop ] && for p in full e0 e0new late lumina2 omnigen flux2dev2k; do OWN="$OWN --own-npz $F/own_kd3_${p}_768_qg.npz"; done
    for cal in iso platt; do
        $P $A --calibrator $cal --dump-lr --out $R > $R/log_${det}_${cal}.txt 2>&1 &
        $P $A $OWN --calibrator $cal --pool own --dump-lr --out $R > $R/log_ownpool_${det}_${cal}.txt 2>&1 &
    done
done
wait
grep -l "Traceback\|Error" $R/log_*.txt && echo "=== есть ошибки"
echo "=== готово $(date)"
