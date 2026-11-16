#!/bin/bash
# Статья 1 КД: калибровка на пуле генераторов с выгрузкой LR (худшие случаи) – пул из
# OpenFake или из собственных генераций, без той же модели или без всего семейства (разработчик и общий декодер);
# кривая по числу генераторов в пуле; затем сводка kd1_robustness.py. Только процессор. Запуск:
#   bash scripts/run-kd1-robustness.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
R=$D/runs/kd1_pooled
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $R
P="python scripts/e_kd1_pooled_calibration.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz"
echo "=== пул и кривая $(date)"
for det in crop strong commfor clipdet corvi; do
    case $det in
        crop) A="--mode crop" ;;
        strong) A="--scores-npz $F/strong_scores_v2all.npz" ;;   # вторая сеть – та же, что в Э-КД1 и Э-КД3
        *) A="--scores-npz $F/${det}_scores.npz" ;;
    esac
    # собственные генерации для зонда – признаки CLIP по частям корпуса
    OWN=""
    [ $det = crop ] && for p in full e0 e0new late lumina2 omnigen flux2dev2k; do OWN="$OWN --own-npz $F/own_kd3_${p}_768_qg.npz"; done
    for cal in iso platt; do
        for ex in model family; do
            S=$([ $ex = family ] && echo _family)
            $P $A --calibrator $cal --exclude $ex --dump-lr --out $R > $R/log_${det}${S}_${cal}.txt 2>&1 &
            $P $A $OWN --calibrator $cal --exclude $ex --pool own --dump-lr --out $R > $R/log_ownpool_${det}${S}_${cal}.txt 2>&1 &
            $P $A --calibrator $cal --exclude $ex --n-pool 1 3 10 25 --n-rep 5 --out $R > $R/log_curve_${det}${S}_${cal}.txt 2>&1 &
        done
    done
done
wait
grep -l "Traceback\|Error" $R/log_*.txt && echo "=== есть ошибки – см. логи выше"
echo "=== сводка $(date)"
python scripts/kd1_robustness.py --runs $D/runs --out $D/runs/kd1_robustness
echo "=== готово $(date)"
