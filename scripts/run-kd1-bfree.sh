#!/bin/bash
# Статья 1 КД: B-Free (Guillaro и др., CVPR 2025) как ещё одна LR-система. Оценки bfree_scores.npz уже посчитаны
# (score_external_detectors.py --detectors bfree, той же командой, что в run-kd1-external.sh). Здесь – всё остальное,
# только процессор: Э-КД1 (iso и Платт), объединённая калибровка (OpenFake, свои генерации, с подлинными OpenFake),
# пулы для сводки худших случаев, способы исправления по k примерам.
# Запуск: bash scripts/run-kd1-bfree.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
R=$D/runs
VAL=$D/raw/ntire2026/val
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
S=$F/bfree_scores.npz
[ -s $S ] || { echo "нет $S"; exit 1; }
echo "=== Э-КД1 $(date)"
mkdir -p $R/kd1_bfree
for cal in iso platt; do
    python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
        --scores-npz $S --calibrator $cal --dump-lr --ntire-val-labels $VAL --out $R/kd1_bfree > $R/kd1_bfree/log_$cal.txt 2>&1 &
done
wait
echo "=== пулы $(date)"
P="python scripts/e_kd1_pooled_calibration.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz --scores-npz $S"
RR=$R/kd1_v3/pooled_raw; RP=$R/kd1_v3/pooled; RK=$R/kd1_pooled
mkdir -p $RR $RP $RK
for cal in iso platt; do
    $P --calibrator $cal --dump-lr --out $RR > $RR/log_bfree_${cal}.txt 2>&1 &
    $P --calibrator $cal --pool own --dump-lr --out $RR > $RR/log_ownpool_bfree_${cal}.txt 2>&1 &
    $P --calibrator $cal --add-reals --dump-lr --out $RP > $RP/log_reals_bfree_${cal}.txt 2>&1 &
    for ex in model family; do
        sfx=$([ $ex = family ] && echo _family)
        $P --calibrator $cal --exclude $ex --dump-lr --out $RK > $RK/log_bfree${sfx}_${cal}.txt 2>&1 &
        $P --calibrator $cal --exclude $ex --pool own --dump-lr --out $RK > $RK/log_ownpool_bfree${sfx}_${cal}.txt 2>&1 &
        $P --calibrator $cal --exclude $ex --n-pool 1 3 10 25 --n-rep 5 --out $RK > $RK/log_curve_bfree${sfx}_${cal}.txt 2>&1 &
    done
done
wait
grep -l "Traceback\|Error" $RR/log_*bfree* $RP/log_*bfree* $RK/log_*bfree* $R/kd1_bfree/log_* && echo "=== есть ошибки"
echo "=== способы исправления и процедура $(date)"
python scripts/kd1_v3_baselines.py --runs $R --out $R/kd1_v3/baselines --only B-Free > $R/kd1_v3/baselines_bfree.log 2>&1 &
python scripts/kd1_robustness.py --runs $R --out $R/kd1_robustness_bfree > $R/kd1_robustness_bfree.log 2>&1 &
python scripts/kd1_v3_procedure.py --runs $R > $R/kd1_v3/procedure_new.md
wait
echo "=== готово $(date)"
