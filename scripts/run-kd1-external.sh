#!/bin/bash
# Статья 1 КД, пункт А: опубликованные детекторы (Community Forensics, CLIP-детектор Cozzolino, Corvi 2023) –
# оценки на prepared, OpenFake и всех собственных генерациях (score_external_detectors.py), затем та же
# LR-система: Э-КД1 (26 незнакомых генераторов OpenFake) и Э-КД3 (собственные генерации при закреплённом
# источнике). Каждый детектор – на своей карте.
# Запуск: bash scripts/run-kd1-external.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
I=$D/interp
R=$D/runs
VAL=$D/raw/ntire2026/val
export PYTHONIOENCODING=utf-8
OWN=""
for d in own_kd3_full_768 own_kd3_e0_768 own_kd3_e0new_768 own_kd3_late_768 own_kd3_lumina2_768 \
         own_kd3_omnigen_768 own_kd3_flux2dev2k_768; do
    [ -f $I/$d/index.csv ] && OWN="$OWN --own $I/$d"
done
echo "=== оценки детекторов $(date); собственные: $OWN"
g=0
for det in commfor clipdet corvi; do
    CUDA_VISIBLE_DEVICES=$g python scripts/score_external_detectors.py --prepared $I/prepared_768 \
        --openfake $I/openfake_768 $OWN --detectors $det --out-dir $F --batch $([ $det = corvi ] && echo 4 || echo 32) > $R/score_$det.log 2>&1 &
    g=$((g + 1))
done
wait
for det in commfor clipdet corvi; do
    [ -s $F/${det}_scores.npz ] || { echo "нет $F/${det}_scores.npz – см. $R/score_$det.log"; exit 1; }
done

echo "=== LR-система $(date)"
export CUDA_VISIBLE_DEVICES=""
for det in commfor clipdet corvi; do
    mkdir -p $R/kd1_$det $R/kd3_$det
    for cal in iso platt; do
        python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
            --scores-npz $F/${det}_scores.npz --calibrator $cal --dump-lr --ntire-val-labels $VAL \
            --out $R/kd1_$det > $R/kd1_$det/log_$cal.txt 2>&1 &
    done
done
wait
echo "=== готово $(date)"
