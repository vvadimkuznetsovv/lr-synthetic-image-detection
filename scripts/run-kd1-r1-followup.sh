#!/usr/bin/env bash
# Статья 1 КД, r1: после run-kd1-r1-gpu.sh – пересжатые подлинные для B-Free и Corvi 2023 по одному изображению
# (в h0nr размеры 768 и 512 идут подряд, пакет с изображениями разного размера не собирается), затем расчёты
# kd1_r1_gpu_calc.py на процессоре. Пишет только в $LRSID_DATA/runs/kd1_r1/.
# Запуск: GPU=0 nice -n 19 bash scripts/run-kd1-r1-followup.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
W=$D/runs/kd1_r1/gpu
L=$W/logs
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
until grep -q "=== готово" $D/runs/kd1_r1/gpu.log; do sleep 120; done
echo "=== пересжатые подлинные, пакет 1 $(date)"
for det in bfree corvi; do
    [ -s $W/scores/h0nr_$det/${det}_scores.npz ] || python scripts/score_external_detectors.py --own $W/interp/h0nr_768 \
        --detectors $det --out-dir $W/scores/h0nr_$det --batch 1 > $L/h0nr_${det}_b1.log 2>&1 || echo "ОШИБКА h0nr $det"
done
echo "=== расчёты $(date)"
CUDA_VISIBLE_DEVICES="" python scripts/kd1_r1_gpu_calc.py --work $W > $D/runs/kd1_r1/calc.log 2>&1 || echo "ОШИБКА calc"
echo "=== всё готово $(date)"
