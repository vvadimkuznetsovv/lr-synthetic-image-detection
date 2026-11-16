#!/bin/bash
# Статья 1 КД, версия 3: способы исправления (сдвиг, стягивание, логистическая и бета-калибровка) в варианте без уменьшения.
# Только процессор: LR с сохранением по изображениям, затем kd1_v3_baselines.py по каждой системе.
#   bash scripts/run-kd1-v3-fix-nr.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features/no_resize
R=$D/runs/kd1_v3
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for det in crop strong commfor clipdet corvi bfree; do
    case $det in crop) A="--mode crop" ;; *) A="--scores-npz $F/${det}_scores.npz" ;; esac
    for cal in iso platt; do
        python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
            $A --calibrator $cal --dump-lr --out $R/no_resize/$det > $R/no_resize/$det/log_dump_$cal.txt 2>&1 &
    done
done
wait
echo "=== LR готовы $(date)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for name in "CLIP-классификатор" "ResNet-50" "Community Forensics" "Corvi 2023" "CLIP-детектор" "B-Free"; do
    python scripts/kd1_v3_baselines.py --runs $D/runs --out $R/baselines_nr --variant nr --only "$name" \
        > "$R/baselines_nr_${name// /_}.log" 2>&1 &
done
wait
echo "=== готово $(date)"
