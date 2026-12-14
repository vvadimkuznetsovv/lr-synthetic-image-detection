#!/usr/bin/env bash
# Статья 1 КД, r1: калибровка Платта на выборке из изображений авторов без уменьшения (столбец «другой источник»
# таблицы 8 для табл. П8.5–П8.7). Изотонический вариант посчитан в run-kd1-r1-gpu.sh (calc/pool).
# Запуск:
#   nice -n 19 bash scripts/run-kd1-r1-pool-platt.sh
set -uo pipefail
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONIOENCODING=utf-8
W=$D/runs/kd1_r1/gpu
FN=$D/features/no_resize
O=$W/calc/pool_platt
mkdir -p $O
echo "=== начало $(date)"
python -c "import sys; sys.path.insert(0,'scripts'); import kd1_r1_gpu_calc as g; print(g.stage('$W'))" || exit 1
PC="python scripts/e_kd1_pooled_calibration.py --train-npz $FN/prepared_768_qg.npz --openfake-npz $FN/openfake_768_qg.npz --calibrator platt --pool own"
OWN=""
for p in full e0 e0new late lumina2 omnigen flux2dev2k; do OWN="$OWN --own-npz $FN/own_kd3_${p}_768_qg.npz"; done
mkdir -p $O/crop
$PC --mode crop $OWN --out $O/crop > $O/crop/log.txt 2>&1 &
for det in strong commfor clipdet corvi bfree; do
  mkdir -p $O/$det
  npz=$W/stage/${det}_scores.npz; [ $det = strong ] && npz=$W/stage/strong_scores_v2all.npz
  $PC --scores-npz $npz --out $O/$det > $O/$det/log.txt 2>&1 &
  [ $det = commfor ] && wait
done
wait
for d in $O/*/; do echo "$d: $(ls $d | tr '\n' ' ')"; done
echo "=== готово $(date)"
