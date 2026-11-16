#!/bin/bash
# Статья 1 КД, версия 3: контроли опыта с исключением генератора. Генерации без уменьшения, признаки CLIP, затем опыт
# для CLIP-ЛК (процессор) и ResNet-50 (карты) в двух вариантах данных, с проверкой на OpenFake.
#   bash scripts/run-kd1-v3-logo2.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
I=$D/interp
FN=$D/features/no_resize
R=$D/runs/kd1_v3
export PYTHONIOENCODING=utf-8
ROOTS="full e0 e0new late lumina2 omnigen flux2dev2k"
for r in $ROOTS; do
    python scripts/prepare_no_resize.py --kind own --src $I/own_kd3_$r --index $I/own_kd3_${r}_768/index.csv \
        --out $I/own_kd3_${r}_768_nr --procs 16 | tail -n 1
done

Q=$R/logo2_queue.txt
: > "$Q"
for r in $ROOTS; do
    echo "python scripts/extract_image_features.py --root $I/own_kd3_${r}_768_nr --out $FN/own_kd3_${r}_768_qg.npz > $R/nr_feat_own_$r.log 2>&1" >> "$Q"
done
card_free() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 20000 ]; }
worker() {
    local g=$1 line
    while :; do
        until card_free "$g"; do sleep 60; done
        line=$(flock "$Q.lock" bash -c "head -n 1 '$Q'; sed -i 1d '$Q'")
        [ -z "$line" ] && break
        echo "[$g] $(date +%H:%M) $line" | cut -c1-120
        CUDA_VISIBLE_DEVICES=$g bash -c "$line" || echo "[$g] ОШИБКА: $line"
    done
}
for g in 0 1 2 3; do worker "$g" & done
wait
echo "=== признаки готовы $(date)"

for v in base nr; do
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python scripts/kd1_v3_logo.py --detector clip --variant $v --reps 3 --jobs 24 --out $R/logo2_$v > $R/logo2_clip_$v.log 2>&1 \
        || echo "ОШИБКА clip $v"
done
echo "=== CLIP-ЛК готов $(date)"

: > "$Q"
for v in base nr; do
    for k in $(seq 0 28); do
        echo "python scripts/kd1_v3_logo.py --detector resnet --variant $v --folds $k:29:29 --out $R/logo2_$v > $R/logo2_resnet_${v}_$k.log 2>&1" >> "$Q"
    done
done
for g in 0 1 2 3; do worker "$g" & done
wait
for v in base nr; do
    CUDA_VISIBLE_DEVICES="" python scripts/kd1_v3_logo.py --summary --out $R/logo2_$v > $R/logo2_summary_$v.md 2>&1
done
echo "=== готово $(date)"
