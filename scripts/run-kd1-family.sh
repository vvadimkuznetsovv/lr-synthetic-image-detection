#!/bin/bash
# Статья 1 КД: исключение семейства при обучении, три повтора, оба варианта обработки. CLIP-ЛК – процессор,
# ResNet-50 – очередь на картах; карта занимается, только если на ней меньше 20 ГБ.
#   bash scripts/run-kd1-family.sh
set -u
cd "$(dirname "$0")/.."
R=${LRSID_DATA:-data}/runs/kd1_v3
O=$R/family
export PYTHONIOENCODING=utf-8
mkdir -p $O/base $O/nr
for v in base nr; do cp -n $R/logo2_$v/*___all___*.json $O/$v/; done
for v in base nr; do
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python scripts/kd1_v3_logo.py --detector clip --variant $v --family --reps 3 --jobs 24 --out $O/$v > $O/clip_$v.log 2>&1 || echo "ОШИБКА clip $v"
done
echo "=== CLIP-ЛК готов $(date)"
N=$(CUDA_VISIBLE_DEVICES="" python scripts/kd1_v3_logo.py --list-families --out /tmp/fam_list 2>/dev/null | grep -c "^fam-")
echo "семейств-складок: $N"
Q=$O/queue.txt
: > "$Q"
for v in base nr; do
    for rep in 0 1 2; do
        for k in $(seq 0 $N); do
            echo "python scripts/kd1_v3_logo.py --detector resnet --variant $v --family --folds $k:$((N+1)):$((N+1)) --rep-only $rep --out $O/$v > $O/resnet_${v}_${k}_r$rep.log 2>&1" >> "$Q"
        done
    done
done
echo "заданий на картах: $(wc -l < "$Q")"
card_free() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 20000 ]; }
worker() {
    local g=$1 line
    while :; do
        until card_free "$g"; do sleep 60; done
        line=$(flock "$Q.lock" bash -c "head -n 1 '$Q'; sed -i 1d '$Q'")
        [ -z "$line" ] && break
        echo "[$g] $(date +%H:%M) $line" | cut -c1-130
        CUDA_VISIBLE_DEVICES=$g bash -c "$line" || echo "[$g] ОШИБКА: $line"
    done
}
for g in 0 1 2 3; do worker "$g" & done
wait
python scripts/kd1_family_summary.py --dir $O > $O/summary.md 2>&1
echo "=== готово $(date)"
