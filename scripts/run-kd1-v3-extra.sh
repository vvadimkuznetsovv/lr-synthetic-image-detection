#!/bin/bash
# Статья 1 КД, версия 3: дополнительные проверки.
#   cpu – подготовка данных без уменьшения (М12.1), CLIP-ЛК при разных разбиениях (М6.1), исключение генератора для
#         CLIP-ЛК (М2.3). Сразу, только процессор.
#   gpu – ждёт, пока карты свободны, и раздаёт задания по четырём картам: признаки и
#         оценки детекторов без уменьшения, ResNet-50 с пятью зёрнами, исключение генератора для ResNet-50.
#   lr  – LR-системы и сводки по готовым оценкам, только процессор.
# Запуск:
#   bash scripts/run-kd1-v3-extra.sh cpu
#   bash scripts/run-kd1-v3-extra.sh gpu
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
I=$D/interp
F=$D/features
FN=$F/no_resize
R=$D/runs/kd1_v3
export PYTHONIOENCODING=utf-8
mkdir -p "$R" "$FN"

cpu() {
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python scripts/prepare_no_resize.py --kind ntire --index $I/prepared_768/index.csv --out $I/prepared_768_nr
    python scripts/prepare_no_resize.py --kind openfake --index $I/openfake_768/index.csv --out $I/openfake_768_nr
    python scripts/kd1_v3_logo.py --detector clip --reps 3 --jobs 24 --out $R/logo > $R/logo_clip.log 2>&1
    for s in 1 2 3 4 5; do
        for cal in iso platt; do
            mkdir -p $R/seeds/crop_s$s
            OMP_NUM_THREADS=4 python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz \
                --openfake-npz $F/openfake_768_qg.npz --mode crop --calibrator $cal --seed $s --n-boot 200 --elub-boot 20 \
                --out $R/seeds/crop_s$s > $R/seeds/crop_s$s/log_$cal.txt 2>&1 &
        done
        wait
    done
    echo "=== cpu готово $(date)"
}

free_cards() {   # все четыре карты свободны
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)" = "0" ]
}

card_free() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 20000 ]; }

worker() {   # очередь заданий – файл, строка снимается под блокировкой; карту с чужой тяжёлой задачей не занимаем
    local g=$1 line
    while :; do
        until card_free "$g"; do sleep 120; done
        line=$(flock "$Q.lock" bash -c "head -n 1 '$Q'; sed -i 1d '$Q'")
        [ -z "$line" ] && break
        echo "[$g] $(date +%H:%M) $line"
        CUDA_VISIBLE_DEVICES=$g bash -c "$line" || echo "[$g] ОШИБКА: $line"
    done
}

gpu() {
    until free_cards; do sleep 300; done
    echo "=== карты свободны $(date)"
    Q=$R/extra_queue.txt
    P=$I/prepared_768_nr
    O=$I/openfake_768_nr
    : > "$Q"
    {
        echo "python scripts/extract_image_features.py --root $P --out $FN/prepared_768_qg.npz > $R/nr_feat_prepared.log 2>&1"
        echo "python scripts/extract_image_features.py --root $O --out $FN/openfake_768_qg.npz > $R/nr_feat_openfake.log 2>&1"
        echo "python scripts/train_strong_detector.py --prepared $P --openfake $O --out $FN/strong_scores.npz --epochs 4 > $R/nr_strong.log 2>&1"
        for det in commfor clipdet; do
            echo "python scripts/score_external_detectors.py --prepared $P --openfake $O --detectors $det --out-dir $FN --batch 32 > $R/nr_$det.log 2>&1"
        done
        echo "python scripts/score_external_detectors.py --prepared $P --openfake $O --detectors corvi --out-dir $FN --batch 4 > $R/nr_corvi.log 2>&1"
        echo "python scripts/score_external_detectors.py --prepared $P --openfake $O --detectors bfree --out-dir $FN --batch 8 > $R/nr_bfree.log 2>&1"
        for s in 1 2 3 4 5; do
            echo "python scripts/train_strong_detector.py --prepared $I/prepared_768 --openfake $I/openfake_768 --seed $s --train-seed $s --out $F/seeds/strong_s$s.npz --epochs 4 > $R/seed_strong_$s.log 2>&1"
        done
        for k in $(seq 0 28); do
            echo "python scripts/kd1_v3_logo.py --detector resnet --folds $k:29:29 --out $R/logo > $R/logo_resnet_$k.log 2>&1"
        done
    } > "$Q"
    mkdir -p "$F/seeds"
    for g in 0 1 2 3; do worker "$g" & done
    wait
    echo "=== gpu готово $(date)"
    lr
}

lr() {
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
    NR="--train-npz $FN/prepared_768_qg.npz --openfake-npz $FN/openfake_768_qg.npz"
    for det in crop strong commfor clipdet corvi bfree; do
        case $det in crop) A="--mode crop" ;; *) A="--scores-npz $FN/${det}_scores.npz" ;; esac
        for cal in iso platt; do
            mkdir -p $R/no_resize/$det
            python scripts/e_kd1_generator_shift.py $NR $A --calibrator $cal --out $R/no_resize/$det > $R/no_resize/$det/log_$cal.txt 2>&1 &
            python scripts/e_kd1_pooled_calibration.py --train-npz $FN/prepared_768_qg.npz --openfake-npz $FN/openfake_768_qg.npz \
                $A --calibrator $cal --out $R/no_resize/$det > $R/no_resize/$det/log_pool_$cal.txt 2>&1 &
        done
    done
    wait
    [ -f $FN/strong_scores.npz ] || true
    for s in 1 2 3 4 5; do
        mkdir -p $R/seeds/strong_s$s
        for cal in iso platt; do
            python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
                --scores-npz $F/seeds/strong_s$s.npz --calibrator $cal --seed $s --n-boot 200 --elub-boot 20 \
                --out $R/seeds/strong_s$s > $R/seeds/strong_s$s/log_$cal.txt 2>&1 &
        done
    done
    wait
    python scripts/kd1_v3_logo.py --summary --out $R/logo > $R/logo_summary.md 2>&1
    echo "=== lr готово $(date)"
}

"$1"
