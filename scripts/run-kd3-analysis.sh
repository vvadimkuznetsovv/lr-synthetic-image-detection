#!/bin/bash
# Э-КД3: всё после генерации – подготовка собственных генераций тем же конвейером 768/JPEG, признаки CLIP
# (точная сеть), анализ зондом CLIP (4 варианта, границы ELUB сверяются с kd1v4), сильная сеть: переобучение
# с сохранением весов и оценкой всех наборов, Э-КД1 и Э-КД3 на её логитах.
# Запуск (собственные генерации и VAE-прогон должны быть готовы):
#   bash scripts/run-kd3-analysis.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
I=$D/interp
R=$D/runs
VAL=$D/raw/ntire2026/val
export PYTHONIOENCODING=utf-8
GPU=${GPU:-2}   # все шаги на одной карте

echo "=== подготовка собственных генераций $(date)"
OWN=$I/own_kd3_768
if [ ! -f "$OWN/index.csv" ]; then
    for dir in $I/own_kd3/own__*; do
        [ -d "$dir" ] || continue
        name=$(basename "$dir"); group="own-${name#own__}"
        n=$(ls "$dir"/*.jpg 2>/dev/null | wc -l)
        [ "$n" -ge 40 ] || { echo "$group: $n изображений – пропуск"; continue; }
        labels=$R/kd3_labels_$group.csv
        { echo "image_name,label"; for f in "$dir"/*.jpg; do echo "$(basename "$f"),1"; done; } > "$labels"
        python scripts/prepare_images.py --src "$dir" --labels "$labels" --group "$group" --out "$OWN" \
            --side 768 --min-side 768
    done
fi

echo "=== признаки CLIP $(date)"
[ -s $F/own_kd3_768_qg.npz ] || CUDA_VISIBLE_DEVICES=$GPU python scripts/extract_image_features.py \
    --root $OWN --out $F/own_kd3_768_qg.npz > $R/feat_own_kd3_768_qg.log 2>&1
[ -s $F/vae_rt_768_qg.npz ] || CUDA_VISIBLE_DEVICES=$GPU python scripts/extract_image_features.py \
    --root $I/vae_rt_768 --out $F/vae_rt_768_qg.npz > $R/feat_vae_rt_768_qg.log 2>&1
for n in own_kd3_768_qg vae_rt_768_qg; do
    [ -s $F/$n.npz ] || { echo "нет $F/$n.npz – см. $R/feat_$n.log"; exit 1; }
done

echo "=== Э-КД3, зонд CLIP $(date)"
mkdir -p $R/kd3
for mode in crop resize; do for cal in iso platt; do
    CUDA_VISIBLE_DEVICES="" python scripts/e_kd3_mechanism.py --train-npz $F/prepared_768_qg.npz \
        --own-npz $F/own_kd3_768_qg.npz --rt-npz $F/vae_rt_768_qg.npz --mode $mode --calibrator $cal \
        --check-kd1 $R/kd1v4/kd1_${mode}_${cal}.json --out $R/kd3 > $R/kd3/log_${mode}_${cal}.txt 2>&1 &
done; done
wait

echo "=== сильная сеть: переобучение с сохранением весов и оценка всех наборов $(date)"
[ -s $F/strong_scores_v2.npz ] || CUDA_VISIBLE_DEVICES=$GPU python scripts/train_strong_detector.py \
    --prepared $I/prepared_768 --openfake $I/openfake_768 --extra own=$OWN --extra rt=$I/vae_rt_768 \
    --save-model $R/strong_resnet50_v2.pt --out $F/strong_scores_v2.npz --epochs 4 > $R/strong_v2.log 2>&1
[ -s $F/strong_scores_v2.npz ] || { echo "нет логитов сети – см. $R/strong_v2.log"; exit 1; }

echo "=== Э-КД1 и Э-КД3 на логитах новой сети $(date)"
mkdir -p $R/kd1v5_strong
for cal in iso platt; do
    CUDA_VISIBLE_DEVICES="" python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz \
        --openfake-npz $F/openfake_768_qg.npz --scores-npz $F/strong_scores_v2.npz --calibrator $cal --dump-lr \
        --ntire-val-labels $VAL --out $R/kd1v5_strong > $R/kd1v5_strong/log_strong_${cal}.txt 2>&1 &
    CUDA_VISIBLE_DEVICES="" python scripts/e_kd3_mechanism.py --train-npz $F/prepared_768_qg.npz \
        --own-npz $F/own_kd3_768_qg.npz --rt-npz $F/vae_rt_768_qg.npz --scores-npz $F/strong_scores_v2.npz \
        --calibrator $cal --out $R/kd3 > $R/kd3/log_strong_${cal}.txt 2>&1 &
done
wait
echo "=== готово $(date)"
