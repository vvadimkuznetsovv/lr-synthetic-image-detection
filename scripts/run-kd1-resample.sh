#!/bin/bash
# Статья 1 КД, проверка: история уменьшения подлинных кадров. Подлинные проверочной части
# готовятся заново (прежним конвейером и с размером подделок), их оценивают все шесть детекторов на четырёх
# картах, затем kd1_resample_check.py. Запуск:
#   bash scripts/run-kd1-resample.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
I=$D/interp
R=$I/ntire_test_matched_768
export PYTHONIOENCODING=utf-8
echo "=== подготовка $(date)"
[ -s $R/index.csv ] || python scripts/make_matched_reals.py --train-npz $F/prepared_768_qg.npz --prepared $I/prepared_768 \
    --openfake $I/openfake_768 --src $I/ntire2026/shard_5/images --out $R || exit 1
echo "=== оценки $(date)"
mkdir -p $F/matched
CUDA_VISIBLE_DEVICES=0 python scripts/extract_image_features.py --root $R --out $F/ntire_matched_qg.npz \
    > $D/runs/resample_clip336.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/extract_image_features.py --root $R --out $F/ntire_matched_vitl14_224.npz \
    --model ViT-L-14-quickgelu --size 224 > $D/runs/resample_clip224.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python scripts/train_strong_detector.py --prepared $I/prepared_768 --openfake $I/openfake_768 \
    --extra matched=$R --load-model $D/runs/strong_resnet50_v2.pt --out $F/strong_scores_matched.npz \
    > $D/runs/resample_strong.log 2>&1 &
(CUDA_VISIBLE_DEVICES=3 python scripts/score_external_detectors.py --own $R --detectors commfor,clipdet \
    --out-dir $F/matched && CUDA_VISIBLE_DEVICES=3 python scripts/score_external_detectors.py --own $R \
    --detectors corvi --batch 4 --out-dir $F/matched) > $D/runs/resample_external.log 2>&1 &
wait
for f in $F/ntire_matched_qg.npz $F/ntire_matched_vitl14_224.npz $F/strong_scores_matched.npz \
         $F/matched/commfor_scores.npz $F/matched/clipdet_scores.npz $F/matched/corvi_scores.npz; do
    [ -s $f ] || { echo "нет $f – см. логи resample_*"; exit 1; }
done
echo "=== анализ $(date)"
CUDA_VISIBLE_DEVICES="" python scripts/kd1_resample_check.py --out $D/runs/kd1_resample
echo "=== готово $(date)"
