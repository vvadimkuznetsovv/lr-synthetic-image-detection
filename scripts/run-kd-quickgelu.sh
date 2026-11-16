#!/bin/bash
# Пересчёт Э-КД1 на точной сети CLIP ViT-L-14-336-quickgelu (22.09.2026).
# kd1v3 посчитан на признаках сети с GELU; старые файлы признаков и прогоны не трогаются.
# Контроль: строки сильного детектора (ResNet-50, логиты не зависят от CLIP) обязаны совпасть с kd1v3.
# Запуск: bash scripts/run-kd-quickgelu.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
VAL=$D/raw/ntire2026/val
export PYTHONIOENCODING=utf-8

echo "=== признаки $(date)"
CUDA_VISIBLE_DEVICES=0 python scripts/extract_image_features.py --root $D/interp/prepared_768 \
    --out $F/prepared_768_qg.npz > $D/runs/feat_prepared_768_qg.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/extract_image_features.py --root $D/interp/openfake_768 \
    --out $F/openfake_768_qg.npz > $D/runs/feat_openfake_768_qg.log 2>&1 &
wait
for n in prepared_768_qg openfake_768_qg; do
    [ -s $F/$n.npz ] || { echo "нет $F/$n.npz – см. $D/runs/feat_$n.log"; exit 1; }
done

echo "=== сверка со старыми признаками $(date)"
python - <<EOF
import numpy as np
for n in ("prepared_768", "openfake_768"):
    a, b = np.load("$F/%s.npz" % n), np.load("$F/%s_qg.npz" % n)
    assert (a["image_id"] == b["image_id"]).all() and (a["label"] == b["label"]).all(), n + ": состав кадров разошёлся"
    for m in ("crop", "resize"):
        x, y = a["feat_" + m].astype(float), b["feat_" + m].astype(float)
        c = (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)
        print(f"{n} {m}: сеть {b['clip_model']}, косинус со старыми признаками медиана {np.median(c):.3f}, "
              f"мин {c.min():.3f}, n={len(c)}")
EOF

export CUDA_VISIBLE_DEVICES=""
mkdir -p $D/runs/kd1v4
echo "=== КД1 $(date)"
for mode in crop resize; do for cal in iso platt; do
    python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
        --mode $mode --calibrator $cal --dump-lr --ntire-val-labels $VAL --out $D/runs/kd1v4 \
        > $D/runs/kd1v4/log_${mode}_${cal}.txt 2>&1 &
done; done
for cal in iso platt; do
    python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
        --scores-npz $F/strong_scores.npz --calibrator $cal --dump-lr --ntire-val-labels $VAL --out $D/runs/kd1v4 \
        > $D/runs/kd1v4/log_strong_${cal}.txt 2>&1 &
done
wait
echo "=== готово $(date)"
