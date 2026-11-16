#!/bin/bash
# Статья 1 КД: опубликованный детектор UnivFD (Ojha et al., CVPR 2023) как сравнение с современным аналогом
# (требование журнала «Информатика и автоматизация»). Признаки CLIP ViT-L/14@224 (QuickGELU) центрального кропа
# плюс линейный слой авторов – оценка детектора; дальше та же LR-система Э-КД1 (калибратор, ELUB, разложение).
# Запуск: bash scripts/run-kd1-univfd.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
VAL=$D/raw/ntire2026/val
GPU=${GPU:-3}
export PYTHONIOENCODING=utf-8

echo "=== признаки OpenFake 224 $(date)"
[ -s $F/openfake_768_vitl14_224.npz ] || CUDA_VISIBLE_DEVICES=$GPU python scripts/extract_image_features.py \
    --root $D/interp/openfake_768 --out $F/openfake_768_vitl14_224.npz --model ViT-L-14-quickgelu --size 224 \
    > $D/runs/feat_openfake_768_vitl14_224.log 2>&1
[ -s $F/openfake_768_vitl14_224.npz ] || { echo "нет признаков – см. $D/runs/feat_openfake_768_vitl14_224.log"; exit 1; }

echo "=== оценки UnivFD $(date)"
CUDA_VISIBLE_DEVICES="" python - <<EOF
import numpy as np, torch
sd = torch.load("$D/models/univfd/fc_weights.pth", map_location="cpu")
w, b = sd["weight"].double().numpy().ravel(), float(sd["bias"].double().numpy().ravel()[0])
out = {}
for name, f, ref in (("prepared", "prepared_768_vitl14_224", "prepared_768_qg"),
                     ("openfake", "openfake_768_vitl14_224", "openfake_768_qg")):
    a, r = np.load("$F/%s.npz" % f), np.load("$F/%s.npz" % ref)
    assert (a["image_id"].astype(str) == r["image_id"].astype(str)).all(), name + ": порядок кадров разошёлся"
    out[name + "_score"] = (a["feat_crop"].astype(np.float64) @ w + b).astype(np.float32)
    out[name + "_image_id"] = a["image_id"]
    out[name + "_label"] = a["label"]; out[name + "_group"] = a["group"]
np.savez_compressed("$F/univfd_scores.npz", **out)
print("сохранено", {k: v.shape for k, v in out.items()})
EOF

export CUDA_VISIBLE_DEVICES=""
mkdir -p $D/runs/kd1_univfd
for cal in iso platt; do
    python scripts/e_kd1_generator_shift.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
        --scores-npz $F/univfd_scores.npz --calibrator $cal --dump-lr --ntire-val-labels $VAL --out $D/runs/kd1_univfd \
        > $D/runs/kd1_univfd/log_univfd_${cal}.txt 2>&1 &
done
wait
echo "=== готово $(date)"
