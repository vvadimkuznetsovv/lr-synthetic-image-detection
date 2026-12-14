#!/bin/bash
# Статья 1 КД, доработка по рецензиям (r1): оценки, которых не было для варианта без уменьшения.
# Одна карта (GPU=<номер>), nice; данные только читаются, всё пишется в $W (= $LRSID_DATA/runs/kd1_r1/gpu).
#   1) изображения авторов без уменьшения (own_kd3_*_768_nr) – Community Forensics, Cozzolino 2024, Corvi 2023, B-Free;
#   2) проверочные подлинные NTIRE без уменьшения, пересжатые JPEG 60 и уменьшенные до 512 с JPEG 75 (как h0_768, но из
#      prepared_768_nr) – те же детекторы и признаки CLIP;
#   3) ResNet-50 без уменьшения заново с тем же начальным значением, веса сохраняются; той же сетью оцениваются изображения
#      авторов и пересжатые подлинные (сверка с features/no_resize/strong_scores.npz – в сводке);
#   4) признаки CLIP ViT-L/14@224 (QuickGELU) для UnivFD без уменьшения;
#   5) пять повторов обучения ResNet-50 без уменьшения с другими начальными значениями (как seeds для основного варианта).
# Запуск (журнал – в $LRSID_DATA/runs/kd1_r1/gpu.log, его ждёт run-kd1-r1-followup.sh):
#   GPU=0 nice -n 19 bash scripts/run-kd1-r1-gpu.sh > $LRSID_DATA/runs/kd1_r1/gpu.log 2>&1
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
GPU=${GPU:?номер карты}
export CUDA_VISIBLE_DEVICES=$GPU
D="${LRSID_DATA:-data}"
I=$D/interp
W=$D/runs/kd1_r1/gpu
L=$W/logs
mkdir -p $W/interp $W/scores $W/feat $W/seeds $L
OWN=""
for r in full e0 e0new late lumina2 omnigen flux2dev2k; do OWN="$OWN --own $I/own_kd3_${r}_768_nr"; done
EXTRA=""
for r in full e0 e0new late lumina2 omnigen flux2dev2k; do EXTRA="$EXTRA --extra own_$r=$I/own_kd3_${r}_768_nr"; done

echo "=== 0. пересжатые подлинные без уменьшения $(date)"
[ -s $W/interp/h0nr_768/index.csv ] || CUDA_VISIBLE_DEVICES="" python - <<EOF
import csv, os, numpy as np
from PIL import Image
I, out, SEED = "$I", "$W/interp/h0nr_768", 20260919
for g in ("ntire-q60", "ntire-512-q75"):
    os.makedirs(os.path.join(out, g), exist_ok=True)
d = np.load("$D/features/prepared_768_qg.npz", allow_pickle=False)     # то же разбиение, что в prepare_kd1_controls.h0
y, g, ids = d["label"].astype(int), d["group"].astype(str), d["image_id"].astype(str)
rng = np.random.default_rng(SEED)
idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
neg = [ids[i] for i in idx[int(0.75 * len(idx)):] if y[i] == 0]
ref = {r["image_id"] for r in csv.DictReader(open(I + "/h0_768/index.csv", encoding="utf-8")) if r["group"] == "ntire-q60"}
assert set(neg) == ref, "состав пересжатых подлинных разошёлся с h0_768"
for i in neg:
    im = Image.open(f"{I}/prepared_768_nr/ntire-train5/{i}.jpg").convert("RGB")
    im.save(os.path.join(out, "ntire-q60", i + ".jpg"), "JPEG", quality=60)
    im.resize((512, 512), Image.LANCZOS).save(os.path.join(out, "ntire-512-q75", i + ".jpg"), "JPEG", quality=75)
with open(os.path.join(out, "index.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["group", "label", "image_id", "src_w", "src_h", "q"])
    for i in neg:
        w.writerow(["ntire-q60", 0, i, 768, 768, 60]); w.writerow(["ntire-512-q75", 0, i, 512, 512, 75])
print("готово:", len(neg), "подлинных")
EOF

echo "=== 1. ResNet-50 без уменьшения (то же разбиение, начальное значение обучения не задаётся), изображения авторов и пересжатые $(date)"
[ -s $W/scores/strong_nr_all.npz ] || python scripts/train_strong_detector.py --prepared $I/prepared_768_nr \
    --openfake $I/openfake_768_nr --epochs 4 --save-model $W/strong_resnet50_nr_r1.pt $EXTRA --extra h0nr=$W/interp/h0nr_768 \
    --out $W/scores/strong_nr_all.npz > $L/strong_nr_all.log 2>&1 || echo "ОШИБКА strong"

echo "=== 2. признаки CLIP пересжатых подлинных $(date)"
[ -s $W/feat/h0nr_qg.npz ] || python scripts/extract_image_features.py --root $W/interp/h0nr_768 --out $W/feat/h0nr_qg.npz \
    > $L/feat_h0nr.log 2>&1 || echo "ОШИБКА feat h0nr"

echo "=== 3. опубликованные детекторы: изображения авторов и пересжатые $(date)"
for det in commfor clipdet bfree corvi; do
    case $det in corvi) b=4 ;; bfree) b=8 ;; *) b=32 ;; esac
    mkdir -p $W/scores/own_$det $W/scores/h0nr_$det
    [ -s $W/scores/h0nr_$det/${det}_scores.npz ] || python scripts/score_external_detectors.py --own $W/interp/h0nr_768 \
        --detectors $det --out-dir $W/scores/h0nr_$det --batch $b > $L/h0nr_$det.log 2>&1 || echo "ОШИБКА h0nr $det"
    [ -s $W/scores/own_$det/${det}_scores.npz ] || python scripts/score_external_detectors.py $OWN \
        --detectors $det --out-dir $W/scores/own_$det --batch $b > $L/own_$det.log 2>&1 || echo "ОШИБКА own $det"
done

echo "=== 4. признаки UnivFD без уменьшения $(date)"
for k in prepared openfake; do
    [ -s $W/feat/${k}_768_nr_vitl14_224.npz ] || python scripts/extract_image_features.py --root $I/${k}_768_nr \
        --out $W/feat/${k}_768_nr_vitl14_224.npz --model ViT-L-14-quickgelu --size 224 > $L/feat_univfd_$k.log 2>&1 \
        || echo "ОШИБКА univfd $k"
done

echo "=== 5. повторы обучения ResNet-50 без уменьшения $(date)"
for s in 1 2 3 4 5; do
    [ -s $W/seeds/strong_nr_s$s.npz ] || python scripts/train_strong_detector.py --prepared $I/prepared_768_nr \
        --openfake $I/openfake_768_nr --seed $s --train-seed $s --epochs 4 --out $W/seeds/strong_nr_s$s.npz \
        > $L/seed_strong_nr_$s.log 2>&1 || echo "ОШИБКА seed $s"
done
echo "=== готово $(date)"
