#!/bin/bash
# SPAI на 28 собственных моделях (основная обработка): четыре части на четырёх картах, затем ключи own_* дописываются в spai_scores.npz.
#   bash scripts/run-kd1-spai-own.sh
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
D="${LRSID_DATA:-data}"; I=$D/interp; F=$D/features; R=$D/runs/kd1_v3
V=${SPAI_PYTHON:-python}
T=$F/_spai_own
mkdir -p $T/p0 $T/p1 $T/p2 $T/p3
CUDA_VISIBLE_DEVICES=0 $V scripts/score_external_detectors.py --own $I/own_kd3_full_768 --detectors spai --out-dir $T/p0 --batch 1 > $R/so_0.log 2>&1 &
A=$!
CUDA_VISIBLE_DEVICES=1 $V scripts/score_external_detectors.py --own $I/own_kd3_e0_768 --detectors spai --out-dir $T/p1 --batch 1 > $R/so_1.log 2>&1 &
B=$!
CUDA_VISIBLE_DEVICES=2 $V scripts/score_external_detectors.py --own $I/own_kd3_e0new_768 --detectors spai --out-dir $T/p2 --batch 1 > $R/so_2.log 2>&1 &
C=$!
CUDA_VISIBLE_DEVICES=3 $V scripts/score_external_detectors.py --own $I/own_kd3_late_768 --own $I/own_kd3_lumina2_768 --own $I/own_kd3_omnigen_768 --own $I/own_kd3_flux2dev2k_768 --detectors spai --out-dir $T/p3 --batch 1 > $R/so_3.log 2>&1 &
E=$!
wait $A || { echo "ошибка p0"; exit 1; }
wait $B || { echo "ошибка p1"; exit 1; }
wait $C || { echo "ошибка p2"; exit 1; }
wait $E || { echo "ошибка p3"; exit 1; }
$V - "$T" "$F" <<'PY'
import os, sys
import numpy as np
t, f = sys.argv[1:3]
parts = [np.load(os.path.join(t, p, "spai_scores.npz"), allow_pickle=False) for p in ("p0", "p1", "p2", "p3")]
dst = os.path.join(f, "spai_scores.npz")
with np.load(dst, allow_pickle=False) as z:
    res = {k: z[k] for k in z.files}
for k in ("own_score", "own_label", "own_group", "own_image_id"):
    res[k] = np.concatenate([p[k] for p in parts])
tmp = os.path.join(t, "merged.npz")
np.savez_compressed(tmp, **res)
os.replace(tmp, dst)
print("дописано:", res["own_score"].shape, "групп", len(set(res["own_group"].tolist())))
PY
echo "=== готово $(date)"
