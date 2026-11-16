#!/bin/bash
# SPAI без изменения размера на свободных картах: prepared – карта 0, openfake – карта 1.
# Итоговый файл появляется атомарно: его ждёт run-kd1-modern-lr.sh spai.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
I=${LRSID_DATA:-data}/interp
FN=${LRSID_DATA:-data}/features/no_resize
R=${LRSID_DATA:-data}/runs
V=${SPAI_PYTHON:-python}
T=$FN/_spai_split
[ -e "$FN/spai_scores.npz" ] && { echo "уже есть"; exit 1; }
mkdir -p "$T/prepared" "$T/openfake"
CUDA_VISIBLE_DEVICES=0 $V scripts/score_external_detectors.py --prepared $I/prepared_768_nr --detectors spai --out-dir "$T/prepared" --batch 1 > $R/nr_spai_prepared.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 $V scripts/score_external_detectors.py --openfake $I/openfake_768_nr --detectors spai --out-dir "$T/openfake" --batch 1 > $R/nr_spai_openfake.log 2>&1 &
P2=$!
wait $P1; E1=$?
wait $P2; E2=$?
if [ $E1 -ne 0 ] || [ $E2 -ne 0 ]; then echo "ошибка: prepared=$E1 openfake=$E2" > $R/nr_spai_merge.log; exit 1; fi
$V - "$T" "$FN" > $R/nr_spai_merge.log 2>&1 <<'EOF'
import os, sys
import numpy as np
t, fn = sys.argv[1:3]
res = {}
for part in ("prepared", "openfake"):
    with np.load(os.path.join(t, part, "spai_scores.npz"), allow_pickle=False) as z:
        res.update({k: z[k] for k in z.files})
tmp = os.path.join(t, "merged.npz")
np.savez_compressed(tmp, **res)
os.replace(tmp, os.path.join(fn, "spai_scores.npz"))
print("объединено:", {k: v.shape for k, v in res.items() if k.endswith("_score")})
EOF
