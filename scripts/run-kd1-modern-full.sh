#!/bin/bash
# Статья 1 КД: DDA, AlignedForensics и SPAI – оценки для анализов разделов 4.2 (другие подлинные, одинаковый коэффициент
# уменьшения), затем LR-системы при одинаковом коэффициенте. Каждое задание – на первой свободной карте.
#   bash scripts/run-kd1-modern-full.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
D="${LRSID_DATA:-data}"; I=$D/interp; F=$D/features; FE=$F/equal_factor; FH=$F/h0; RR=$D/runs; R=$RR/kd1_v3
SV=${SPAI_PYTHON:-python}
T=$FE/_modern_split
mkdir -p $T/spai_prepared $T/spai_openfake $T/aligned_prepared $T/aligned_openfake $T/dda_prepared $T/dda_openfake
Q=$R/modern_full_queue.txt
: > "$Q"
{
    for det in spai aligned dda; do
        P=python; [ $det = spai ] && P=$SV
        b=8; [ $det = spai ] && b=1
        echo "$P scripts/score_external_detectors.py --own $I/h0_768 --detectors $det --out-dir $FH --batch $b > $R/mf_h0_$det.log 2>&1"
        for part in prepared openfake; do
            echo "$P scripts/score_external_detectors.py --$part $I/${part}_768_ef --detectors $det --out-dir $T/${det}_$part --batch $b > $R/mf_ef_${det}_$part.log 2>&1"
        done
    done
} > "$Q"
card_free() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 20000 ]; }
worker() {
    local g=$1 line
    while :; do
        until card_free "$g"; do sleep 60; done
        line=$(flock "$Q.lock" bash -c "head -n 1 '$Q'; sed -i 1d '$Q'")
        [ -z "$line" ] && break
        echo "[$g] $(date +%H:%M) $line" | cut -c1-140
        CUDA_VISIBLE_DEVICES=$g bash -c "$line" || echo "[$g] ОШИБКА: $line"
    done
}
for g in 0 1 2 3; do worker "$g" & done
wait
export CUDA_VISIBLE_DEVICES=""
python - "$T" "$FE" <<'PY'
import os, sys
import numpy as np
t, fe = sys.argv[1:3]
for det in ("dda", "aligned", "spai"):
    res = {}
    for part in ("prepared", "openfake"):
        with np.load(os.path.join(t, f"{det}_{part}", f"{det}_scores.npz"), allow_pickle=False) as z:
            res.update({k: z[k] for k in z.files})
    np.savez_compressed(os.path.join(fe, f"{det}_scores.npz"), **res)
    print("объединено", det, {k: v.shape for k, v in res.items() if k.endswith("_score")})
PY
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for det in dda aligned spai; do
    mkdir -p $R/equal_factor/$det
    python scripts/e_kd1_generator_shift.py --train-npz $FE/prepared_768_qg.npz --openfake-npz $FE/openfake_768_qg.npz --scores-npz $FE/${det}_scores.npz --calibrator iso --out $R/equal_factor/$det > $R/equal_factor/$det/log_iso.txt 2>&1 &
done
wait
echo "=== готово $(date)"
